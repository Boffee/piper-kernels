"""Dense NVIDIA query windows preserve full attention and caller output views."""

import pytest
import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._piper import dispatch as piper_dispatch
from piper_kernels.attention._piper._nvidia import launch as backend


def _piper_gpu_available():
    return (
        torch.cuda.is_available()
        and torch.version.hip is None
        and torch.cuda.get_device_capability()[0] in (8, 12)
    )


pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not _piper_gpu_available(),
        reason="requires NVIDIA SM8x or consumer Blackwell SM12x mixed-sign MMAv2",
    ),
]


def _assert_window_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    # Window shapes and output strides can change FMA contraction and cross
    # a final FP16/BF16 rounding boundary. Allow one dtype epsilon, with no
    # absolute allowance near zero; storage guards and same-launch replay stay exact.
    torch.testing.assert_close(actual, expected, atol=0, rtol=torch.finfo(expected.dtype).eps)


def _operands(head_dim, causal, *, architecture="sm120", quantized_query=False):
    plan = piper_dispatch.select_execution_plan(
        AcceleratorTarget("cuda", architecture),
        head_dim=head_dim,
        is_causal=causal,
        quantized_query=quantized_query,
    )
    if plan.kernel == "ws" and torch.cuda.get_device_capability()[0] < 12:
        pytest.skip("SM12x TMA warp-specialized kernel requires SM12x GPU")
    block_m = plan.block_m
    sequence = 2 * block_m + 17
    torch.manual_seed(529)
    query = torch.randn(2, sequence, 6, head_dim, device="cuda", dtype=torch.bfloat16)
    query = query.transpose(1, 2)
    key = torch.randn(
        2, sequence if causal else sequence + 31, 2, head_dim, device="cuda", dtype=query.dtype
    ).transpose(1, 2)
    value = torch.randn_like(key)
    return query, key, value, plan


def _guarded_output(rows, head_dim, layout):
    if layout == "compact":
        elements = 2 * 6 * rows * head_dim
        backing = torch.full((elements + 32,), 7, device="cuda", dtype=torch.bfloat16)
        guards = torch.ones_like(backing, dtype=torch.bool)
        output = backing[16:-16].view(2, 6, rows, head_dim)
        guards[16:-16] = False
    elif layout == "bhsd":
        backing = torch.full((2, 6, rows + 8, head_dim), 7, device="cuda", dtype=torch.bfloat16)
        guards = torch.ones_like(backing, dtype=torch.bool)
        output = backing[:, :, 4 : rows + 4]
        guards[:, :, 4 : rows + 4] = False
    elif layout == "bshd":
        backing = torch.full((2, rows + 8, 6, head_dim), 7, device="cuda", dtype=torch.bfloat16)
        guards = torch.ones_like(backing, dtype=torch.bool)
        output = backing[:, 4 : rows + 4].transpose(1, 2)
        guards[:, 4 : rows + 4] = False
    else:
        backing = torch.full((2, 2, rows + 8, 6, head_dim), 7, device="cuda", dtype=torch.bfloat16)
        guards = torch.ones_like(backing, dtype=torch.bool)
        output = backing[1, :, :rows].transpose(1, 2)
        guards[1, :, :rows] = False
    output.fill_(float("nan"))
    return output, backing, guards


@pytest.mark.parametrize("architecture", ["sm89", "sm120"])
@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("quantized_query", [False, True])
def test_query_windows_and_independent_chunks_match_full_attention(
    architecture, head_dim, causal, quantized_query
):
    query, key, value, plan = _operands(
        head_dim, causal, architecture=architecture, quantized_query=quantized_query
    )
    block_m = plan.block_m
    with torch.no_grad():
        prepared = backend.prepare_attention(
            query, key, value, head_dim**-0.5, causal, execution_plan=plan
        )
        expected = backend.launch_attention(prepared).clone()
        windows = (
            (0, block_m + 13, "bhsd"),
            (block_m, 5, "bshd"),
            (block_m, block_m + 17, "pingpong"),
            (block_m, block_m + 17, "compact"),
        )
        for start, rows, layout in windows:
            output, backing, guards = _guarded_output(rows, head_dim, layout)
            actual = backend.launch_attention_into(
                prepared.context, prepared.query, output, query_start=start, query_rows=rows
            )
            assert actual is output
            _assert_window_close(actual, expected[:, :, start : start + rows])
            assert torch.all(backing[guards] == 7)

        # Each independent chunk retains complete Q scale groups, except the
        # original sequence tail, so it has the same quantization as full Q.
        for start in range(0, query.shape[2], block_m):
            rows = min(block_m, query.shape[2] - start)
            query_chunk = backend.prepare_query(
                query[:, :, start : start + rows],
                head_dim**-0.5,
                execution_plan=plan,
                global_row_offset=start,
            )
            output, backing, guards = _guarded_output(rows, head_dim, "pingpong")
            actual = backend.launch_attention_into(prepared.context, query_chunk, output)
            _assert_window_close(actual, expected[:, :, start : start + rows])
            assert torch.all(backing[guards] == 7)

        query_suffix = backend.prepare_query(
            query[:, :, block_m:],
            head_dim**-0.5,
            execution_plan=plan,
            global_row_offset=block_m,
        )
        output, backing, guards = _guarded_output(17, head_dim, "bshd")
        actual = backend.launch_attention_into(
            prepared.context, query_suffix, output, query_start=block_m
        )
        _assert_window_close(actual, expected[:, :, 2 * block_m :])
        assert torch.all(backing[guards] == 7)


@pytest.mark.parametrize("architecture", ["sm89", "sm120"])
@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("causal", [False, True])
def test_window_graph_replay_uses_live_query_storage(architecture, head_dim, causal):
    query, key, value, plan = _operands(head_dim, causal, architecture=architecture)
    context = backend.prepare_context(key, value, is_causal=causal, execution_plan=plan)
    query_suffix = backend.prepare_query(
        query[:, :, plan.block_m :],
        head_dim**-0.5,
        execution_plan=plan,
        global_row_offset=plan.block_m,
    )
    output, backing, guards = _guarded_output(17, head_dim, "pingpong")

    def launch():
        return backend.launch_attention_into(
            context, query_suffix, output, query_start=plan.block_m
        )

    launch()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch()

    query_suffix.data.zero_()
    expected = launch().clone()
    output.fill_(float("nan"))
    graph.replay()
    torch.testing.assert_close(output, expected, atol=0, rtol=0)
    assert torch.all(backing[guards] == 7)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(("batch", "heads", "kv_heads"), [(1, 6, 2), (2, 4, 1), (1, 16, 16)])
def test_causal_strided_windows_cover_partial_tails_and_replay_live_queries(
    dtype, batch, heads, kv_heads
):
    torch.manual_seed(991)
    sequence, head_dim = 4097, 64
    query = torch.randn(batch, heads, sequence, head_dim, device="cuda", dtype=dtype)
    key = torch.randn(batch, kv_heads, sequence, head_dim, device="cuda", dtype=dtype)
    value = torch.randn_like(key)
    plan = piper_dispatch.default_execution_plan(query, True)
    prepared = backend.prepare_attention(
        query, key, value, head_dim**-0.5, True, execution_plan=plan
    )
    expected = backend.launch_attention(prepared).clone()

    for start, rows in ((128, 416), (256, 672), (512, 1024), (3072, 1025)):
        local_query = backend.prepare_query(
            query[:, :, start : start + rows],
            head_dim**-0.5,
            execution_plan=plan,
            global_row_offset=start,
        )
        storage = torch.full((batch, rows + 8, heads, head_dim), 7, device="cuda", dtype=dtype)
        output = storage[:, 4 : rows + 4].transpose(1, 2)
        backend.launch_attention_into(prepared.context, local_query, output)
        _assert_window_close(output, expected[:, :, start : start + rows])
        assert torch.all(storage[:, :4] == 7)
        assert torch.all(storage[:, rows + 4 :] == 7)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        backend.launch_attention_into(prepared.context, local_query, output)
    local_query.data.zero_()
    reference = torch.empty_like(output, memory_format=torch.contiguous_format)
    backend.launch_attention_into(prepared.context, local_query, reference)
    output.fill_(float("nan"))
    graph.replay()
    _assert_window_close(output, reference)
    assert torch.all(storage[:, :4] == 7)
    assert torch.all(storage[:, rows + 4 :] == 7)
