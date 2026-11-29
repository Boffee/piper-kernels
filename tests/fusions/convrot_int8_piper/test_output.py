"""Dense output fusion preserves global attention semantics with bounded query storage."""

import pytest
import torch
import triton
from _accelerators import ensure_convrot_int8_linear_ops
from torch._subclasses.fake_tensor import FakeTensorMode

from piper_kernels.fusions.convrot_int8_piper import key, output, query, value

from .test_query import _NATIVE, _operands, _qk_quantization

_ = (key, query, value)


def _arguments(
    *,
    head_dim=64,
    sequence=257,
    causal=False,
    dtype=torch.bfloat16,
    device="cuda",
    output_features=80,
):
    q = _operands(device, sequence=sequence, head_dim=head_dim)
    k = _operands(device, sequence=sequence if causal else sequence + 17, head_dim=head_dim)
    if device == "meta":
        with FakeTensorMode():
            fake_k = _operands(
                "cuda:0", sequence=sequence if causal else sequence + 17, head_dim=head_dim
            )
            fake_context = (
                *torch.ops.piper_kernels.convrot_int8_piper_project_key.default(
                    *fake_k, 1e-6, head_dim=head_dim, qk_quantization="per_warp"
                ),
                *torch.ops.piper_kernels.convrot_int8_piper_project_value.default(
                    *fake_k[:4], head_dim=head_dim, is_causal=causal
                ),
            )
        context = tuple(torch.empty(t.shape, dtype=t.dtype, device="meta") for t in fake_context)
    else:
        context = (
            *torch.ops.piper_kernels.convrot_int8_piper_project_key.default(
                *k, 1e-6, head_dim=head_dim, qk_quantization=_qk_quantization(device)
            ),
            *torch.ops.piper_kernels.convrot_int8_piper_project_value.default(
                *k[:4], head_dim=head_dim, is_causal=causal
            ),
        )
    weight = torch.randint(
        -100, 100, (output_features, 3 * head_dim), device=device, dtype=torch.int8
    )
    scales = torch.full((output_features, 1), 0.001, device=device)
    bias = torch.randn(output_features, device=device, dtype=dtype)
    return (
        *q,
        1e-6,
        head_dim**-0.5,
        None,
        *context,
        k[0].shape[1],
        causal,
        dtype,
        weight,
        scales,
        bias,
        64,
        None,
    )


def _reference(args, head_dim):
    q, qs = torch.ops.piper_kernels.convrot_int8_piper_project_query.default(
        *args[:10], head_dim=head_dim, qk_quantization=_qk_quantization(args[0].device)
    )
    ensure_convrot_int8_linear_ops()
    attended = torch.ops.piper_kernels.piper_attention_from_quantized.default(
        q, qs, *args[10:17], args[0].shape[1], *args[17:20]
    )
    rows = attended.transpose(1, 2).reshape(args[0].shape[0], args[0].shape[1], -1)
    return torch.ops.piper_kernels.convrot_int8_linear.default(rows, *args[20:24], None, args[24])


def _assert_output_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    # Attention rounding can flip an INT8 activation code before projection.
    # For these fixtures, SM120/Triton 3.9 measured at most 0.015625 absolute
    # error and 1.84e-4 relative L2 error across five seeds. Bound both local
    # outliers and aggregate drift; output-relative error alone fails near zero.
    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=0)
    error_norm = torch.linalg.vector_norm(actual.float() - expected.float())
    reference_norm = torch.linalg.vector_norm(expected.float())
    assert error_norm <= 5e-4 * reference_norm


def _capture_launches_and_peak_bytes(fn):
    fn()
    torch.cuda.synchronize()
    names = []

    def hook(meta) -> None:
        names.append(meta.get().get("name"))

    triton.knobs.runtime.launch_enter_hook.add(hook)
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    try:
        result = fn()
        torch.cuda.synchronize()
    finally:
        triton.knobs.runtime.launch_enter_hook.remove(hook)
    return result, names, torch.cuda.max_memory_allocated() - before


@pytest.mark.gpu
@_NATIVE
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("sequence", [65, 257])
@pytest.mark.parametrize("output_expansion", [None, 0, 64])
def test_chunked_output_matches_materialized_fused_attention(
    head_dim, causal, dtype, sequence, output_expansion
):
    args = _arguments(
        head_dim=head_dim,
        sequence=sequence,
        causal=causal,
        dtype=dtype,
        output_features=80 if output_expansion is None else 3 * head_dim + output_expansion,
    )
    actual = torch.ops.piper_kernels.convrot_int8_piper_projected_query_attention_output.default(
        *args, head_dim=head_dim, query_chunk_rows=128
    )
    expected = _reference(args, head_dim)
    _assert_output_close(actual, expected)


@pytest.mark.gpu
@_NATIVE
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("causal", [False, True])
def test_projected_query_windows_keep_global_rope_positions(head_dim, causal):
    args = _arguments(sequence=321, head_dim=head_dim, causal=causal)
    actual, names, _ = _capture_launches_and_peak_bytes(
        lambda: torch.ops.piper_kernels.convrot_int8_piper_projected_query_attention_output.default(
            *args, head_dim=head_dim, query_chunk_rows=128
        )
    )
    attention_launches = [name for name in names if name and "attention" in name]
    assert len(attention_launches) == 3
    _assert_output_close(actual, _reference(args, head_dim))


@pytest.mark.gpu
@_NATIVE
@pytest.mark.parametrize("chunk_rows", [128, 512])
@pytest.mark.parametrize("output_features", [80, 192, 256])
def test_output_graph_capture_reads_live_input_and_static_scale(chunk_rows, output_features):
    args = list(_arguments(sequence=1025, causal=True, output_features=output_features))
    args[-1] = torch.tensor(0.03, device="cuda")
    for _ in range(2):
        torch.ops.piper_kernels.convrot_int8_piper_projected_query_attention_output.default(
            *args, head_dim=64, query_chunk_rows=chunk_rows
        )
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = (
            torch.ops.piper_kernels.convrot_int8_piper_projected_query_attention_output.default(
                *args, head_dim=64, query_chunk_rows=chunk_rows
            )
        )
    args[0].zero_()
    args[-1].mul_(1.5)
    expected = _reference(args, 64)
    graph.replay()
    _assert_output_close(captured, expected)


@pytest.mark.gpu
@_NATIVE
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize(
    ("chunk_rows", "sequence"),
    [
        (None, 2 * output.DEFAULT_QUERY_CHUNK_ROWS + 1),
        (128, 385),
        (512, 1025),
    ],
)
def test_output_reuses_bounded_query_storage(chunk_rows, sequence, causal):
    args = _arguments(sequence=sequence, causal=causal)
    kwargs = {} if chunk_rows is None else {"query_chunk_rows": chunk_rows}
    actual, names, peak_delta = _capture_launches_and_peak_bytes(
        lambda: torch.ops.piper_kernels.convrot_int8_piper_projected_query_attention_output.default(
            *args, head_dim=64, **kwargs
        )
    )
    effective_cap = chunk_rows or output.DEFAULT_QUERY_CHUNK_ROWS
    expected_chunks = (sequence + effective_cap - 1) // effective_cap
    attention_launches = [name for name in names if name and "attention" in name]
    query_launches = [name for name in names if name and "query" in name]
    assert len(attention_launches) == expected_chunks
    assert len(query_launches) >= expected_chunks
    # Peak GPU memory covers output + one reusable chunk rather than all chunks' Q buffers.
    assert peak_delta <= actual.numel() * actual.element_size() + effective_cap * 16_384
    _assert_output_close(actual, _reference(args, 64))


def test_dense_output_ops_carry_cudagraph_unsafe_tag():
    for op in (
        torch.ops.piper_kernels.convrot_int8_piper_projected_query_attention_output.default,
        torch.ops.piper_kernels.convrot_int8_piper_projected_query_attention_residual_add_.default,
    ):
        assert torch.Tag.cudagraph_unsafe in op.tags


@pytest.mark.gpu
@_NATIVE
@pytest.mark.parametrize("head_dim", [64, 128])
def test_compiled_multichunk_dense_output_with_cudagraphs_enabled(head_dim):
    # Multi-chunk dense output overlaps side streams and therefore opts out of automatic
    # Inductor CUDAGraph capture while keeping triton.cudagraphs=True models safe to run.
    args = list(_arguments(head_dim=head_dim, sequence=513, causal=True, output_features=80))

    def run(*operands):
        return torch.ops.piper_kernels.convrot_int8_piper_projected_query_attention_output.default(
            *operands, head_dim=head_dim, query_chunk_rows=128
        )

    torch._dynamo.reset()
    compiled = torch.compile(run, fullgraph=True, options={"triton.cudagraphs": True})
    with torch.no_grad():
        for step in range(3):
            if step > 0:
                args[0].random_(-100, 100)
            torch.compiler.cudagraph_mark_step_begin()
            actual = compiled(*args)
            _assert_output_close(actual, _reference(args, head_dim))
