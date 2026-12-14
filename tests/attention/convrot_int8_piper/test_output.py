"""Dense output fusion preserves global attention semantics with bounded query storage."""

import pytest
import torch
from _accelerators import ensure_convrot_int8_linear_ops
from torch._subclasses.fake_tensor import FakeTensorMode

from piper_kernels.attention._piper import dispatch as piper_dispatch
from piper_kernels.attention._projected.convrot.int8_piper import (
    dispatch as dense_dispatch,
)
from piper_kernels.attention._projected.convrot.int8_piper import (
    ops as dense_ops,
)
from piper_kernels.attention._projected.convrot.int8_piper import (
    validation as dense_validation,
)
from piper_kernels.attention._projected.convrot.int8_piper.contracts import DenseQueryOperands

from .test_query import _NATIVE, _launch_query_projection, _operands, _qk_quantization

_ = dense_ops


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
    q, qs = _launch_query_projection(
        *args[:10], head_dim=head_dim, qk_quantization=_qk_quantization(args[0].device)
    )
    ensure_convrot_int8_linear_ops()
    context = piper_dispatch.prepare_quantized_context(
        *args[10:16],
        key_length=args[16],
        is_causal=args[17],
    )
    attended = torch.empty(
        (args[0].shape[0], q.shape[1], args[0].shape[1], head_dim),
        device=q.device,
        dtype=args[18],
    )
    piper_dispatch.launch_quantized_attention_into(context, q, qs, attended)
    rows = attended.transpose(1, 2).reshape(args[0].shape[0], args[0].shape[1], -1)
    return torch.ops.piper_kernels.convrot_int8_linear.default(rows, *args[19:23], None, args[23])


def _assert_output_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    # Attention rounding can flip an INT8 activation code before projection.
    # For these fixtures, SM120/Triton 3.9 measured at most 0.015625 absolute
    # error and 1.84e-4 relative L2 error across five seeds. Bound both local
    # outliers and aggregate drift; output-relative error alone fails near zero.
    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=0)
    error_norm = torch.linalg.vector_norm(actual.float() - expected.float())
    reference_norm = torch.linalg.vector_norm(expected.float())
    assert error_norm <= 5e-4 * reference_norm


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
@pytest.mark.parametrize("granularity", ["per_warp", "per_thread"])
def test_projected_query_windows_keep_global_rope_positions(head_dim, granularity):
    args = _operands("cuda", sequence=321, head_dim=head_dim)
    full = _launch_query_projection(
        *args, 1e-6, head_dim**-0.5, head_dim=head_dim, qk_quantization=granularity
    )
    backend = dense_dispatch.select_projection_backend(args[0], head_dim=head_dim)
    assert backend is not None
    group_rows = 1 if granularity == "per_thread" else 32
    for start, rows in ((64, 128), (192, 129)):
        result = dense_validation.allocate_query_outputs(
            args[0], (2, rows, 3, head_dim), granularity
        )
        backend.project_query(
            DenseQueryOperands(
                input_qdata=args[0],
                input_scale=args[1],
                weight_qdata=args[2],
                weight_scale=args[3],
                norm_weight=args[4],
                cos=args[5],
                sin=args[6],
                norm_epsilon=1e-6,
                softmax_scale=head_dim**-0.5,
                out=result,
                chunk_start=start,
                chunk_rows=rows,
            )
        )
        torch.testing.assert_close(
            result[0][:, :, :rows], full[0][:, :, start : start + rows], atol=0, rtol=0
        )
        groups = (rows + group_rows - 1) // group_rows
        torch.testing.assert_close(
            result[1][:, :, :groups],
            full[1][:, :, start // group_rows : start // group_rows + groups],
            atol=0,
            rtol=0,
        )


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
        (None, 2 * dense_dispatch.DEFAULT_QUERY_CHUNK_ROWS + 1),
        (128, 385),
        (512, 1025),
    ],
)
def test_output_reuses_bounded_query_storage(monkeypatch, chunk_rows, sequence, causal):
    args = _arguments(sequence=sequence, causal=causal)
    backend = dense_dispatch.select_projection_backend(args[0], head_dim=64)
    assert backend is not None
    project = backend.project_query
    calls = []

    def record(operands, **kwargs):
        calls.append((operands.chunk_start, operands.chunk_rows, operands.out))
        project(operands, **kwargs)

    monkeypatch.setattr(backend, "project_query", record)
    kwargs = {} if chunk_rows is None else {"query_chunk_rows": chunk_rows}
    actual = torch.ops.piper_kernels.convrot_int8_piper_projected_query_attention_output.default(
        *args, head_dim=64, **kwargs
    )
    capacity = calls[0][2][0].shape[2]
    assert capacity <= (chunk_rows or dense_dispatch.DEFAULT_QUERY_CHUNK_ROWS)
    next_start = 0
    for start, rows, _ in calls:
        assert start == next_start
        assert start % 128 == 0
        assert 0 < rows <= capacity
        next_start += rows
    assert next_start == sequence
    assert all(buffers[0].shape[2] == capacity for _, _, buffers in calls)
    assert len({buffers[0].data_ptr() for _, _, buffers in calls}) == 1
    assert len({buffers[1].data_ptr() for _, _, buffers in calls}) == 1
    monkeypatch.setattr(backend, "project_query", project)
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


@pytest.mark.gpu
@_NATIVE
@pytest.mark.parametrize("gate_last_dim", [1, 64])
def test_dense_output_custom_ops_pass_opcheck_with_attn_gate(gate_last_dim):
    args = _arguments(head_dim=64, sequence=129, causal=False, output_features=80)
    batch, sequence = args[0].shape[0], args[0].shape[1]
    attn_gate = torch.randn(batch, sequence, 3, gate_last_dim, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        out_res = torch.library.opcheck(
            dense_ops.projected_query_attention_output_op,
            args,
            {"attn_gate": attn_gate, "head_dim": 64, "query_chunk_rows": 128},
        )
        assert set(out_res.values()) == {"SUCCESS"}

        base = torch.randn(batch, sequence, 80, device="cuda", dtype=torch.bfloat16)
        gate = torch.full((2, 80), 0.5, device="cuda", dtype=torch.bfloat16)
        gate_indices = torch.zeros(batch * sequence, device="cuda", dtype=torch.int64)
        res_args = (base, gate, gate_indices, False, *args[:18], *args[19:])
        res_res = torch.library.opcheck(
            dense_ops.projected_query_attention_residual_add_op,
            res_args,
            {"attn_gate": attn_gate, "head_dim": 64, "query_chunk_rows": 128},
        )
        assert set(res_res.values()) == {"SUCCESS"}
