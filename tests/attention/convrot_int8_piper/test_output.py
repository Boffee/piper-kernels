"""Dense output fusion, schedule, residual-add, and shared chunked output pipeline tests."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest
import torch
from _accelerators import (
    ensure_convrot_int8_linear_ops,
    forbid_device_probes,
    mock_cuda_target,
    mock_rocm_target,
)
from torch._subclasses.fake_tensor import FakeTensorMode

from piper_kernels.attention._piper import dispatch as piper_dispatch
from piper_kernels.attention._projected import _pipeline as _output_pipeline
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

from .test_context import _MetadataOnly, _OutputOnly
from .test_query import _NATIVE, _launch_query_projection, _operands, _qk_quantization

_ = dense_ops
_OUTPUT_DTYPE_INDEX = 18
run_chunked_attention_output = _output_pipeline.run_chunked_attention_output
select_workspace_query_chunk_rows = _output_pipeline.select_workspace_query_chunk_rows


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


@pytest.mark.parametrize(
    ("sequence", "maximum", "expected"),
    [
        (65, 16384, 128),
        (16384, 16384, 16384),
        (16385, 16384, 8320),
        (32769, 16384, 11008),
        (100001, 16384, 14336),
        (1025, 512, 384),
        (385, 128, 128),
    ],
)
def test_query_windows_distribute_rows_within_requested_cap(sequence, maximum, expected):
    assert dense_dispatch._balanced_query_chunk_rows(sequence, maximum) == expected


@pytest.mark.parametrize("maximum", [128, 384, 4096, 16384, 32768])
def test_query_windows_preserve_alignment_cap_and_minimum_chunk_count(maximum):
    # Include lengths far beyond benchmark anchors without allocating tensors.
    for sequence in (
        1,
        127,
        128,
        maximum - 1,
        maximum,
        maximum + 1,
        2 * maximum + 1,
        17 * maximum + 13,
        129 * maximum + 1,
        2**32 + 1,
    ):
        rows = dense_dispatch._balanced_query_chunk_rows(sequence, maximum)
        assert 128 <= rows <= maximum
        assert rows % 128 == 0
        chunks = (sequence + rows - 1) // rows
        assert chunks == (sequence + maximum - 1) // maximum
        assert 0 < sequence - (chunks - 1) * rows <= rows
        # No smaller aligned uniform window can preserve this chunk count.
        assert chunks * (rows - 128) < sequence


@pytest.mark.parametrize(
    ("sequence", "parallel_heads", "concurrent_blocks", "expected"),
    [
        (8192, 56, 340, 8192),
        (16385, 4, 340, 8320),  # Same wave count: retain balanced buffers.
        (32769, 4, 340, 10880),  # Avoid two almost-empty scheduling waves.
        (100001, 56, 340, 16256),
        (100001, 56, 264, 16256),  # Different SM count, same cap.
        (32769, 1, 340, 11008),  # No full wave fits under the cap.
    ],
)
def test_query_windows_account_for_device_waves(
    sequence, parallel_heads, concurrent_blocks, expected
):
    assert (
        dense_dispatch._wave_query_chunk_rows(
            sequence,
            16384,
            block_rows=128,
            parallel_heads=parallel_heads,
            concurrent_blocks=concurrent_blocks,
        )
        == expected
    )


@pytest.mark.parametrize("maximum", [128, 384, 4096, 16384, 32768])
@pytest.mark.parametrize("parallel_heads", [1, 3, 4, 32, 56, 384])
def test_wave_windows_stay_bounded_and_never_increase_predicted_waves(maximum, parallel_heads):
    def waves(sequence, rows):
        return sum(
            (((min(rows, sequence - start) + 127) // 128 * parallel_heads) + 339) // 340
            for start in range(0, sequence, rows)
        )

    for sequence in (maximum - 1, maximum + 1, 2 * maximum + 1, 129 * maximum + 1):
        rows = dense_dispatch._wave_query_chunk_rows(
            sequence,
            maximum,
            block_rows=128,
            parallel_heads=parallel_heads,
            concurrent_blocks=340,
        )
        balanced = dense_dispatch._balanced_query_chunk_rows(sequence, maximum)
        assert 128 <= rows <= maximum
        assert rows % 128 == 0
        if rows != balanced:
            assert waves(sequence, rows) < waves(sequence, balanced)


@pytest.mark.parametrize("architecture", ["sm89", "sm120", "sm121", "gfx1201"])
def test_output_schedule_reads_only_applicable_device_metadata(monkeypatch, architecture):
    device = torch.device("cuda:3")
    if architecture == "gfx1201":
        mock_rocm_target(monkeypatch, "gfx1201")
    else:
        capabilities = {"sm89": (8, 9), "sm120": (12, 0), "sm121": (12, 1)}
        mock_cuda_target(monkeypatch, capabilities[architecture])

    def properties(actual):
        assert actual == device
        if architecture == "gfx1201":
            return SimpleNamespace(gcnArchName="gfx1201")
        assert architecture in ("sm120", "sm121"), (
            "unmeasured target queried CUDA occupancy metadata"
        )
        return SimpleNamespace(multi_processor_count=170)

    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)
    actual = dense_dispatch.select_query_chunk_rows(
        (1, 4, 32769, 64), device, 16384, is_causal=False
    )
    assert actual == (10880 if architecture in ("sm120", "sm121") else 11008)


@pytest.mark.parametrize(("sequence", "causal"), [(8192, False), (32769, True)])
def test_single_window_and_causal_schedules_do_not_probe_hardware(monkeypatch, sequence, causal):
    forbid_device_probes(monkeypatch, "unnecessary hardware probe")
    actual = dense_dispatch.select_query_chunk_rows(
        (2, 8, sequence, 128), torch.device("cuda:0"), 16384, is_causal=causal
    )
    assert actual == dense_dispatch._balanced_query_chunk_rows(sequence, 16384)


@pytest.mark.parametrize(
    "invalid",
    ["width", "bias", "scale", "group", "device", "causal", "dtype", "chunk", "grad"],
)
def test_output_rejects_invalid_metadata_without_tensor_operations(invalid):
    args = list(_arguments(device="meta", sequence=65))
    chunk_rows = 128
    if invalid == "width":
        args[19] = torch.empty(80, 64, device="meta", dtype=torch.int8)
    elif invalid == "bias":
        args[21] = torch.empty(79, device="meta")
    elif invalid == "scale":
        args[23] = torch.empty(1, device="meta")
    elif invalid == "group":
        args[22] = 32
    elif invalid == "device":
        args[20] = torch.empty(80, 1)
    elif invalid == "causal":
        args[17] = True
    elif invalid == "dtype":
        args[18] = torch.float32
    elif invalid == "chunk":
        chunk_rows = 64
    elif invalid == "grad":
        args[20].requires_grad_()
    with _MetadataOnly(), pytest.raises((ValueError, TypeError, RuntimeError)):
        dense_ops._projected_query_attention_output_op_fake(
            *args, head_dim=64, query_chunk_rows=chunk_rows
        )


@pytest.mark.parametrize("batch", [0, 2])
def test_output_fake_allocates_only_final_output_and_empty_batch_skips_hardware(monkeypatch, batch):
    mock_cuda_target(monkeypatch, (12, 0))

    with FakeTensorMode():
        args = list(_arguments(device="cuda:0", sequence=65))
        for index in (0, 1, 10, 11, 12, 13, 14, 15):
            args[index] = args[index][:batch]

        forbid_device_probes(monkeypatch, "metadata path probed hardware")
        with _OutputOnly():
            result = dense_ops._projected_query_attention_output_op_fake(*args, head_dim=64)
        assert result.shape == (batch, 65, 80)
        assert result.dtype is torch.bfloat16
        if batch == 0:
            # Call the implementation directly so FakeTensorMode does not bypass it.
            with _OutputOnly():
                result = dense_ops.projected_query_attention_output_op._init_fn(*args, head_dim=64)
            assert result.shape == (0, 65, 80)


def _residual_operands(arguments, device):
    batch, sequence = arguments[0].shape[:2]
    output_features = arguments[19].shape[0]
    dtype = arguments[_OUTPUT_DTYPE_INDEX]
    torch.manual_seed(911)
    base = torch.randn(batch, sequence, output_features, device=device, dtype=dtype)
    gate_storage = torch.randn(5, 3 * output_features, device=device, dtype=dtype)
    gate = gate_storage[:, output_features : 2 * output_features]
    gate_indices = torch.randint(-5, 5, (batch * sequence,), device=device)
    return base, gate, gate_indices


def _attention_operands(arguments):
    """Drop the output dtype, which the residual add takes from its base."""
    return (*arguments[:_OUTPUT_DTYPE_INDEX], *arguments[_OUTPUT_DTYPE_INDEX + 1 :])


@pytest.mark.gpu
@_NATIVE
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("sequence", [65, 385])
@pytest.mark.parametrize("output_expansion", [None, 64])
def test_residual_add_matches_materialized_attention_output(
    head_dim, causal, sequence, output_expansion
):
    arguments = _arguments(
        head_dim=head_dim,
        sequence=sequence,
        causal=causal,
        output_features=80 if output_expansion is None else 3 * head_dim + output_expansion,
    )
    base, gate, gate_indices = _residual_operands(arguments, "cuda")
    projected = torch.ops.piper_kernels.convrot_int8_piper_projected_query_attention_output.default(
        *arguments, head_dim=head_dim, query_chunk_rows=128
    )
    selected = gate[gate_indices].view(base.shape)
    expected = (base.float() + selected.float() * projected.float()).to(base.dtype)

    result = (
        torch.ops.piper_kernels.convrot_int8_piper_projected_query_attention_residual_add_.default(
            base,
            gate,
            gate_indices,
            True,
            *_attention_operands(arguments),
            head_dim=head_dim,
            query_chunk_rows=128,
        )
    )

    assert result is None
    # Both paths share the projection kernels; besides FP32 multiply-add contraction,
    # attention rounding on some targets can flip an INT8 output-activation code
    # (see _assert_output_close above). Bound local outliers and aggregate drift.
    torch.testing.assert_close(base, expected, atol=2e-2, rtol=2**-7)
    error_norm = torch.linalg.vector_norm(base.float() - expected.float())
    assert error_norm <= 5e-4 * torch.linalg.vector_norm(expected.float())


def test_residual_add_requires_one_base_row_per_query_token():
    with FakeTensorMode():
        arguments = _arguments(sequence=65, device="cuda:0")
        base, gate, gate_indices = _residual_operands(arguments, "cuda:0")
        with pytest.raises(ValueError, match="one row per query token"):
            torch.ops.piper_kernels.convrot_int8_piper_projected_query_attention_residual_add_.default(
                base[:, 1:],
                gate,
                gate_indices,
                True,
                *_attention_operands(arguments),
                head_dim=64,
            )


def test_residual_add_validates_attention_operands_from_metadata():
    # Causal attention needs equal query and key lengths; these keys are 17 rows longer.
    with FakeTensorMode():
        arguments = list(_arguments(sequence=65, device="cuda:0"))
        arguments[17] = True
        base, gate, gate_indices = _residual_operands(arguments, "cuda:0")
        with pytest.raises(ValueError, match="square causal attention"):
            torch.ops.piper_kernels.convrot_int8_piper_projected_query_attention_residual_add_.default(
                base,
                gate,
                gate_indices,
                True,
                *_attention_operands(arguments),
                head_dim=64,
            )


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA streams")
@pytest.mark.parametrize("auxiliary_mode", ["none", "materialized", "projected"])
@pytest.mark.parametrize("capture", [False, True])
@pytest.mark.parametrize("output_features", [5, 12, 17])
@pytest.mark.parametrize("chunk_rows", [7, 128])
@pytest.mark.parametrize("reuse_output", [False, True])
def test_chunk_output_on_nondefault_stream_preserves_caller_storage(
    auxiliary_mode: str,
    capture: bool,
    output_features: int,
    chunk_rows: int,
    reuse_output: bool,
) -> None:
    shape = (2, 67, 3, 4)
    source = (
        torch.arange(math.prod(shape), device="cuda", dtype=torch.float32)
        .remainder(31)
        .reshape(shape)
        .to(torch.bfloat16)
    )
    auxiliary = source.mul(0.25)
    bias = torch.arange(output_features, device="cuda", dtype=torch.bfloat16)
    backing = torch.full((4, shape[1], bias.numel()), -999, device="cuda", dtype=source.dtype)
    out = backing[1:3]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())

    def launch_chunk(buffer, start, rows, auxiliary_chunk):
        shares_output = buffer.untyped_storage().data_ptr() == out.untyped_storage().data_ptr()
        assert shares_output == (reuse_output and output_features >= shape[2] * shape[3])
        assert buffer[0].is_contiguous()
        current = source[:, start : start + rows]
        if auxiliary_chunk is None:
            buffer.copy_(current)
        else:
            torch.add(current, auxiliary_chunk, out=buffer)

    def project_auxiliary_chunk(buffer, start, rows):
        buffer.copy_(auxiliary[:, start : start + rows])

    def project_chunk(attention, output, start, rows):
        output[:, start : start + rows].copy_(attention.flatten(2).sum(-1, keepdim=True) + bias)

    def run():
        return run_chunked_attention_output(
            shape,
            source.device,
            bias.numel(),
            chunk_rows,
            launch_chunk,
            project_chunk,
            (bias,),
            auxiliary_input=auxiliary if auxiliary_mode == "materialized" else None,
            project_auxiliary_chunk=(
                project_auxiliary_chunk if auxiliary_mode == "projected" else None
            ),
            out=out,
            reuse_output_for_attention=reuse_output,
        )

    with torch.cuda.stream(stream):
        actual = run()
        if capture:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                actual = run()
            source.add_(1)
            graph.replay()
        attention = source if auxiliary_mode == "none" else source + auxiliary
        expected = attention.flatten(2).sum(-1, keepdim=True) + bias
    stream.synchronize()

    assert actual is out
    assert actual.storage_offset() == out.storage_offset() > 0
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(backing[0], torch.full_like(backing[0], -999), rtol=0, atol=0)
    torch.testing.assert_close(backing[-1], torch.full_like(backing[-1], -999), rtol=0, atol=0)


@dataclass(slots=True)
class _SlotTrace:
    source: torch.Tensor
    auxiliary: torch.Tensor
    bias: torch.Tensor
    attention_ptrs: set[int] = field(default_factory=set)
    auxiliary_ptrs: set[int] = field(default_factory=set)
    attention_nbytes: set[int] = field(default_factory=set)
    auxiliary_nbytes: set[int] = field(default_factory=set)
    launch_streams: list[int] = field(default_factory=list)
    aux_streams: list[int] = field(default_factory=list)
    project_streams: list[int] = field(default_factory=list)

    def clear(self) -> None:
        self.attention_ptrs.clear()
        self.auxiliary_ptrs.clear()
        self.attention_nbytes.clear()
        self.auxiliary_nbytes.clear()
        self.launch_streams.clear()
        self.aux_streams.clear()
        self.project_streams.clear()

    def launch_chunk(self, buffer, start, rows, auxiliary_chunk) -> None:
        assert auxiliary_chunk is not None
        if self.source.device.type == "cuda":
            self.launch_streams.append(torch.cuda.current_stream().cuda_stream)
        self.attention_ptrs.add(buffer.data_ptr())
        self.attention_nbytes.add(buffer.untyped_storage().nbytes())
        torch.add(self.source[:, start : start + rows], auxiliary_chunk, out=buffer)

    def project_auxiliary_chunk(self, buffer, start, rows) -> None:
        if self.source.device.type == "cuda":
            self.aux_streams.append(torch.cuda.current_stream().cuda_stream)
        self.auxiliary_ptrs.add(buffer.data_ptr())
        self.auxiliary_nbytes.add(buffer.untyped_storage().nbytes())
        buffer.copy_(self.auxiliary[:, start : start + rows])

    def project_chunk(self, attention, output, start, rows) -> None:
        if self.source.device.type == "cuda":
            self.project_streams.append(torch.cuda.current_stream().cuda_stream)
        projected = attention.flatten(2).sum(-1, keepdim=True) + self.bias
        output[:, start : start + rows].copy_(projected)


def _record_chunked_slot_contract(
    device: str | torch.device,
    *,
    capture: bool = False,
    overlap_streams: bool | None = None,
) -> None:
    shape = (2, 67, 3, 4)
    chunk_rows = 7
    output_features = 5
    source = (
        torch.arange(math.prod(shape), device=device, dtype=torch.float32)
        .remainder(31)
        .reshape(shape)
        .to(torch.bfloat16)
    )
    bias = torch.arange(output_features, device=device, dtype=torch.bfloat16)
    backing = torch.full((4, shape[1], output_features), -999, device=device, dtype=source.dtype)
    out = backing[1:3]
    trace = _SlotTrace(source=source, auxiliary=source.mul(0.25), bias=bias)
    single_chunk_bytes = (
        math.prod((shape[0], chunk_rows, shape[2], shape[3])) * source.element_size()
    )
    is_gpu = source.device.type == "cuda"
    expect_overlap = (
        False
        if not is_gpu
        else ((torch.version.hip is None) if overlap_streams is None else overlap_streams)
    )

    def run():
        return run_chunked_attention_output(
            shape,
            source.device,
            output_features,
            chunk_rows,
            trace.launch_chunk,
            trace.project_chunk,
            (bias,),
            project_auxiliary_chunk=trace.project_auxiliary_chunk,
            out=out,
            reuse_output_for_attention=False,
            overlap_streams=overlap_streams,
        )

    if is_gpu:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            actual = run()
            if capture:
                trace.clear()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    actual = run()
                source.add_(1)
                graph.replay()
            expected = (source + trace.auxiliary).flatten(2).sum(-1, keepdim=True) + bias
        stream.synchronize()
        caller_stream = stream.cuda_stream
        expected_chunks = math.ceil(shape[1] / chunk_rows)
        assert len(trace.launch_streams) == expected_chunks
        assert len(trace.project_streams) == expected_chunks
        assert len(trace.aux_streams) == expected_chunks
        assert all(recorded == caller_stream for recorded in trace.launch_streams)
        if expect_overlap:
            assert all(recorded != caller_stream for recorded in trace.project_streams)
            assert all(recorded != caller_stream for recorded in trace.aux_streams)
        else:
            assert all(recorded == caller_stream for recorded in trace.project_streams)
            assert all(recorded == caller_stream for recorded in trace.aux_streams)
    else:
        actual = run()
        expected = (source + trace.auxiliary).flatten(2).sum(-1, keepdim=True) + bias

    slots = 2 if expect_overlap else 1
    assert actual is out
    assert trace.attention_nbytes == {slots * single_chunk_bytes}
    assert trace.auxiliary_nbytes == {slots * single_chunk_bytes}
    assert len(trace.attention_ptrs) == slots
    assert len(trace.auxiliary_ptrs) == slots
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(backing[0], torch.full_like(backing[0], -999), rtol=0, atol=0)
    torch.testing.assert_close(backing[-1], torch.full_like(backing[-1], -999), rtol=0, atol=0)


def test_multichunk_cpu_pipeline_uses_single_slot_buffers() -> None:
    _record_chunked_slot_contract("cpu")


def test_overlap_streams_rejects_cpu_device_before_allocating() -> None:
    def fail(*_args, **_kwargs):
        pytest.fail("validated stream overlap should fail before running chunk callbacks")

    with pytest.raises(ValueError, match="CUDA or HIP device"):
        run_chunked_attention_output(
            (1, 14, 2, 4),
            torch.device("cpu"),
            5,
            7,
            fail,
            fail,
            (),
            project_auxiliary_chunk=fail,
            overlap_streams=True,
        )


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA streams")
@pytest.mark.parametrize("overlap_streams", [None, False, True])
@pytest.mark.parametrize("capture", [False, True])
def test_chunk_output_stream_overlap_and_buffer_slot_contracts(
    overlap_streams: bool | None,
    capture: bool,
) -> None:
    _record_chunked_slot_contract("cuda", capture=capture, overlap_streams=overlap_streams)


def test_select_workspace_query_chunk_rows_scales_with_batch_and_buffers() -> None:
    """Auto query chunk rows keep live workspace bounded across batch, heads, and overlap."""
    # B=1, H=32, D=128 with separate attention buffer fits 8192 rows on both AMD and NVIDIA.
    assert (
        select_workspace_query_chunk_rows((1, 32768, 32, 128), alignment=64, overlap_streams=False)
        == 8192
    )
    assert (
        select_workspace_query_chunk_rows((1, 32768, 32, 128), alignment=64, overlap_streams=True)
        == 8192
    )

    # B=4 / B=8 shrink chunk rows proportionally to keep live workspace <= 256 MiB.
    rows_b4_amd = select_workspace_query_chunk_rows(
        (4, 32768, 32, 128), alignment=64, overlap_streams=False
    )
    rows_b4_nv = select_workspace_query_chunk_rows(
        (4, 32768, 32, 128), alignment=64, overlap_streams=True
    )
    rows_b8_wide = select_workspace_query_chunk_rows(
        (8, 32768, 56, 128), alignment=128, overlap_streams=True
    )
    assert rows_b4_amd == 4992
    assert rows_b4_amd % 64 == 0
    assert rows_b4_nv == 3072
    assert rows_b4_nv % 64 == 0
    assert rows_b8_wide == 896
    assert rows_b8_wide % 128 == 0

    # Projected auxiliary buffers further tighten the cap when overlap is enabled.
    rows_proj_aux = select_workspace_query_chunk_rows(
        (1, 32768, 56, 128),
        alignment=64,
        has_projected_auxiliary=True,
        overlap_streams=True,
    )
    assert rows_proj_aux == 3712

    # Balanced mode spreads chunks evenly without exceeding the workspace cap.
    balanced = select_workspace_query_chunk_rows(
        (2, 32768, 32, 128),
        alignment=64,
        overlap_streams=True,
        balance=True,
    )
    assert balanced <= 5952
    assert balanced % 64 == 0
    assert balanced == 5504

    # Single-chunk sequences fitting in single-slot workspace avoid unnecessary ping-pong splits.
    assert (
        select_workspace_query_chunk_rows((2, 4096, 32, 128), alignment=64, overlap_streams=True)
        == 8192
    )

    # Output reuse reduces per-row footprint when attention borrows the output tensor.
    rows_reused = select_workspace_query_chunk_rows(
        (4, 32768, 32, 128),
        alignment=64,
        allocates_attention_buffer=False,
        overlap_streams=True,
    )
    assert rows_reused == 8192

    # Extreme budgets and empty batches clamp safely to alignment without dividing by zero.
    assert (
        select_workspace_query_chunk_rows((8, 32768, 56, 128), alignment=128, workspace_bytes=1)
        == 128
    )
    assert select_workspace_query_chunk_rows((0, 128, 32, 128), alignment=64) == 64
