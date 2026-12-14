"""Pipeline comparisons preserve operation identity, graph evidence, and bounded storage."""

from dataclasses import replace
from unittest.mock import Mock
from weakref import ref

import pytest
import torch
from _accelerators import mock_cuda_target
from lib import suite_pipeline as pipeline
from lib.cases import PipelineCase
from torch._subclasses.fake_tensor import FakeTensorMode

from piper_kernels.attention._projected.convrot.int8_piper import ops as dense_output
from piper_kernels.attention._projected.convrot.int8_sparse_piper import output as sparse_output


def _case(**overrides):
    return replace(
        PipelineCase(
            id="test",
            sequence=65,
            heads=2,
            kv_heads=1,
            head_dim=64,
            width=128,
            rotary_dim=32,
        ),
        **overrides,
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_projection_preserves_dtype_and_reproducible_packed_storage(dtype):
    kwargs = {"dtype": dtype, "device": torch.device("cpu"), "seed": 14}
    first = pipeline._projection(128, 64, **kwargs)
    second = pipeline._projection(128, 64, **kwargs)
    assert first.weight.dtype is dtype
    assert first.weight.qdata.dtype is torch.int8
    assert first.weight.group_size == 64
    torch.testing.assert_close(first.weight.qdata, second.weight.qdata, atol=0, rtol=0)
    torch.testing.assert_close(first.weight.scale, second.weight.scale, atol=0, rtol=0)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an accelerator")
@pytest.mark.parametrize("keep_ratio", [None, 0.5])
def test_pipeline_uses_case_dimensions_and_query_head_budget(keep_ratio):
    device = torch.device("cuda")
    case = _case(keep_ratio=keep_ratio)
    model = pipeline.Pipeline(case, device)
    hidden = torch.randn(1, case.sequence, case.width, dtype=torch.bfloat16, device=device)
    angles = torch.randn(case.sequence, case.rotary_dim, device=device)
    with torch.no_grad():
        result = model(hidden, angles.cos(), angles.sin())
    assert result.shape == hidden.shape
    assert result.dtype == hidden.dtype
    assert model.key.weight.shape == (case.kv_heads * case.head_dim, case.width)
    assert torch.isfinite(result).all()


def test_unsupported_device_does_not_allocate_inputs_or_models(monkeypatch):
    unexpected = Mock(side_effect=AssertionError("allocated before support check"))
    monkeypatch.setattr(pipeline, "Pipeline", unexpected)
    monkeypatch.setattr(torch, "empty", unexpected)
    implementations = pipeline.implementations(_case(), torch.device("cpu"))
    assert len(implementations) == 2
    assert all(item.unsupported_reason for item in implementations)
    unexpected.assert_not_called()


def test_sparse_gqa_fusion_is_not_advertised_as_native(monkeypatch):
    mock_cuda_target(monkeypatch, (12, 0))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    with FakeTensorMode():
        implementations = pipeline.implementations(_case(keep_ratio=0.5), torch.device("cuda:0"))
    assert implementations[0].unsupported_reason is None
    assert "equal Q/KV heads" in implementations[1].unsupported_reason


def _fused_graph(sparse, argument_style):
    target = (
        sparse_output._projected_query_attention_output_op._opoverload
        if sparse
        else dense_output.projected_query_attention_output_op._opoverload
    )
    index = next(
        i
        for i, argument in enumerate(target._schema.arguments)
        if argument.name == "query_chunk_rows"
    )
    graph = torch.fx.Graph()
    operand = graph.placeholder("operand")
    args = (operand,) * index
    kwargs = {}
    if argument_style == "positional":
        args += (4096,)
    elif argument_style == "keyword":
        kwargs["query_chunk_rows"] = 4096
    node = graph.call_function(target, args=args, kwargs=kwargs)
    graph.output(node)
    return graph, node


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("argument_style", ["positional", "keyword", "default"])
def test_capture_reports_actual_window_without_rewriting_graph(sparse, argument_style):
    graph, node = _fused_graph(sparse, argument_style)
    args, kwargs = node.args, node.kwargs.copy()
    capture = pipeline.CaptureFusion(sparse=sparse)
    capture(graph, True)
    assert capture.query_chunk_rows == (None if argument_style == "default" else 4096)
    assert node.args == args
    assert node.kwargs == kwargs
    # Projection producers are required too; a lone output node is insufficient evidence.
    with pytest.raises(AssertionError):
        capture.check()
    capture.targets.extend(f"{capture.prefix}_project_{name}.default" for name in ("key", "value"))
    capture.check()
    capture(graph, True)
    with pytest.raises(AssertionError, match="one compiled graph"):
        capture.check()


def test_build_samples_reference_then_releases_full_output(monkeypatch):
    outputs = []

    def forward(hidden, cos, sin):
        tensor = torch.ones_like(hidden)
        outputs.append(ref(tensor))
        return tensor

    class _FakeModel:
        dtype = torch.bfloat16

        def eval(self):
            return self

        def __call__(self, hidden, cos, sin):
            return forward(hidden, cos, sin)

    monkeypatch.setattr(pipeline, "Pipeline", lambda *args: _FakeModel())
    case = _case(sequence=8193)
    operation = pipeline._build(case, torch.device("cpu"), fused=False)
    assert outputs[0]() is None
    actual = operation.run()
    quality = operation.check(actual)
    assert quality.sample_count == 64 * case.width
    assert quality.total_count == case.sequence * case.width
    assert quality.metrics.relative_l2_error == 0
    actual[:, -1] += 1
    assert operation.check(actual).metrics.relative_l2_error > 0
    actual[:, -1] = float("nan")
    assert operation.check(actual).metrics.actual_nonfinite_count == case.width


def test_fused_pipeline_build_resets_dynamo_across_cases(monkeypatch):
    original_compile = torch.compile

    def compile_eager(fn, *, fullgraph=False, options=None, **_kwargs):
        return original_compile(fn, fullgraph=fullgraph, backend="eager")

    monkeypatch.setattr(
        pipeline.Pipeline, "forward", lambda self, hidden, cos, sin: torch.zeros_like(hidden)
    )
    monkeypatch.setattr(
        pipeline.Pipeline, "fused", lambda self, hidden, cos, sin: torch.zeros_like(hidden)
    )
    monkeypatch.setattr(torch, "compile", compile_eager)
    monkeypatch.setattr(pipeline.CaptureFusion, "check", lambda self: None)

    torch.compiler.reset()
    try:
        with torch._dynamo.config.patch(recompile_limit=1):
            pipeline._build(_case(id="rotary-32", rotary_dim=32), torch.device("cpu"), fused=True)
            pipeline._build(_case(id="rotary-64", rotary_dim=64), torch.device("cpu"), fused=True)
    finally:
        torch.compiler.reset()
