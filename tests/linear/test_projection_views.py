"""Projection normalization preserves shapes, metadata, and external consumers."""

import pytest
import torch
from _accelerators import (
    convrot_int8_w8a8_available,
    ensure_convrot_int8_linear_ops,
)
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx
from torch.fx.experimental.symbolic_shapes import ShapeEnv

from piper_kernels import compile_options


def _run_projection_view_pass(graph: torch.fx.Graph) -> bool:
    before = str(graph)
    for compiler_pass in compile_options(attention=True)["post_grad_custom_pre_pass"]:
        compiler_pass(graph, is_inference=True)
    return str(graph) != before


def _linear_op():
    ensure_convrot_int8_linear_ops()
    return torch.ops.piper_kernels.convrot_int8_linear


@pytest.mark.parametrize("device", ["meta", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_sibling_convrot_int8_projections_share_one_batched_input_cast(device):
    if device == "cuda" and not convrot_int8_w8a8_available():
        pytest.skip("CUDA execution requires a ConvRot INT8 W8A8 backend")

    def projections(source, weight_a, scale_a, weight_b, scale_b):
        def project(weight, scale):
            cast = torch.ops.prims.convert_element_type.default(source, torch.bfloat16)
            return _linear_op()(cast.flatten(0, 1), weight, scale, None, 64).reshape(2, 16, 128)

        return (
            project(weight_a, scale_a),
            project(weight_b, scale_b),
        )

    with torch.device(device):
        args = (
            torch.randn(2, 16, 256),
            torch.randint(-127, 128, (128, 256), dtype=torch.int8),
            torch.full((128, 1), 0.01),
            torch.randint(-127, 128, (128, 256), dtype=torch.int8),
            torch.full((128, 1), 0.02),
        )
    module = make_fx(projections, tracing_mode="fake")(*args)
    (attention_pass,) = compile_options(attention=True)["post_grad_custom_pre_pass"]
    attention_pass(module.graph, is_inference=True)
    module.graph.lint()
    (cast,) = module.graph.find_nodes(
        op="call_function", target=torch.ops.prims.convert_element_type.default
    )
    (output,) = module.graph.find_nodes(op="output")
    assert set(cast.users) == set(output.args[0])
    module.recompile()
    torch.testing.assert_close(module(*args), projections(*args), rtol=0, atol=0)


def _graph(source_shape=(2, 3, 64), *, reshape=torch.ops.aten.reshape.default):
    graph = torch.fx.Graph()
    source = graph.placeholder("source")
    source.meta["val"] = torch.empty(source_shape, dtype=torch.bfloat16)
    weight = graph.placeholder("weight")
    scale = graph.placeholder("scale")
    rows = source.meta["val"].numel() // source_shape[-1]
    flattened = graph.call_function(reshape, (source, (-1, source_shape[-1])))
    flattened.meta["val"] = source.meta["val"].reshape(rows, source_shape[-1])
    args = (flattened, weight, scale, None, 64)
    linear = graph.call_function(_linear_op().default, args)
    linear.meta["val"] = torch.empty((rows, 128), dtype=torch.bfloat16)
    leading_dimensions = tuple(
        graph.call_function(torch.ops.aten.sym_size.int, (source, index))
        if isinstance(size, torch.SymInt)
        else size
        for index, size in enumerate(source_shape[:-1])
    )
    restored = graph.call_function(reshape, (linear, (*leading_dimensions, 128)))
    restored.meta["val"] = linear.meta["val"].reshape(*source_shape[:-1], 128)
    restored.meta["eager_input_vals"] = (linear.meta["val"], restored.args[1])
    graph.output(restored)
    return graph, source, flattened, linear, restored


@pytest.mark.parametrize("shape", [(6, 64), (2, 3, 64), (2, 3, 4, 64), (0, 3, 64)])
@pytest.mark.parametrize(
    "reshape",
    [
        pytest.param(torch.ops.aten.reshape.default, id="reshape"),
        pytest.param(torch.ops.aten.view.default, id="view"),
        pytest.param(torch.ops.aten._unsafe_view.default, id="unsafe_view"),
    ],
)
def test_normalization_preserves_projection_operands_and_output_metadata(shape, reshape):
    graph, source, flattened, linear, restored = _graph(shape, reshape=reshape)
    operands = linear.args[1:]
    output_value = restored.meta["val"]

    assert _run_projection_view_pass(graph)
    assert linear.args == (source, *operands)
    assert linear.meta["val"] is output_value
    assert "eager_input_vals" not in linear.meta
    assert list(graph.nodes)[-1].args == (linear,)
    assert flattened not in graph.nodes
    assert restored not in graph.nodes
    assert not _run_projection_view_pass(graph)
    graph.lint()


def test_symbolic_leading_dimensions_do_not_add_guards():
    shape_env = ShapeEnv()
    with FakeTensorMode(shape_env=shape_env):
        batch, tokens = (shape_env.create_unbacked_symint() for _ in range(2))
        graph, source, _, linear, restored = _graph((batch, tokens, 64))
        output_value = restored.meta["val"]
        guards = tuple(shape_env.guards)
        assert _run_projection_view_pass(graph)
        assert linear.args[0] is source
        assert linear.meta["val"] is output_value
        assert tuple(shape_env.guards) == guards


@pytest.mark.parametrize("consumer", ["input_view", "linear", "restored"])
def test_external_consumers_keep_their_shapes(consumer):
    graph, source, flattened, linear, restored = _graph()
    exposed = {"input_view": flattened, "linear": linear, "restored": restored}[consumer]
    output = list(graph.nodes)[-1]
    with graph.inserting_before(output):
        extra = graph.call_function(torch.ops.aten.sigmoid.default, (exposed,))
    output.args = ((restored, extra),)
    shape = exposed.meta["val"].shape

    assert _run_projection_view_pass(graph) == (consumer != "linear")
    assert extra.args[0].meta["val"].shape == shape
    if consumer == "input_view":
        assert extra.args[0] is flattened
        assert linear.args[0] is source
    elif consumer == "restored":
        assert extra.args[0] is linear
        assert len(linear.users) == 2
    graph.lint()


@pytest.mark.parametrize(
    "failure", ["feature_axis", "leading_order", "noncontiguous", "dtype", "missing_metadata"]
)
def test_unsupported_reshape_layouts_remain_unchanged(failure):
    graph, source, flattened, linear, restored = _graph()
    if failure == "feature_axis":
        flattened.args = (source, (3, 128))
        flattened.meta["val"] = source.meta["val"].reshape(3, 128)
    elif failure == "leading_order":
        restored.args = (linear, (3, 2, 128))
        restored.meta["val"] = linear.meta["val"].reshape(3, 2, 128)
    elif failure == "noncontiguous":
        source.meta["val"] = torch.empty(3, 2, 64, dtype=torch.bfloat16).transpose(0, 1)
    elif failure == "dtype":
        restored.meta["val"] = restored.meta["val"].float()
    else:
        del flattened.meta["val"]
    original = str(graph)
    assert not _run_projection_view_pass(graph)
    assert str(graph) == original


def test_attention_head_reshape_is_preserved():
    graph, _, _, linear, restored = _graph()
    output = list(graph.nodes)[-1]
    with graph.inserting_before(output):
        heads = graph.call_function(torch.ops.aten.reshape.default, (restored, (2, 3, 2, 64)))
    heads.meta["val"] = restored.meta["val"].reshape(2, 3, 2, 64)
    output.args = (heads,)
    assert _run_projection_view_pass(graph)
    assert heads.args == (linear, (2, 3, 2, 64))
    graph.lint()
