"""Projection normalization preserves shapes, metadata, and external consumers."""

import pytest
import torch
from _accelerators import (
    ensure_convrot_int8_linear_ops,
    ensure_nvfp4_linear_ops,
    exact_sm120_available,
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


_TARGETS = ["convrot_int8", "nvfp4", "convrot_nvfp4"]


def _linear_op(name: str):
    if name == "convrot_int8":
        ensure_convrot_int8_linear_ops()
        return torch.ops.piper_kernels.convrot_int8_linear
    ensure_nvfp4_linear_ops()
    return torch.ops.piper_kernels.nvfp4_linear


@pytest.mark.parametrize("device", ["meta", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_mixed_linear_formats_share_one_batched_input_cast(device):
    if device == "cuda" and not exact_sm120_available():
        pytest.skip("CUDA execution requires SM120 for NVFP4")

    def projections(source, int8_weight, int8_scale, fp4_weight, fp4_scale):
        def project(target, *operands):
            cast = torch.ops.prims.convert_element_type.default(source, torch.bfloat16)
            return target(cast.flatten(0, 1), *operands).reshape(2, 16, 128)

        fp4_args = (fp4_weight, fp4_scale, None, None, None, True)
        return (
            project(_linear_op("convrot_int8"), int8_weight, int8_scale, None, 64),
            project(_linear_op("nvfp4"), *fp4_args),
            project(_linear_op("convrot_nvfp4"), *fp4_args, False, False, 64),
        )

    with torch.device(device):
        args = (
            torch.randn(2, 16, 256),
            torch.randint(-127, 128, (128, 256), dtype=torch.int8),
            torch.full((128, 1), 0.01),
            torch.randint(256, (128, 128), dtype=torch.uint8),
            torch.ones(32, 64).to(torch.float8_e4m3fn),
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


def _graph(target, source_shape=(2, 3, 64), *, reshape=torch.ops.aten.reshape.default):
    graph = torch.fx.Graph()
    source = graph.placeholder("source")
    source.meta["val"] = torch.empty(source_shape, dtype=torch.bfloat16)
    weight = graph.placeholder("weight")
    scale = graph.placeholder("scale")
    rows = source.meta["val"].numel() // source_shape[-1]
    flattened = graph.call_function(reshape, (source, (-1, source_shape[-1])))
    flattened.meta["val"] = source.meta["val"].reshape(rows, source_shape[-1])
    if target == "convrot_int8":
        args = (flattened, weight, scale, None, 64)
    else:
        args = (flattened, weight, scale, None, None, None, True)
        args += (True, False, 64) if target == "convrot_nvfp4" else (True,)
    linear = graph.call_function(_linear_op(target).default, args)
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


@pytest.mark.parametrize("target", _TARGETS)
@pytest.mark.parametrize("shape", [(6, 64), (2, 3, 64), (2, 3, 4, 64), (0, 3, 64)])
@pytest.mark.parametrize(
    "reshape",
    [
        pytest.param(torch.ops.aten.reshape.default, id="reshape"),
        pytest.param(torch.ops.aten.view.default, id="view"),
        pytest.param(torch.ops.aten._unsafe_view.default, id="unsafe_view"),
    ],
)
def test_normalization_preserves_projection_operands_and_output_metadata(target, shape, reshape):
    graph, source, flattened, linear, restored = _graph(target, shape, reshape=reshape)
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


@pytest.mark.parametrize("target", _TARGETS)
def test_symbolic_leading_dimensions_do_not_add_guards(target):
    shape_env = ShapeEnv()
    with FakeTensorMode(shape_env=shape_env):
        batch, tokens = (shape_env.create_unbacked_symint() for _ in range(2))
        graph, source, _, linear, restored = _graph(target, (batch, tokens, 64))
        output_value = restored.meta["val"]
        guards = tuple(shape_env.guards)
        assert _run_projection_view_pass(graph)
        assert linear.args[0] is source
        assert linear.meta["val"] is output_value
        assert tuple(shape_env.guards) == guards


@pytest.mark.parametrize("target", _TARGETS)
@pytest.mark.parametrize("consumer", ["input_view", "linear", "restored"])
def test_external_consumers_keep_their_shapes(target, consumer):
    graph, source, flattened, linear, restored = _graph(target)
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
    graph, source, flattened, linear, restored = _graph("convrot_int8")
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
    graph, _, _, linear, restored = _graph("convrot_int8")
    output = list(graph.nodes)[-1]
    with graph.inserting_before(output):
        heads = graph.call_function(torch.ops.aten.reshape.default, (restored, (2, 3, 2, 64)))
    heads.meta["val"] = restored.meta["val"].reshape(2, 3, 2, 64)
    output.args = (heads,)
    assert _run_projection_view_pass(graph)
    assert heads.args == (linear, (2, 3, 2, 64))
    graph.lint()
