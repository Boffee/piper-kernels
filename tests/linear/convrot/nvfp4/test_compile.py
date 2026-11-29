"""Tests for ConvRot NVFP4 preparation sharing during compilation."""

from __future__ import annotations

import pytest
import torch
from _accelerators import (
    ensure_nvfp4_linear_ops,
    exact_sm120_available,
)
from _compile_capture import TargetCapturePass
from torch._inductor.decomposition import select_decomp_table
from torch.fx.experimental.proxy_tensor import make_fx
from torch.nn import functional as F  # noqa: N812

from piper_kernels import compile_options
from piper_kernels.weights.convrot.nvfp4 import ConvRotNVFP4Tensor
from piper_kernels.weights.nvfp4 import PiperNVFP4Tensor


def _rotate_groups(tensor: torch.Tensor, group_size: int) -> torch.Tensor:
    h4 = torch.tensor(
        ((1, 1, 1, -1), (1, 1, -1, 1), (1, -1, 1, 1), (-1, 1, 1, 1)),
        device=tensor.device,
        dtype=tensor.dtype,
    )
    hadamard = h4
    while hadamard.shape[0] < group_size:
        hadamard = torch.kron(hadamard, h4)
    hadamard = hadamard / (group_size**0.5)
    return (tensor.reshape(*tensor.shape[:-1], -1, group_size) @ hadamard).reshape_as(tensor)


def _scale_shape(rows: int, features: int) -> torch.Size:
    return PiperNVFP4Tensor.from_hp(
        torch.empty((rows, features), dtype=torch.bfloat16, device="meta"),
        is_swizzled_scales=True,
    ).scale.shape


def _placeholder(graph: torch.fx.Graph, name: str, value: torch.Tensor) -> torch.fx.Node:
    node = graph.placeholder(name)
    node.meta["val"] = value
    return node


def _linear(
    graph: torch.fx.Graph,
    input: torch.fx.Node,  # noqa: A002 - match linear terminology
    qdata: torch.fx.Node,
    scale: torch.fx.Node,
    global_scale: torch.fx.Node,
    activation_scale: torch.fx.Node | None,
    *,
    dynamic: bool = False,
    group_size: int | None = 16,
    high_first: bool = False,
) -> torch.fx.Node:
    ensure_nvfp4_linear_ops()
    args = (input, qdata, scale, global_scale, activation_scale, None, dynamic, high_first)
    if group_size is not None:
        args = (*args, False, group_size)
    node = graph.call_function(torch.ops.piper_kernels.nvfp4_linear.default, args)
    input_value = input.meta.get("val")
    qdata_value = qdata.meta["val"]
    if isinstance(input_value, torch.Tensor):
        node.meta["val"] = input_value.new_empty((*input_value.shape[:-1], qdata_value.shape[0]))
    return node


def _operands(
    graph: torch.fx.Graph,
    input_value: torch.Tensor,
) -> tuple[torch.fx.Node, ...]:
    input = _placeholder(graph, "input", input_value)  # noqa: A001
    input_features = input_value.shape[-1]
    qdata = _placeholder(
        graph,
        "qdata",
        torch.empty(128, input_features // 2, dtype=torch.uint8, device="meta"),
    )
    scale = _placeholder(
        graph,
        "scale",
        torch.empty(
            _scale_shape(128, input_features),
            dtype=torch.float8_e4m3fn,
            device="meta",
        ),
    )
    global_scale = _placeholder(graph, "global_scale", torch.empty((), device="meta"))
    activation_scale = _placeholder(
        graph,
        "activation_scale",
        torch.empty((), device="meta"),
    )
    return input, qdata, scale, global_scale, activation_scale


def _run_compile_pass(graph: torch.fx.Graph, *, is_inference: bool = True) -> None:
    torch.fx.GraphModule({}, graph)
    passes = compile_options()["post_grad_custom_pre_pass"]
    assert isinstance(passes, tuple)
    for compiler_pass in passes:
        compiler_pass(graph, is_inference=is_inference)


def test_pass_shares_compatible_preparation_and_canonicalizes_scale_variants() -> None:
    graph = torch.fx.Graph()
    input, qdata, scale, global_scale, activation_scale = _operands(  # noqa: A001
        graph,
        torch.empty(2, 17, 256, device="meta", dtype=torch.bfloat16),
    )
    other_activation_scale = _placeholder(
        graph,
        "other_activation_scale",
        torch.empty((), device="meta"),
    )
    first = _linear(graph, input, qdata, scale, global_scale, activation_scale)
    second = _linear(graph, input, qdata, scale, global_scale, activation_scale)
    other = _linear(graph, input, qdata, scale, global_scale, other_activation_scale)
    graph.output((first, second, other))

    _run_compile_pass(graph)

    targets = [node.target for node in graph.nodes if node.op == "call_function"]
    assert targets.count(torch.ops.piper_kernels.nvfp4_prepare_input.default) == 2
    assert targets.count(torch.ops.piper_kernels.nvfp4_linear_prepared.default) == 3
    assert torch.ops.piper_kernels.nvfp4_linear.default not in targets
    assert targets.count(torch.ops.aten.reshape.default) == 3
    graph.lint()


def test_pass_never_shares_different_rotation_groups() -> None:
    graph = torch.fx.Graph()
    input, qdata, scale, global_scale, activation_scale = _operands(  # noqa: A001
        graph,
        torch.empty(17, 256, device="meta", dtype=torch.bfloat16),
    )
    first = _linear(graph, input, qdata, scale, global_scale, activation_scale)
    second = _linear(graph, input, qdata, scale, global_scale, activation_scale)
    other_group = _linear(
        graph,
        input,
        qdata,
        scale,
        global_scale,
        activation_scale,
        group_size=64,
    )
    graph.output((first, second, other_group))

    _run_compile_pass(graph)

    targets = [node.target for node in graph.nodes if node.op == "call_function"]
    assert targets.count(torch.ops.piper_kernels.nvfp4_prepare_input.default) == 1
    assert targets.count(torch.ops.piper_kernels.nvfp4_linear_prepared.default) == 2
    assert targets.count(torch.ops.piper_kernels.nvfp4_linear.default) == 1
    graph.lint()


def test_mixed_projections_share_only_matching_basis_scale_mode_and_nibble_order() -> None:
    graph = torch.fx.Graph()
    *storage, _ = _operands(graph, torch.empty(17, 256, device="meta", dtype=torch.bfloat16))
    settings = [
        (None, False, False),
        (16, False, False),
        (64, False, False),
        (64, True, False),
        (64, False, True),
    ]
    graph.output(
        tuple(
            _linear(graph, *storage, None, group_size=group, dynamic=dynamic, high_first=high_first)
            for group, dynamic, high_first in settings
            for _ in range(2)
        )
    )

    _run_compile_pass(graph)

    preparations = graph.find_nodes(
        op="call_function", target=torch.ops.piper_kernels.nvfp4_prepare_input.default
    )
    assert len(preparations) == len(settings)
    assert {(n.kwargs.get("group_size"), n.args[2], n.args[4]) for n in preparations} == set(
        settings
    )
    projections = graph.find_nodes(
        op="call_function", target=torch.ops.piper_kernels.nvfp4_linear_prepared.default
    )
    assert len(projections) == 2 * len(settings)
    for prepare in preparations:
        assert sum(node.args[0].args[0] is prepare for node in projections) == 2
    graph.lint()


def test_pass_leaves_eligible_singleton_semantic() -> None:
    graph = torch.fx.Graph()
    operands = _operands(
        graph,
        torch.empty(17, 256, device="meta", dtype=torch.bfloat16),
    )
    projected = _linear(graph, *operands)
    graph.output(projected)

    _run_compile_pass(graph)

    targets = [node.target for node in graph.nodes if node.op == "call_function"]
    assert targets.count(torch.ops.piper_kernels.nvfp4_linear.default) == 1
    assert torch.ops.piper_kernels.nvfp4_prepare_input.default not in targets
    assert torch.ops.piper_kernels.nvfp4_linear_prepared.default not in targets
    graph.lint()


@pytest.mark.parametrize(
    "case",
    [
        "missing-metadata",
        "unsupported-group",
        "boolean-group",
        "wrong-group-width",
        "fp64-input",
    ],
)
def test_pass_fails_closed_for_malformed_semantic_linears(case: str) -> None:
    graph = torch.fx.Graph()
    input_features = 240 if case == "wrong-group-width" else 256
    input_dtype = torch.float64 if case == "fp64-input" else torch.bfloat16
    operands = list(
        _operands(
            graph,
            torch.empty(17, input_features, device="meta", dtype=input_dtype),
        )
    )
    if case == "missing-metadata":
        operands[0].meta.clear()
    group_size: int | bool = 16
    if case == "unsupported-group":
        group_size = 32
    elif case == "boolean-group":
        group_size = True
    elif case == "wrong-group-width":
        group_size = 64
    first = _linear(graph, *operands, group_size=group_size)
    second = _linear(graph, *operands, group_size=group_size)
    graph.output((first, second))
    original = str(graph)

    _run_compile_pass(graph)

    assert str(graph) == original


def test_pass_does_not_rewrite_training_graph() -> None:
    graph = torch.fx.Graph()
    operands = _operands(
        graph,
        torch.empty(17, 256, device="meta", dtype=torch.bfloat16),
    )
    first = _linear(graph, *operands)
    second = _linear(graph, *operands)
    graph.output((first, second))
    original = str(graph)

    _run_compile_pass(graph, is_inference=False)

    assert str(graph) == original


@pytest.mark.parametrize("external_consumer", [False, True])
def test_pass_coalesces_duplicate_input_casts_and_shares_preparation(
    external_consumer: bool,
) -> None:
    graph = torch.fx.Graph()
    raw = _placeholder(graph, "raw", torch.empty(17, 256, device="meta", dtype=torch.float32))
    cast_0 = graph.call_function(
        torch.ops.prims.convert_element_type.default, (raw, torch.bfloat16)
    )
    cast_0.meta["val"] = torch.empty(17, 256, device="meta", dtype=torch.bfloat16)
    cast_1 = graph.call_function(
        torch.ops.prims.convert_element_type.default, (raw, torch.bfloat16)
    )
    cast_1.meta["val"] = torch.empty(17, 256, device="meta", dtype=torch.bfloat16)
    _, qdata, scale, global_scale, activation_scale = _operands(
        graph,
        torch.empty(17, 256, device="meta", dtype=torch.bfloat16),
    )
    first = _linear(graph, cast_0, qdata, scale, global_scale, activation_scale)
    second = _linear(graph, cast_1, qdata, scale, global_scale, activation_scale)
    graph.output((first, second, cast_0) if external_consumer else (first, second))

    _run_compile_pass(graph)

    targets = [node.target for node in graph.nodes if node.op == "call_function"]
    assert targets.count(torch.ops.prims.convert_element_type.default) == (
        2 if external_consumer else 1
    )
    assert targets.count(torch.ops.piper_kernels.nvfp4_prepare_input.default) == (
        0 if external_consumer else 1
    )
    assert targets.count(torch.ops.piper_kernels.nvfp4_linear_prepared.default) == (
        0 if external_consumer else 2
    )
    assert targets.count(torch.ops.piper_kernels.nvfp4_linear.default) == (
        2 if external_consumer else 0
    )
    graph.lint()


def test_compile_options_install_idempotent_pass() -> None:
    options = compile_options({"max_autotune": True})

    assert options["max_autotune"] is True
    passes = options["post_grad_custom_pre_pass"]
    assert isinstance(passes, tuple)
    assert len(passes) == 1
    assert compile_options(options) == options


@pytest.mark.gpu
@pytest.mark.parametrize(("dynamic", "group_size"), [(False, 16), (True, 64)])
@pytest.mark.skipif(
    not exact_sm120_available(),
    reason="requires exact NVIDIA SM120",
)
def test_cuda_compile_shares_three_projections(dynamic: bool, group_size: int) -> None:
    torch.manual_seed(621 + group_size + dynamic)
    input = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)  # noqa: A001
    rotated_input = _rotate_groups(input, group_size)
    activation_scale = (
        None if dynamic else (rotated_input.abs().amax().to(torch.float32) / (448.0 * 6.0))
    )
    weights = []
    biases = []
    for _ in range(3):
        dense_weight = torch.randn(128, 256, device="cuda", dtype=torch.bfloat16)
        weights.append(
            ConvRotNVFP4Tensor.from_hp(
                dense_weight,
                compute_per_tensor_scale=True,
                act_per_tensor_scale=activation_scale,
                is_swizzled_scales=True,
                act_quant="dynamic" if dynamic else "static",
                group_size=group_size,
            )
        )
        biases.append(torch.randn(128, device="cuda", dtype=torch.bfloat16))

    def projections(value: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return tuple(
            F.linear(value, weight, bias) for weight, bias in zip(weights, biases, strict=True)
        )

    expected = projections(input)
    capture = TargetCapturePass()
    options = capture.wrap_options(compile_options())
    actual = torch.compile(projections, fullgraph=True, options=options)(input)

    for reference, result in zip(expected, actual, strict=True):
        assert torch.equal(result, reference)
    assert capture.targets.count(torch.ops.piper_kernels.nvfp4_prepare_input.default) == 1
    assert capture.targets.count(torch.ops.piper_kernels.nvfp4_linear_prepared.default) == 3
    assert torch.ops.piper_kernels.nvfp4_linear.default not in capture.targets


@pytest.mark.parametrize("group_size", [16, 64])
@pytest.mark.parametrize("dynamic", [False, True])
def test_pass_folds_gelu_tanh_input_for_convrot_nvfp4(group_size: int, dynamic: bool) -> None:
    qdata = torch.empty(128, 128, dtype=torch.uint8, device="meta")
    scale = torch.empty(_scale_shape(128, 256), dtype=torch.float8_e4m3fn, device="meta")
    global_scale = torch.empty((), device="meta")
    act_scale = None if dynamic else torch.empty((), device="meta")
    weight = ConvRotNVFP4Tensor(
        qdata,
        scale,
        16,
        torch.bfloat16,
        group_size,
        global_scale,
        act_scale,
        True,
        "dynamic" if dynamic else "static",
    )
    bias = torch.empty(128, dtype=torch.bfloat16, device="meta")
    x = torch.empty(17, 256, dtype=torch.bfloat16, device="meta")

    def activated_projection(value: torch.Tensor) -> torch.Tensor:
        return F.linear(F.gelu(value, approximate="tanh"), weight, bias)

    module = make_fx(
        activated_projection,
        decomposition_table=select_decomp_table(),
    )(x)
    passes = compile_options()["post_grad_custom_pre_pass"]
    assert isinstance(passes, tuple)
    for compiler_pass in passes:
        compiler_pass(module.graph, is_inference=True)

    targets = [node.target for node in module.graph.nodes if node.op == "call_function"]
    assert torch.ops.piper_kernels.nvfp4_linear.default not in targets
    preparations = module.graph.find_nodes(
        op="call_function", target=torch.ops.piper_kernels.nvfp4_prepare_input.default
    )
    assert len(preparations) == 1
    assert preparations[0].args[3] == "gelu_tanh"
    assert preparations[0].kwargs.get("group_size") == group_size
    assert targets.count(torch.ops.piper_kernels.nvfp4_linear_prepared.default) == 1
    module.graph.lint()


@pytest.mark.gpu
@pytest.mark.parametrize(("dynamic", "group_size"), [(False, 16), (True, 64)])
@pytest.mark.skipif(
    not exact_sm120_available(),
    reason="requires exact NVIDIA SM120",
)
def test_cuda_compile_folds_convrot_gelu_tanh_input(dynamic: bool, group_size: int) -> None:
    torch.manual_seed(625 + group_size + dynamic)
    input_tensor = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
    activated = F.gelu(input_tensor, approximate="tanh")
    rotated = _rotate_groups(activated, group_size)
    activation_scale = None if dynamic else (rotated.abs().amax().to(torch.float32) / (448.0 * 6.0))
    dense_weight = torch.randn(128, 256, device="cuda", dtype=torch.bfloat16)
    weight = ConvRotNVFP4Tensor.from_hp(
        dense_weight,
        compute_per_tensor_scale=True,
        act_per_tensor_scale=activation_scale,
        is_swizzled_scales=True,
        act_quant="dynamic" if dynamic else "static",
        group_size=group_size,
    )
    bias = torch.randn(128, device="cuda", dtype=torch.bfloat16)

    def projection(value: torch.Tensor) -> torch.Tensor:
        return F.linear(F.gelu(value, approximate="tanh"), weight, bias)

    with torch.inference_mode():
        expected = projection(input_tensor)
        capture = TargetCapturePass()
        torch._dynamo.reset()
        actual = torch.compile(
            projection, fullgraph=True, options=capture.wrap_options(compile_options())
        )(input_tensor)
        prepared = torch.ops.piper_kernels.nvfp4_prepare_input.default(
            input_tensor,
            activation_scale,
            dynamic,
            "gelu_tanh",
            False,
            group_size=group_size,
        )
        fused_reference = torch.ops.piper_kernels.nvfp4_linear_prepared.default(
            *prepared,
            weight.qdata,
            weight.scale,
            weight.per_tensor_scale,
            bias,
            input_tensor.dtype,
        )

    assert torch.equal(actual, fused_reference)
    # Fused FP32 GELU avoids the eager BF16 round-trip before rotation and 4-bit quantization.
    relative_l2 = (actual.float() - expected.float()).norm() / expected.float().norm()
    assert relative_l2 < 0.05
    assert capture.targets.count(torch.ops.piper_kernels.nvfp4_prepare_input.default) == 1
    assert capture.targets.count(torch.ops.piper_kernels.nvfp4_linear_prepared.default) == 1
    assert torch.ops.piper_kernels.nvfp4_linear.default not in capture.targets
