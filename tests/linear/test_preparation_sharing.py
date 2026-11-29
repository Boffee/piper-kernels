"""Tests for shared input preparation across linear FX rewrites."""

import operator

import pytest
import torch
from _accelerators import (
    ensure_convrot_int8_linear_ops,
    ensure_nvfp4_linear_ops,
    mock_cuda_target,
)
from torch._subclasses.fake_tensor import FakeTensorMode

from piper_kernels import compile_options
from piper_kernels.weights.nvfp4 import PiperNVFP4Tensor


def _run_linear_post_grad_pass(graph: torch.fx.Graph) -> None:
    for compiler_pass in compile_options(linear=True)["post_grad_custom_pre_pass"]:
        compiler_pass(graph, is_inference=True)


def test_share_linear_preparations_preserves_consumer_order_and_meta() -> None:
    ensure_convrot_int8_linear_ops()
    with FakeTensorMode():
        fx_x = torch.empty((4, 64), dtype=torch.bfloat16, device="cuda")
        fx_w = torch.empty((64, 64), dtype=torch.int8, device="cuda")
        fx_s = torch.empty((64, 1), dtype=torch.float32, device="cuda")

    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = fx_x
    w1 = graph.placeholder("w1")
    w1.meta["val"] = fx_w
    s1 = graph.placeholder("s1")
    s1.meta["val"] = fx_s
    w2 = graph.placeholder("w2")
    w2.meta["val"] = fx_w
    s2 = graph.placeholder("s2")
    s2.meta["val"] = fx_s

    first = graph.call_function(
        torch.ops.piper_kernels.convrot_int8_linear.default,
        args=(x, w1, s1, None, 64, None, None),
    )
    first.meta["val"] = fx_x
    first.meta["eager_input_vals"] = (fx_x,)
    middle = graph.call_function(torch.relu, args=(first,))
    middle.meta["val"] = fx_x
    second = graph.call_function(
        torch.ops.piper_kernels.convrot_int8_linear.default,
        args=(x, w2, s2, None, 64, None, None),
    )
    second.meta["val"] = fx_x
    second.meta["eager_input_vals"] = (fx_x,)
    untouched = graph.call_function(
        torch.ops.piper_kernels.convrot_int8_linear.default,
        args=(middle, w1, s1, None, 64, None, None),
    )
    untouched.meta["val"] = fx_x
    graph.output((middle, second, untouched))

    _run_linear_post_grad_pass(graph)

    nodes = [node for node in graph.nodes if node.op == "call_function"]
    targets = [node.target for node in nodes]
    assert targets == [
        torch.ops.piper_kernels.convrot_int8_prepare_input.default,
        operator.getitem,
        operator.getitem,
        torch.ops.piper_kernels.convrot_int8_linear_prepared.default,
        torch.relu,
        torch.ops.piper_kernels.convrot_int8_linear_prepared.default,
        torch.ops.piper_kernels.convrot_int8_linear.default,
    ]
    assert middle.args[0] is nodes[3]
    assert untouched.args[0] is middle
    assert "val" in nodes[3].meta
    assert "eager_input_vals" not in nodes[3].meta
    assert "val" in nodes[5].meta
    assert "eager_input_vals" not in nodes[5].meta


def test_share_linear_preparations_rewrites_multiple_formats_in_one_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ensure_convrot_int8_linear_ops()
    ensure_nvfp4_linear_ops()
    mock_cuda_target(monkeypatch, (12, 0))
    with FakeTensorMode():
        fx_x = torch.empty((4, 64), dtype=torch.bfloat16, device="cuda")
        fx_w_int8 = torch.empty((64, 64), dtype=torch.int8, device="cuda")
        fx_s_int8 = torch.empty((64, 1), dtype=torch.float32, device="cuda")
        fx_ps = torch.empty((), dtype=torch.float32, device="cuda")
        weight_nvfp4 = PiperNVFP4Tensor.from_hp(
            torch.empty((64, 64), dtype=torch.bfloat16, device="cuda"),
            per_tensor_scale=fx_ps,
            is_swizzled_scales=True,
        )

    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = fx_x
    aps = graph.placeholder("aps")
    aps.meta["val"] = fx_ps
    w1 = graph.placeholder("w1")
    w1.meta["val"] = fx_w_int8
    s1 = graph.placeholder("s1")
    s1.meta["val"] = fx_s_int8
    w2 = graph.placeholder("w2")
    w2.meta["val"] = fx_w_int8
    s2 = graph.placeholder("s2")
    s2.meta["val"] = fx_s_int8
    wn1 = graph.placeholder("wn1")
    wn1.meta["val"] = weight_nvfp4.qdata
    sn1 = graph.placeholder("sn1")
    sn1.meta["val"] = weight_nvfp4.scale
    pn1 = graph.placeholder("pn1")
    pn1.meta["val"] = fx_ps
    wn2 = graph.placeholder("wn2")
    wn2.meta["val"] = weight_nvfp4.qdata
    sn2 = graph.placeholder("sn2")
    sn2.meta["val"] = weight_nvfp4.scale
    pn2 = graph.placeholder("pn2")
    pn2.meta["val"] = fx_ps

    i1 = graph.call_function(
        torch.ops.piper_kernels.convrot_int8_linear.default,
        args=(x, w1, s1, None, 64, None, None),
    )
    i1.meta["val"] = fx_x
    i2 = graph.call_function(
        torch.ops.piper_kernels.convrot_int8_linear.default,
        args=(x, w2, s2, None, 64, None, None),
    )
    i2.meta["val"] = fx_x
    n1 = graph.call_function(
        torch.ops.piper_kernels.nvfp4_linear.default,
        args=(x, wn1, sn1, pn1, aps, None, False),
    )
    n1.meta["val"] = fx_x
    n2 = graph.call_function(
        torch.ops.piper_kernels.nvfp4_linear.default,
        args=(x, wn2, sn2, pn2, aps, None, False),
    )
    n2.meta["val"] = fx_x
    graph.output((i1, i2, n1, n2))

    _run_linear_post_grad_pass(graph)

    targets = [node.target for node in graph.nodes if node.op == "call_function"]
    assert targets.count(torch.ops.piper_kernels.convrot_int8_prepare_input.default) == 1
    assert targets.count(torch.ops.piper_kernels.convrot_int8_linear_prepared.default) == 2
    assert targets.count(torch.ops.piper_kernels.nvfp4_prepare_input.default) == 1
    assert targets.count(torch.ops.piper_kernels.nvfp4_linear_prepared.default) == 2
