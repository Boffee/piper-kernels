"""Functional residual-add FX graph emission via ``compile_options``."""

import operator

import torch
from _accelerators import mock_triton_driver
from torch._subclasses.fake_tensor import FakeTensorMode

from piper_kernels import compile_options

_aten = torch.ops.aten


def test_call_functional_returns_the_new_base_of_a_wrapped_mutation(monkeypatch):
    mock_triton_driver(monkeypatch, backend="cuda", arch=120)
    graph = torch.fx.Graph()
    with FakeTensorMode():
        hidden_val = torch.empty((1, 8, 16), device="cuda:0", dtype=torch.bfloat16)
        gate_val = torch.empty((3, 16), device="cuda:0", dtype=torch.bfloat16)
        indices_val = torch.empty((8,), device="cuda:0", dtype=torch.int64)
        update_val = torch.empty((1, 8, 16), device="cuda:0", dtype=torch.bfloat16)

        base = graph.placeholder("base")
        gate = graph.placeholder("gate")
        gate_indices = graph.placeholder("gate_indices")
        update = graph.placeholder("update")
        for node, val in zip(
            (base, gate, gate_indices, update),
            (hidden_val, gate_val, indices_val, update_val),
            strict=True,
        ):
            node.meta["val"] = val

        selected = graph.call_function(_aten.index.Tensor, (gate, [gate_indices]))
        selected.meta["val"] = torch.empty((8, 16), device="cuda:0", dtype=torch.bfloat16)
        scaled = graph.call_function(_aten.mul.Tensor, (selected, update))
        scaled.meta["val"] = torch.empty((1, 8, 16), device="cuda:0", dtype=torch.bfloat16)
        total = graph.call_function(_aten.add.Tensor, (base, scaled))
        total.meta["val"] = torch.empty((1, 8, 16), device="cuda:0", dtype=torch.bfloat16)
        graph.call_function(_aten.copy_.default, (base, total))
        graph.output(None)

        passes = compile_options(linear=False, residual_updates=True)["post_grad_custom_pre_pass"]
        assert isinstance(passes, tuple)
        for compiler_pass in passes:
            compiler_pass(graph, is_inference=True)

    (copy_node,) = (node for node in graph.nodes if node.target is _aten.copy_.default)
    added = copy_node.args[1]
    assert isinstance(added, torch.fx.Node)
    (call,) = added.all_input_nodes
    assert added.target is operator.getitem
    assert added.args == (call, 1)
    assert call.target is torch.ops.higher_order.auto_functionalized
    assert call.args == (torch.ops.piper_kernels.residual_add_.default,)
    assert call.kwargs == {
        "base": base,
        "update": update,
        "gate": gate,
        "gate_indices": gate_indices,
        "python_indexing": True,
    }
