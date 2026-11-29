"""Tests for distributed TP+SP linear all-gather FX folding."""

from __future__ import annotations

import operator

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv

from ._distributed_helpers import (
    AUTO_FUNCTIONALIZED,
    DENSE_RESIDUAL_ADD,
    DEVICE,
    add_sequence_all_gather,
    fake_triton_device,
    has_c10d_collectives,
    run_post_grad_pass,
)

_ = fake_triton_device
_ops = torch.ops.piper_kernels
_c10d = torch.ops._c10d_functional
_aten = torch.ops.aten


@pytest.mark.parametrize(
    ("batch", "dynamic", "prepare_args", "prepare_kwargs"),
    [
        pytest.param(1, False, (64, None), {}, id="explicit-activation"),
        pytest.param(2, False, (64,), {}, id="omitted-defaults"),
        pytest.param(1, True, (), {"group_size": 64}, id="keyword-group-size"),
        pytest.param(2, True, (64, None, None), {}, id="all-positional"),
    ],
)
def test_fold_quantized_all_gather_fx_shapes_and_symint(
    fake_triton_device: None,
    batch: int,
    dynamic: bool,
    prepare_args: tuple[int | None, ...],
    prepare_kwargs: dict[str, int],
) -> None:
    shape_env = ShapeEnv()
    with FakeTensorMode(shape_env=shape_env):
        graph = torch.fx.Graph()
        hidden = 128
        local_seq_concrete = 64
        x_local = graph.placeholder("x_local")
        if dynamic:
            t_local = shape_env.create_unbacked_symint()
            x_val = torch.empty((batch, t_local, hidden), device=DEVICE, dtype=torch.bfloat16)
            x_local.meta["val"] = x_val
            local_seq_expr: int | torch.SymInt = x_val.shape[1]
            t_node = graph.call_function(_aten.sym_size.int, args=(x_local, 1))
            t_node.meta["val"] = local_seq_expr
            full_seq_node = graph.call_function(operator.mul, args=(t_node, 2))
            full_seq_node.meta["val"] = local_seq_expr * 2
            batch_node = graph.call_function(_aten.sym_size.int, args=(x_local, 0))
            batch_node.meta["val"] = batch
            full_seq_arg: torch.fx.Node | int = full_seq_node
            batch_split_arg: torch.fx.Node | int | None = batch_node
        else:
            x_val = torch.empty(
                (batch, local_seq_concrete, hidden), device=DEVICE, dtype=torch.bfloat16
            )
            x_local.meta["val"] = x_val
            local_seq_expr = local_seq_concrete
            full_seq_arg = local_seq_concrete * 2
            batch_split_arg = batch

        ag_out, _ = add_sequence_all_gather(
            graph,
            x_local,
            batch=batch,
            local_seq=local_seq_expr,
            full_seq_arg=full_seq_arg,
            hidden=hidden,
            batch_split_arg=batch_split_arg,
        )
        sym_seq = graph.call_function(_aten.sym_size.int, args=(ag_out, 1))
        sym_seq.meta["val"] = local_seq_expr * 2

        prep = graph.call_function(
            _ops.convrot_int8_prepare_input.default,
            args=(ag_out, *prepare_args),
            kwargs=prepare_kwargs,
        )
        q_full_val = torch.empty(
            (batch, local_seq_expr * 2, hidden), device=DEVICE, dtype=torch.int8
        )
        s_full_val = torch.empty((batch, local_seq_expr * 2), device=DEVICE, dtype=torch.float32)
        prep.meta["val"] = (q_full_val, s_full_val)
        q_item = graph.call_function(operator.getitem, args=(prep, 0))
        q_item.meta["val"] = q_full_val
        s_item = graph.call_function(operator.getitem, args=(prep, 1))
        s_item.meta["val"] = s_full_val
        graph.output((q_item, s_item, sym_seq))

        run_post_grad_pass(graph, linear=True)
        graph.lint()
        targets = [n.target for n in graph.nodes if n.op == "call_function"]
        assert _c10d.all_gather_into_tensor.default not in targets
        assert _c10d.all_gather_into_tensor_coalesced.default in targets
        assert _ops.convrot_int8_prepare_input.default in targets
        # Wait count matches coalesced Q+S outputs only (original AG wait was erased).
        assert targets.count(_c10d.wait_tensor.default) == 2


def test_distributed_all_gather_schema_binds_keyword_arguments(fake_triton_device: None) -> None:
    """All-gather compiler rewrites bind aten/c10d arguments by schema, not position."""
    with FakeTensorMode():
        ag_graph = torch.fx.Graph()
        x = ag_graph.placeholder("x")
        x.meta["val"] = torch.empty((2, 64, 128), device=DEVICE, dtype=torch.bfloat16)

        ag = ag_graph.call_function(
            _c10d.all_gather_into_tensor.default,
            args=(x,),
            kwargs={"group_size": 2, "group_name": "0"},
        )
        ag_val = torch.empty((4, 64, 128), device=DEVICE, dtype=torch.bfloat16)
        ag.meta["val"] = ag_val
        wait_ag = ag_graph.call_function(_c10d.wait_tensor.default, kwargs={"tensor": ag})
        wait_ag.meta["val"] = ag_val
        split_ag = ag_graph.call_function(
            _aten.split.Tensor, args=(wait_ag,), kwargs={"split_size": 2, "dim": 0}
        )
        chunks_ag = tuple(
            torch.empty((2, 64, 128), device=DEVICE, dtype=torch.bfloat16) for _ in range(2)
        )
        split_ag.meta["val"] = chunks_ag
        g0 = ag_graph.call_function(operator.getitem, args=(split_ag, 0))
        g1 = ag_graph.call_function(operator.getitem, args=(split_ag, 1))
        g0.meta["val"], g1.meta["val"] = chunks_ag
        cat_ag = ag_graph.call_function(_aten.cat.default, kwargs={"tensors": [g0, g1], "dim": 1})
        cat_ag.meta["val"] = torch.empty((2, 128, 128), device=DEVICE, dtype=torch.bfloat16)
        prep = ag_graph.call_function(
            _ops.convrot_int8_prepare_input.default,
            args=(cat_ag, 64, None),
        )
        q_full = torch.empty((2, 128, 128), device=DEVICE, dtype=torch.int8)
        s_full = torch.empty((2, 128), device=DEVICE, dtype=torch.float32)
        prep.meta["val"] = (q_full, s_full)
        q_item = ag_graph.call_function(operator.getitem, args=(prep, 0))
        s_item = ag_graph.call_function(operator.getitem, args=(prep, 1))
        q_item.meta["val"], s_item.meta["val"] = q_full, s_full
        ag_graph.output((q_item, s_item))

        run_post_grad_pass(ag_graph, linear=True)
        ag_graph.lint()
        ag_targets = [n.target for n in ag_graph.nodes if n.op == "call_function"]
        assert _c10d.all_gather_into_tensor.default not in ag_targets
        assert _c10d.all_gather_into_tensor_coalesced.default in ag_targets
        assert ag_targets.count(_c10d.wait_tensor.default) == 2


def test_distributed_reduce_scatter_schema_binds_keyword_arguments(
    fake_triton_device: None,
) -> None:
    """Reduce-scatter compiler rewrites bind aten/c10d arguments by schema, not position."""
    with FakeTensorMode():
        rs_graph = torch.fx.Graph()
        names = (
            "iq",
            "isc",
            "qw",
            "qs",
            "cos",
            "sin",
            "k0",
            "k1",
            "k2",
            "v0",
            "v1",
            "v2",
            "v3",
            "ow",
            "os",
        )
        p = {name: rs_graph.placeholder(name) for name in names}
        attn_out = rs_graph.call_function(
            _ops.convrot_int8_piper_projected_query_attention_output.default,
            args=(
                p["iq"],
                p["isc"],
                p["qw"],
                p["qs"],
                None,
                p["cos"],
                p["sin"],
                1e-5,
                0.088,
                None,
                p["k0"],
                p["k1"],
                p["k2"],
                p["v0"],
                p["v1"],
                p["v2"],
                p["v3"],
                256,
                False,
                torch.bfloat16,
                p["ow"],
                p["os"],
                None,
                64,
                None,
            ),
            kwargs={"head_dim": 64},
        )
        attn_out.meta["val"] = torch.empty((2, 256, 128), device=DEVICE, dtype=torch.bfloat16)
        split_rs = rs_graph.call_function(
            _aten.split.Tensor, args=(attn_out,), kwargs={"split_size": 128, "dim": 1}
        )
        chunks_rs = tuple(
            torch.empty((2, 128, 128), device=DEVICE, dtype=torch.bfloat16) for _ in range(2)
        )
        split_rs.meta["val"] = chunks_rs
        r0 = rs_graph.call_function(operator.getitem, args=(split_rs, 0))
        r1 = rs_graph.call_function(operator.getitem, args=(split_rs, 1))
        r0.meta["val"], r1.meta["val"] = chunks_rs
        cat_rs = rs_graph.call_function(_aten.cat.default, kwargs={"tensors": [r0, r1], "dim": 0})
        cat_rs.meta["val"] = torch.empty((4, 128, 128), device=DEVICE, dtype=torch.bfloat16)
        rs = rs_graph.call_function(
            _c10d.reduce_scatter_tensor.default,
            args=(cat_rs,),
            kwargs={"reduce_op": "sum", "group_size": 2, "group_name": "0"},
        )
        rs_val = torch.empty((2, 128, 128), device=DEVICE, dtype=torch.bfloat16)
        rs.meta["val"] = rs_val
        wait_rs = rs_graph.call_function(_c10d.wait_tensor.default, kwargs={"tensor": rs})
        wait_rs.meta["val"] = rs_val
        rs_graph.output(wait_rs)

        run_post_grad_pass(rs_graph, attention_output=True)
        rs_graph.lint()
        rs_targets = [n.target for n in rs_graph.nodes if n.op == "call_function"]
        assert _c10d.reduce_scatter_tensor.default not in rs_targets
        assert any(
            n.target is _ops.convrot_int8_piper_projected_query_attention_output.default
            and n.kwargs.get("comm_group_size") == 2
            and n.kwargs.get("comm_group_name") == "0"
            for n in rs_graph.nodes
        )
        assert not any(
            n.target is AUTO_FUNCTIONALIZED and n.args and n.args[0] is DENSE_RESIDUAL_ADD
            for n in rs_graph.nodes
        )


def test_fold_quantized_all_gather_fx_noop_and_shared(fake_triton_device: None) -> None:
    with FakeTensorMode():
        # 1-GPU graph with no collectives short-circuits cleanly.
        g_noop = torch.fx.Graph()
        x = g_noop.placeholder("x")
        x.meta["val"] = torch.empty((1, 64, 128), device=DEVICE, dtype=torch.bfloat16)
        g_noop.output(x)
        run_post_grad_pass(g_noop, linear=True)
        assert not has_c10d_collectives(g_noop)
        assert [n.target for n in g_noop.nodes if n.op == "call_function"] == []

        # Shared gathered BF16 consumer prevents rewrite.
        g_shared = torch.fx.Graph()
        x_local = g_shared.placeholder("x_local")
        x_local.meta["val"] = torch.empty((1, 64, 128), device=DEVICE, dtype=torch.bfloat16)
        ag_out, _ = add_sequence_all_gather(
            g_shared, x_local, batch=1, local_seq=64, full_seq_arg=128, hidden=128
        )
        prep = g_shared.call_function(
            _ops.convrot_int8_prepare_input.default, args=(ag_out, 64, None)
        )
        prep.meta["val"] = (
            torch.empty((1, 128, 128), device=DEVICE, dtype=torch.int8),
            torch.empty((1, 128), device=DEVICE, dtype=torch.float32),
        )
        q_item = g_shared.call_function(operator.getitem, args=(prep, 0))
        extra = g_shared.call_function(_aten.neg.default, args=(ag_out,))
        g_shared.output((q_item, extra))
        run_post_grad_pass(g_shared, linear=True)
        assert has_c10d_collectives(g_shared)
        assert _c10d.all_gather_into_tensor.default in [
            n.target for n in g_shared.nodes if n.op == "call_function"
        ]


def test_fold_quantized_all_gather_sym_size_users(fake_triton_device: None) -> None:
    def _build_graph(*, bad_dim: bool) -> torch.fx.Graph:
        graph = torch.fx.Graph()
        x_local = graph.placeholder("x_local")
        x_local.meta["val"] = torch.empty((2, 64, 128), device=DEVICE, dtype=torch.bfloat16)
        ag_out, _ = add_sequence_all_gather(
            graph, x_local, batch=2, local_seq=64, full_seq_arg=128, hidden=128
        )
        neg_seq = graph.call_function(_aten.sym_size.int, args=(ag_out, -2))
        neg_seq.meta["val"] = 128
        neg_batch = graph.call_function(_aten.sym_size.int, args=(ag_out, -3))
        neg_batch.meta["val"] = 2
        neg_hidden = graph.call_function(_aten.sym_size.int, args=(ag_out, -1))
        neg_hidden.meta["val"] = 128
        extras: list[torch.fx.Node] = [neg_seq, neg_batch, neg_hidden]
        if bad_dim:
            invalid_dim = graph.call_function(_aten.sym_size.int, args=(ag_out, 3))
            extras.append(invalid_dim)
        prep = graph.call_function(_ops.convrot_int8_prepare_input.default, args=(ag_out, 64, None))
        q_val = torch.empty((2, 128, 128), device=DEVICE, dtype=torch.int8)
        s_val = torch.empty((2, 128), device=DEVICE, dtype=torch.float32)
        prep.meta["val"] = (q_val, s_val)
        q_item = graph.call_function(operator.getitem, args=(prep, 0))
        q_item.meta["val"] = q_val
        s_item = graph.call_function(operator.getitem, args=(prep, 1))
        s_item.meta["val"] = s_val
        graph.output((*extras, q_item, s_item))
        return graph

    with FakeTensorMode():
        valid_graph = _build_graph(bad_dim=False)
        neg_seq, neg_batch, neg_hidden = [
            n
            for n in valid_graph.nodes
            if n.op == "call_function"
            and n.target is _aten.sym_size.int
            and n.args[1] in (-2, -3, -1)
        ]
        run_post_grad_pass(valid_graph, linear=True)
        valid_graph.lint()

        valid_targets = [n.target for n in valid_graph.nodes if n.op == "call_function"]
        assert _c10d.all_gather_into_tensor.default not in valid_targets
        assert _c10d.all_gather_into_tensor_coalesced.default in valid_targets
        out_seq, out_batch, out_hidden, full_qdata, _full_scale = valid_graph.output_node().args[0]
        assert out_seq is neg_seq
        assert neg_seq.args == (full_qdata, -2)
        assert out_batch is neg_batch
        assert neg_batch.args == (full_qdata, -3)
        assert out_hidden is neg_hidden
        assert neg_hidden.args == (full_qdata, -1)
        assert neg_seq.meta["val"] == 128

        bad_graph = _build_graph(bad_dim=True)
        run_post_grad_pass(bad_graph, linear=True)
        assert has_c10d_collectives(bad_graph)
        bad_targets = [n.target for n in bad_graph.nodes if n.op == "call_function"]
        assert _c10d.all_gather_into_tensor.default in bad_targets
        assert _c10d.all_gather_into_tensor_coalesced.default not in bad_targets
