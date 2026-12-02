"""Tests for distributed TP+SP dense attention FX folding, validation, and 2-GPU helpers."""

from __future__ import annotations

import operator
from typing import Any

import pytest
import torch
import torch.distributed as dist
from _compile_capture import FunctionalTargetCapturePass
from torch import nn
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.distributed.device_mesh import DeviceMesh

from piper_kernels import compile_options
from piper_kernels.attention.kernels.qk_quantization.int8.sage.reference import (
    count_key_scales,
)
from piper_kernels.weights.convrot.int8 import ConvRotInt8Tensor
from piper_kernels.weights.sharding import shard_quantized_weight

from ._distributed_helpers import (
    ATTN_COLWISE,
    ATTN_ROWWISE,
    AUTO_FUNCTIONALIZED,
    DENSE_RESIDUAL_ADD,
    DEVICE,
    LIVE_HEAD_DIM,
    LIVE_HEADS,
    LIVE_HIDDEN,
    LiveBlock,
    RotaryAttn,
    SwiGLUFFN,
    add_sequence_reduce_scatter,
    count_distributed_paths,
    fake_distributed_group,
    fake_triton_device,
    gather_seq,
    has_c10d_collectives,
    parallelize_attention_module,
    prepare_sharded_attn_weights,
    qk_quantization,
    quantize_module_linears,
    rel_l2,
    residual_add_op,
    run_post_grad_pass,
)

_ = fake_triton_device
_ops = torch.ops.piper_kernels
_c10d = torch.ops._c10d_functional
_aten = torch.ops.aten

_DENSE_KEY_OP = "piper_kernels.convrot_int8_piper_project_key.default"
_DENSE_VALUE_OP = "piper_kernels.convrot_int8_piper_project_value.default"
_DENSE_ATTN_RS_OP = "piper_kernels.convrot_int8_piper_projected_query_attention_output.default"
_DENSE_ATTN_RS_RESIDUAL_OP = (
    "piper_kernels.convrot_int8_piper_projected_query_attention_residual_add_.default"
)


def _make_dense_distributed_output_meta_args(  # noqa: PLR0913
    *,
    key_device: str | torch.device = "meta",
    base_device: str | torch.device = "meta",
    batch: int = 1,
    seq: int = 256,
    local_seq: int = 128,
    softmax_scale: float = 0.125,
    query_chunk_rows: int = 128,
    output_dtype: torch.dtype = torch.bfloat16,
    fill_tensors: bool = False,
    comm_group_size: int = 2,
    comm_group_name: str = "tp_0",
) -> tuple[tuple[Any, ...], dict[str, Any], torch.Tensor]:
    make = torch.zeros if fill_tensors else torch.empty
    heads, head_dim, hidden = 2, 64, 128
    storage = (seq + 63) // 64 * 64
    chunks = (seq + 1023) // 1024
    num_key_scales = count_key_scales(storage, "per_warp")
    base = make((batch, local_seq, hidden), device=base_device, dtype=output_dtype)
    gate = make((4, hidden), device=base_device, dtype=output_dtype)
    gate_indices = torch.zeros(batch * local_seq, device=base_device, dtype=torch.int64)
    input_qdata = make((batch, seq, hidden), device=key_device, dtype=torch.int8)
    input_scale = (
        torch.ones((batch, seq), device=key_device, dtype=torch.float32)
        if fill_tensors
        else torch.empty((batch, seq), device=key_device, dtype=torch.float32)
    )
    key = make((batch, heads, storage, head_dim), device=key_device, dtype=torch.int8)
    args = (
        base,
        gate,
        gate_indices,
        False,
        input_qdata,
        input_scale,
        make((hidden, hidden), device=key_device, dtype=torch.int8),
        make((hidden, 1), device=key_device, dtype=torch.float32),
        make((head_dim,), device=key_device, dtype=output_dtype),
        make((seq, 32), device=key_device, dtype=torch.float32),
        make((seq, 32), device=key_device, dtype=torch.float32),
        1e-5,
        softmax_scale,
        None,
        key,
        make((batch, heads, num_key_scales), device=key_device, dtype=torch.float32),
        make((batch, heads, chunks, head_dim), device=key_device, dtype=torch.float32),
        make((batch, heads, head_dim, storage), device=key_device, dtype=torch.int8),
        make((batch, heads, storage), device=key_device, dtype=torch.float32),
        make((batch, heads, storage), device=key_device, dtype=torch.float32),
        make((batch, heads, chunks, head_dim), device=key_device, dtype=torch.float32),
        seq,
        False,
        make((hidden, heads * head_dim), device=key_device, dtype=torch.int8),
        make((hidden, 1), device=key_device, dtype=torch.float32),
        None,
        64,
        None,
    )
    kwargs = {
        "head_dim": head_dim,
        "query_chunk_rows": query_chunk_rows,
        "comm_group_size": comm_group_size,
        "comm_group_name": comm_group_name,
    }
    return args, kwargs, base


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("residual", [True, False])
def test_fold_dense_distributed_attention_output_fx(
    fake_triton_device: None,
    batch: int,
    residual: bool,
) -> None:
    with FakeTensorMode():
        graph = torch.fx.Graph()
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
        p = {name: graph.placeholder(name) for name in names}
        full_val = torch.empty((batch, 256, 128), device=DEVICE, dtype=torch.bfloat16)
        attn_out = graph.call_function(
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
        attn_out.meta["val"] = full_val
        wait_node = add_sequence_reduce_scatter(
            graph, attn_out, batch=batch, local_seq=128, hidden=128
        )
        if residual:
            base = graph.placeholder("base")
            gate = graph.placeholder("gate")
            idx = graph.placeholder("idx")
            base_val = torch.empty((batch, 128, 128), device=DEVICE, dtype=torch.bfloat16)
            base.meta["val"] = base_val
            call = graph.call_function(
                AUTO_FUNCTIONALIZED,
                args=(residual_add_op(),),
                kwargs={
                    "base": base,
                    "update": wait_node,
                    "gate": gate,
                    "gate_indices": idx,
                    "python_indexing": False,
                },
            )
            call.meta["val"] = (None, base_val)
            out_node = graph.call_function(operator.getitem, args=(call, 1))
            out_node.meta["val"] = base_val
        else:
            out_node = wait_node
        graph.output(out_node)

        run_post_grad_pass(graph, attention_output=True)
        graph.lint()
        assert not has_c10d_collectives(graph)
        targets = [n.target for n in graph.nodes if n.op == "call_function"]
        if residual:
            assert _ops.convrot_int8_piper_projected_query_attention_output.default not in targets
            assert any(
                n.target is AUTO_FUNCTIONALIZED
                and n.args
                and n.args[0] is DENSE_RESIDUAL_ADD
                and n.kwargs.get("comm_group_size") == 2
                and n.kwargs.get("comm_group_name") == "tp_0"
                for n in graph.nodes
            )
        else:
            assert any(
                n.target is _ops.convrot_int8_piper_projected_query_attention_output.default
                and n.kwargs.get("comm_group_size") == 2
                and n.kwargs.get("comm_group_name") == "tp_0"
                for n in graph.nodes
            )


def test_fold_dense_distributed_attention_output_fx_negative(fake_triton_device: None) -> None:
    with FakeTensorMode():
        # Non-exclusive producer rejects folding.
        g_shared = torch.fx.Graph()
        p = g_shared.placeholder("p")
        attn_out = g_shared.call_function(
            _ops.convrot_int8_piper_projected_query_attention_output.default,
            args=tuple([p] * 25),
            kwargs={"head_dim": 64},
        )
        attn_out.meta["val"] = torch.empty((1, 256, 128), device=DEVICE, dtype=torch.bfloat16)
        wait_node = add_sequence_reduce_scatter(
            g_shared, attn_out, batch=1, local_seq=128, hidden=128
        )
        extra = g_shared.call_function(_aten.neg.default, args=(attn_out,))
        g_shared.output((wait_node, extra))
        run_post_grad_pass(g_shared, attention_output=True)
        assert has_c10d_collectives(g_shared)
        assert not any(
            n.target is _ops.convrot_int8_piper_projected_query_attention_output.default
            and n.kwargs.get("comm_group_size") is not None
            for n in g_shared.nodes
        )

        # Residual dtype mismatch rejects folding into residual_add_.
        g_dtype = torch.fx.Graph()
        arg_nodes = [g_dtype.placeholder(f"p{idx}") for idx in range(25)]
        arg_nodes[19] = torch.bfloat16  # type: ignore[assignment]
        mismatch_out = g_dtype.call_function(
            _ops.convrot_int8_piper_projected_query_attention_output.default,
            args=tuple(arg_nodes),
            kwargs={"head_dim": 64},
        )
        mismatch_out.meta["val"] = torch.empty((1, 256, 128), device=DEVICE, dtype=torch.bfloat16)
        wait_mismatch = add_sequence_reduce_scatter(
            g_dtype, mismatch_out, batch=1, local_seq=128, hidden=128
        )
        base = g_dtype.placeholder("base")
        base.meta["val"] = torch.empty((1, 128, 128), device=DEVICE, dtype=torch.float16)
        call = g_dtype.call_function(
            AUTO_FUNCTIONALIZED,
            args=(residual_add_op(),),
            kwargs={
                "base": base,
                "update": wait_mismatch,
                "gate": arg_nodes[0],
                "gate_indices": arg_nodes[1],
                "python_indexing": False,
            },
        )
        out = g_dtype.call_function(operator.getitem, args=(call, 1))
        g_dtype.output(out)
        # Residual fold skips on dtype mismatch, then standalone fold rewrites the reduce-scatter.
        run_post_grad_pass(g_dtype, attention_output=True)
        assert not has_c10d_collectives(g_dtype)
        assert any(
            n.target is _ops.convrot_int8_piper_projected_query_attention_output.default
            and n.kwargs.get("comm_group_size") == 2
            and n.kwargs.get("comm_group_name") == "tp_0"
            for n in g_dtype.nodes
        )
        assert not any(
            n.target is AUTO_FUNCTIONALIZED and n.args and n.args[0] is DENSE_RESIDUAL_ADD
            for n in g_dtype.nodes
        )


def test_dense_distributed_output_validation_and_fake() -> None:
    residual_op = _ops.convrot_int8_piper_projected_query_attention_residual_add_.default
    output_op = _ops.convrot_int8_piper_projected_query_attention_output.default
    with FakeTensorMode():
        args, kwargs, valid_base = _make_dense_distributed_output_meta_args()
        assert residual_op(*args, **kwargs) is None
        rs_args = (*args[4:23], torch.bfloat16, *args[23:])
        standalone = output_op(*rs_args, **kwargs)
        assert standalone.shape == (1, 128, 128)
        assert standalone.dtype is torch.bfloat16

        # Batch == 0 validates metadata cleanly.
        empty_args, empty_kw, _ = _make_dense_distributed_output_meta_args(batch=0)
        assert residual_op(*empty_args, **empty_kw) is None
        empty_rs = (*empty_args[4:23], torch.bfloat16, *empty_args[23:])
        assert output_op(*empty_rs, **empty_kw).shape == (0, 128, 128)

        wrong_rows_args, wrong_kw, _ = _make_dense_distributed_output_meta_args(local_seq=256)
        with pytest.raises(ValueError, match="local rank share"):
            residual_op(*wrong_rows_args, **wrong_kw)

        wrong_dev_args, dev_kw, _ = _make_dense_distributed_output_meta_args(
            key_device="meta", base_device="cpu"
        )
        with pytest.raises(ValueError, match="storage device"):
            residual_op(*wrong_dev_args, **dev_kw)

        bad_chunk_args, bad_chunk_kw, _ = _make_dense_distributed_output_meta_args(
            query_chunk_rows=64
        )
        with pytest.raises(ValueError, match="multiples of 128"):
            residual_op(*bad_chunk_args, **bad_chunk_kw)

        with pytest.raises(ValueError, match="comm_group_size >= 2"):
            output_op(*rs_args, **{**kwargs, "comm_group_size": 1})
        with pytest.raises(ValueError, match="both comm_group_size and comm_group_name"):
            output_op(*rs_args, **{**kwargs, "comm_group_name": None})
        odd_args, odd_kw, _ = _make_dense_distributed_output_meta_args(seq=257, local_seq=128)
        with pytest.raises(ValueError, match="divide evenly"):
            residual_op(*odd_args, **odd_kw)
        assert valid_base.shape == (1, 128, 128)


def test_dense_distributed_output_pre_mutation_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    residual_op = _ops.convrot_int8_piper_projected_query_attention_residual_add_.default
    output_op = _ops.convrot_int8_piper_projected_query_attention_output.default
    comm_calls = 0

    def fail_comm(*_args: Any, **_kwargs: Any) -> Any:
        nonlocal comm_calls
        comm_calls += 1
        raise AssertionError("collective launched despite invalid metadata or empty batch")

    monkeypatch.setattr(dist, "all_gather", fail_comm)
    monkeypatch.setattr(dist, "reduce_scatter", fail_comm)
    monkeypatch.setattr(dist, "reduce_scatter_tensor", fail_comm)

    with fake_distributed_group(rank=0, world_size=2) as pg:
        cases = [
            ("softmax scale", {"softmax_scale": 0.0}),
            ("multiples of 128", {"query_chunk_rows": 64}),
            ("storage device", {"key_device": "meta", "base_device": "cpu"}),
            ("local rank share", {"local_seq": 64}),
            (
                "must match resolved group",
                {"seq": 256, "local_seq": 64, "comm_group_size": 4},
            ),
        ]
        for pattern, overrides in cases:
            make_kwargs: dict[str, Any] = {
                "key_device": "cpu",
                "base_device": "cpu",
                "fill_tensors": overrides.get("key_device") != "meta",
                "comm_group_name": pg.group_name,
                **overrides,
            }
            args, kwargs, base = _make_dense_distributed_output_meta_args(**make_kwargs)
            if base.device.type == "cpu":
                torch.manual_seed(17)
                base.copy_(torch.randn_like(base))
            before = base.clone()
            with pytest.raises(ValueError, match=pattern):
                residual_op(*args, **kwargs)
            assert comm_calls == 0
            assert torch.equal(base, before)

        # Batch == 0 returns cleanly without launching collectives.
        empty_args, empty_kw, empty_base = _make_dense_distributed_output_meta_args(
            key_device="cpu",
            base_device="cpu",
            batch=0,
            fill_tensors=True,
            comm_group_name=pg.group_name,
        )
        assert residual_op(*empty_args, **empty_kw) is None
        empty_rs_args = (*empty_args[4:23], torch.bfloat16, *empty_args[23:])
        empty_out = output_op(*empty_rs_args, **empty_kw)
        assert empty_out.shape == (0, 128, 128)
        assert empty_base.shape == (0, 128, 128)
        assert comm_calls == 0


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


def _build_dense_compile_options(capture: FunctionalTargetCapturePass | None) -> dict[str, Any]:
    opts = compile_options(attention_output=True, residual_updates=True)
    return opts if capture is None else capture.wrap_options(opts)


def _compile_dense_block(
    mesh: DeviceMesh,
    rank: int,
    world: int,
    device: torch.device,
    weights: dict[str, torch.Tensor],
    norms: dict[str, torch.Tensor],
    *,
    is_causal: bool = False,
    dynamic: bool = False,
) -> tuple[Any, FunctionalTargetCapturePass]:
    block = LiveBlock(LIVE_HEADS // world, sparse=False, is_causal=is_causal).to(device).eval()
    quantize_module_linears(
        block,
        weights,
        norms,
        mesh=mesh,
        rank=rank,
        world=world,
        device=device,
        colwise_names=ATTN_COLWISE,
        rowwise_names=ATTN_ROWWISE,
    )
    parallelize_attention_module(block, mesh, sparse=False)
    capture = FunctionalTargetCapturePass()
    compiled = torch.compile(
        block,
        dynamic=dynamic,
        options=_build_dense_compile_options(capture),
    )
    return compiled, capture


def check_dense_dynamic_tpsp_blocks(
    mesh: DeviceMesh,
    pg: dist.ProcessGroup,
    rank: int,
    world: int,
    device: torch.device,
    weights: dict[str, torch.Tensor],
    norms: dict[str, torch.Tensor],
    cos_all: torch.Tensor,
    sin_all: torch.Tensor,
) -> None:
    """Verify dynamic TP+SP execution across shapes for dense Piper attention blocks."""
    compiled_dist, capture = _compile_dense_block(
        mesh, rank, world, device, weights, norms, is_causal=False, dynamic=True
    )
    ref_fn = None
    if rank == 0:
        ref_block = LiveBlock(LIVE_HEADS, sparse=False, is_causal=False).to(device).eval()
        quantize_module_linears(ref_block, weights, norms, device=device)
        ref_fn = torch.compile(
            ref_block,
            dynamic=True,
            options=_build_dense_compile_options(None),
        )

    for seq in (256, 512):
        local_seq = seq // world
        mine = slice(rank * local_seq, (rank + 1) * local_seq)
        torch.manual_seed(1100 + seq)
        full_h = torch.randn(1, seq, LIVE_HIDDEN, dtype=torch.bfloat16)
        full_gi = torch.arange(seq, dtype=torch.int64) % 4
        local_h = full_h[:, mine].clone(memory_format=torch.contiguous_format).to(device)
        local_gi = full_gi[mine].contiguous().to(device)
        with count_distributed_paths() as path_counts:
            compiled_dist(local_h, cos_all, sin_all, local_gi)
        gathered = gather_seq(local_h, world, pg)
        if rank == 0:
            assert ref_fn is not None
            ref_h = full_h.clone().to(device)
            ref_fn(ref_h, cos_all, sin_all, full_gi.clone().to(device))
            assert rel_l2(gathered, ref_h) < 0.005
        assert path_counts == {"peer_exchanges": 1, "fallback": 0}

    assert capture.calls == 1
    assert "_c10d_functional.reduce_scatter_tensor.default" not in capture.target_names
    assert _DENSE_KEY_OP in capture.target_names
    assert _DENSE_VALUE_OP in capture.target_names
    assert _DENSE_ATTN_RS_RESIDUAL_OP in capture.target_names
    assert "piper_kernels.convrot_int8_ffn_update_.default" in capture.target_names


def check_dense_causal_and_unaligned(
    mesh: DeviceMesh,
    pg: dist.ProcessGroup,
    rank: int,
    world: int,
    device: torch.device,
    weights: dict[str, torch.Tensor],
    norms: dict[str, torch.Tensor],
    cos_all: torch.Tensor,
    sin_all: torch.Tensor,
) -> None:
    """Verify causal peer-exchange and unaligned local-sequence reduce-scatter fallback."""
    compiled_causal, cap_causal = _compile_dense_block(
        mesh, rank, world, device, weights, norms, is_causal=True
    )
    compiled_unaligned, cap_unaligned = _compile_dense_block(
        mesh, rank, world, device, weights, norms, is_causal=False
    )
    ref_causal = None
    ref_noncausal = None
    if rank == 0:
        rc_block = LiveBlock(LIVE_HEADS, sparse=False, is_causal=True).to(device).eval()
        quantize_module_linears(rc_block, weights, norms, device=device)
        ref_causal = torch.compile(
            rc_block,
            options=_build_dense_compile_options(None),
        )
        rn_block = LiveBlock(LIVE_HEADS, sparse=False, is_causal=False).to(device).eval()
        quantize_module_linears(rn_block, weights, norms, device=device)
        ref_noncausal = torch.compile(
            rn_block,
            options=_build_dense_compile_options(None),
        )

    for seq, expected_paths, is_causal, fn, cap, ref_fn in (
        (
            512,
            {"peer_exchanges": 1, "fallback": 0},
            True,
            compiled_causal,
            cap_causal,
            ref_causal,
        ),
        (
            192,
            {"peer_exchanges": 0, "fallback": 1},
            False,
            compiled_unaligned,
            cap_unaligned,
            ref_noncausal,
        ),
    ):
        local_seq = seq // world
        mine = slice(rank * local_seq, (rank + 1) * local_seq)
        torch.manual_seed(1200 + seq + int(is_causal))
        full_h = torch.randn(1, seq, LIVE_HIDDEN, dtype=torch.bfloat16)
        full_gi = torch.arange(seq, dtype=torch.int64) % 4
        local_h = full_h[:, mine].clone(memory_format=torch.contiguous_format).to(device)
        local_gi = full_gi[mine].contiguous().to(device)
        with count_distributed_paths() as path_counts:
            fn(local_h, cos_all, sin_all, local_gi)
        gathered = gather_seq(local_h, world, pg)
        if rank == 0:
            assert ref_fn is not None
            ref_h = full_h.clone().to(device)
            ref_fn(ref_h, cos_all, sin_all, full_gi.clone().to(device))
            assert rel_l2(gathered, ref_h) < 0.005
        assert path_counts == expected_paths
        assert cap.calls == 1
        assert _DENSE_ATTN_RS_RESIDUAL_OP in cap.target_names
        assert "_c10d_functional.reduce_scatter_tensor.default" not in cap.target_names


def check_dense_batched_and_standalone(
    mesh: DeviceMesh,
    pg: dist.ProcessGroup,
    rank: int,
    world: int,
    device: torch.device,
    weights: dict[str, torch.Tensor],
    norms: dict[str, torch.Tensor],
    cos_all: torch.Tensor,
    sin_all: torch.Tensor,
) -> None:
    """Verify batch=2 standalone reduce-scatter and standalone attention output lowering."""
    compiled_b2, cap_b2 = _compile_dense_block(mesh, rank, world, device, weights, norms)
    seq = 512
    local_seq = seq // world
    mine = slice(rank * local_seq, (rank + 1) * local_seq)
    torch.manual_seed(1303)
    full_h_b2 = torch.randn(2, seq, LIVE_HIDDEN, dtype=torch.bfloat16)
    full_gi_b2 = torch.arange(seq, dtype=torch.int64) % 4
    lh_b2 = full_h_b2[:, mine].clone(memory_format=torch.contiguous_format).to(device)
    lgi_b2 = full_gi_b2[mine].contiguous().to(device)
    with count_distributed_paths() as b2_counts:
        compiled_b2(lh_b2, cos_all, sin_all, lgi_b2)
    gathered_b2 = gather_seq(lh_b2, world, pg)
    if rank == 0:
        ref_b2 = LiveBlock(LIVE_HEADS, sparse=False).to(device).eval()
        quantize_module_linears(ref_b2, weights, norms, device=device)
        ref_b2_fn = torch.compile(
            ref_b2,
            options=_build_dense_compile_options(None),
        )
        rh_b2 = full_h_b2.clone().to(device)
        ref_b2_fn(rh_b2, cos_all, sin_all, full_gi_b2.clone().to(device))
        assert rel_l2(gathered_b2, rh_b2) < 0.005
    assert b2_counts == {"peer_exchanges": 1, "fallback": 0}
    assert cap_b2.calls == 1
    assert _DENSE_ATTN_RS_OP in cap_b2.target_names

    class _WrapDenseStandalone(nn.Module):
        def __init__(self, heads: int) -> None:
            super().__init__()
            self.attn = RotaryAttn(heads, sparse=False)
            self.ff = SwiGLUFFN()

        def forward(self, h: torch.Tensor, c: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
            a = self.attn(h, c, s)
            return a + self.ff(a)

    sa_mod = _WrapDenseStandalone(LIVE_HEADS // world).to(device).eval()
    quantize_module_linears(
        sa_mod,
        weights,
        norms,
        mesh=mesh,
        rank=rank,
        world=world,
        device=device,
        colwise_names=ATTN_COLWISE,
        rowwise_names=ATTN_ROWWISE,
    )
    parallelize_attention_module(sa_mod, mesh, sparse=False)
    cap_sa = FunctionalTargetCapturePass()
    sa_opts = compile_options(attention_output=True)
    compiled_sa = torch.compile(sa_mod, options=cap_sa.wrap_options(sa_opts))
    torch.manual_seed(1404)
    sa_h = torch.randn(1, seq, LIVE_HIDDEN, dtype=torch.bfloat16)
    with count_distributed_paths() as sa_counts:
        sa_out = compiled_sa(
            sa_h[:, mine].clone(memory_format=torch.contiguous_format).to(device), cos_all, sin_all
        )
    gathered_sa = gather_seq(sa_out, world, pg)
    if rank == 0:
        sa_ref = _WrapDenseStandalone(LIVE_HEADS).to(device).eval()
        quantize_module_linears(sa_ref, weights, norms, device=device)
        ref_sa_out = torch.compile(sa_ref, options=sa_opts)(sa_h.to(device), cos_all, sin_all)
        assert rel_l2(gathered_sa, ref_sa_out) < 0.02
    assert sa_counts == {"peer_exchanges": 1, "fallback": 0}
    assert cap_sa.calls == 1
    assert _DENSE_ATTN_RS_OP in cap_sa.target_names
    assert "_c10d_functional.reduce_scatter_tensor.default" not in cap_sa.target_names


def check_dense_direct_multichunk_and_ownership(
    pg: dist.ProcessGroup,
    rank: int,
    world: int,
    device: torch.device,
    weights: dict[str, torch.Tensor],
    norms: dict[str, torch.Tensor],
    cos_all: torch.Tensor,
    sin_all: torch.Tensor,
) -> None:
    """Verify multi-chunk dense peer exchange, in-place mutation, and error rollback."""
    batch, seq = 2, 512
    local_seq = seq // world
    mine = slice(rank * local_seq, (rank + 1) * local_seq)
    (q_full, k_full, v_full, o_full), (q_local, k_local, v_local, o_local) = (
        prepare_sharded_attn_weights(rank, world, device, weights)
    )
    q_norm, k_norm = norms["attn.norm_q"].to(device), norms["attn.norm_k"].to(device)
    cos_seq, sin_seq = cos_all[:seq].contiguous(), sin_all[:seq].contiguous()
    scale = LIVE_HEAD_DIM**-0.5

    torch.manual_seed(1505)
    full_h = torch.randn(batch, seq, LIVE_HIDDEN, dtype=torch.bfloat16, device=device)
    full_base = torch.randn(batch, seq, LIVE_HIDDEN, dtype=torch.bfloat16, device=device)
    gate = torch.randn(4, LIVE_HIDDEN, dtype=torch.bfloat16, device=device)
    full_gi_2d = (torch.arange(batch * seq, device=device, dtype=torch.int64) % 4).view(batch, seq)

    qdata_2d, scale_1d = _ops.convrot_int8_prepare_input.default(
        full_h.view(batch * seq, LIVE_HIDDEN), 64, None
    )
    full_qdata, full_scale = qdata_2d.view(batch, seq, LIVE_HIDDEN), scale_1d.view(batch, seq)
    qk_granularity = qk_quantization(device)
    k_out = _ops.convrot_int8_piper_project_key.default(
        full_qdata,
        full_scale,
        k_local.qdata,
        k_local.scale,
        k_norm,
        cos_seq,
        sin_seq,
        1e-5,
        qk_quantization=qk_granularity,
    )
    v_out = _ops.convrot_int8_piper_project_value.default(
        full_qdata,
        full_scale,
        v_local.qdata,
        v_local.scale,
        head_dim=LIVE_HEAD_DIM,
        is_causal=False,
    )

    local_base = full_base[:, mine].clone(memory_format=torch.contiguous_format)
    local_gi = full_gi_2d[:, mine].reshape(-1).contiguous()
    base_ptr = local_base.data_ptr()
    common_args = (
        full_qdata,
        full_scale,
        q_local.qdata,
        q_local.scale,
        q_norm,
        cos_seq,
        sin_seq,
        1e-5,
        scale,
        None,
        *k_out,
        *v_out,
        seq,
        False,
        o_local.qdata,
        o_local.scale,
        None,
        64,
        None,
    )

    with count_distributed_paths() as path_counts:
        _ops.convrot_int8_piper_projected_query_attention_residual_add_.default(
            local_base,
            gate,
            local_gi,
            False,
            *common_args,
            head_dim=LIVE_HEAD_DIM,
            query_chunk_rows=128,
            comm_group_size=world,
            comm_group_name=pg.group_name,
        )

    assert local_base.data_ptr() == base_ptr
    assert path_counts == {"peer_exchanges": 2, "fallback": 0}
    gathered_base = gather_seq(local_base, world, pg)
    if rank == 0:
        ref_k = _ops.convrot_int8_piper_project_key.default(
            full_qdata,
            full_scale,
            k_full.qdata,
            k_full.scale,
            k_norm,
            cos_seq,
            sin_seq,
            1e-5,
            qk_quantization=qk_granularity,
        )
        ref_v = _ops.convrot_int8_piper_project_value.default(
            full_qdata,
            full_scale,
            v_full.qdata,
            v_full.scale,
            head_dim=LIVE_HEAD_DIM,
            is_causal=False,
        )
        ref_base = full_base.clone()
        _ops.convrot_int8_piper_projected_query_attention_residual_add_.default(
            ref_base,
            gate,
            full_gi_2d.reshape(-1).contiguous(),
            False,
            full_qdata,
            full_scale,
            q_full.qdata,
            q_full.scale,
            q_norm,
            cos_seq,
            sin_seq,
            1e-5,
            scale,
            None,
            *ref_k,
            *ref_v,
            seq,
            False,
            o_full.qdata,
            o_full.scale,
            None,
            64,
            None,
            head_dim=LIVE_HEAD_DIM,
            query_chunk_rows=128,
        )
        assert rel_l2(gathered_base, ref_base) < 0.005

    before_fail = local_base.clone()
    with pytest.raises(ValueError, match="softmax scale"):
        _ops.convrot_int8_piper_projected_query_attention_residual_add_.default(
            local_base,
            gate,
            local_gi,
            False,
            *common_args[:8],
            0.0,
            *common_args[9:],
            head_dim=LIVE_HEAD_DIM,
            query_chunk_rows=128,
            comm_group_size=world,
            comm_group_name=pg.group_name,
        )
    assert local_base.data_ptr() == base_ptr
    assert torch.equal(local_base, before_fail)


def _check_dense_fp16_bias(
    mesh: DeviceMesh,
    pg: dist.ProcessGroup,
    rank: int,
    world: int,
    device: torch.device,
    cos_all: torch.Tensor,
    sin_all: torch.Tensor,
) -> None:
    class _WrapDenseAttnBias(nn.Module):
        def __init__(self, heads: int) -> None:
            super().__init__()
            self.attn = RotaryAttn(heads, sparse=False, bias=True, dtype=torch.float16)

        def forward(
            self,
            h: torch.Tensor,
            c: torch.Tensor,
            s: torch.Tensor,
        ) -> torch.Tensor:
            return self.attn(h, c, s)

    torch.manual_seed(1601)
    scale = 0.02
    fp16_weights = {
        "attn.to_q": torch.randn(LIVE_HIDDEN, LIVE_HIDDEN, dtype=torch.float16) * scale,
        "attn.to_k": torch.randn(LIVE_HIDDEN, LIVE_HIDDEN, dtype=torch.float16) * scale,
        "attn.to_v": torch.randn(LIVE_HIDDEN, LIVE_HIDDEN, dtype=torch.float16) * scale,
        "attn.to_out.0": torch.randn(LIVE_HIDDEN, LIVE_HIDDEN, dtype=torch.float16) * scale,
    }
    fp16_biases = {
        name: torch.randn(LIVE_HIDDEN, dtype=torch.float16) * 0.05 for name in fp16_weights
    }
    fp16_norms = {
        "attn.norm_q": torch.rand(LIVE_HEAD_DIM, dtype=torch.float16).add_(0.5),
        "attn.norm_k": torch.rand(LIVE_HEAD_DIM, dtype=torch.float16).add_(0.5),
    }

    dist_mod = _WrapDenseAttnBias(LIVE_HEADS // world).to(device).eval()
    quantize_module_linears(
        dist_mod,
        fp16_weights,
        fp16_norms,
        biases=fp16_biases,
        mesh=mesh,
        rank=rank,
        world=world,
        device=device,
        colwise_names=ATTN_COLWISE,
        rowwise_names=ATTN_ROWWISE,
    )
    parallelize_attention_module(dist_mod, mesh, sparse=False)
    capture = FunctionalTargetCapturePass()
    fp16_opts = compile_options(attention_output=True)
    compiled_dist = torch.compile(dist_mod, options=capture.wrap_options(fp16_opts))

    ref_fn = None
    if rank == 0:
        ref_mod = _WrapDenseAttnBias(LIVE_HEADS).to(device).eval()
        quantize_module_linears(
            ref_mod, fp16_weights, fp16_norms, biases=fp16_biases, device=device
        )
        ref_fn = torch.compile(ref_mod, options=fp16_opts)

    seq = 512
    local_seq = seq // world
    mine = slice(rank * local_seq, (rank + 1) * local_seq)
    torch.manual_seed(1602)
    full_h = torch.randn(1, seq, LIVE_HIDDEN, dtype=torch.float16)
    with count_distributed_paths() as path_counts:
        dist_out = compiled_dist(
            full_h[:, mine].clone(memory_format=torch.contiguous_format).to(device),
            cos_all,
            sin_all,
        )
    gathered = gather_seq(dist_out, world, pg)
    if rank == 0:
        assert ref_fn is not None
        ref_out = ref_fn(full_h.to(device), cos_all, sin_all)
        rel = rel_l2(gathered, ref_out)
        assert rel < 0.02, f"dense fp16+bias rel_l2={rel}"
    assert path_counts == {"peer_exchanges": 1, "fallback": 0}
    assert capture.calls == 1
    assert "_c10d_functional.reduce_scatter_tensor.default" not in capture.target_names
    assert _DENSE_KEY_OP in capture.target_names
    assert _DENSE_VALUE_OP in capture.target_names
    assert _DENSE_ATTN_RS_OP in capture.target_names


def _check_dense_narrow_output(
    pg: dist.ProcessGroup,
    rank: int,
    world: int,
    device: torch.device,
    weights: dict[str, torch.Tensor],
    norms: dict[str, torch.Tensor],
    cos_all: torch.Tensor,
    sin_all: torch.Tensor,
) -> None:
    batch, seq = 2, 512
    local_seq = seq // world
    narrow_features = 128
    torch.manual_seed(1603)
    o_narrow_raw = torch.randn(narrow_features, LIVE_HIDDEN, dtype=torch.bfloat16) * 0.02
    o_narrow_full = ConvRotInt8Tensor.from_hp(o_narrow_raw.to(device), group_size=64)
    head_len = (LIVE_HEADS // world) * LIVE_HEAD_DIM
    o_narrow_local = shard_quantized_weight(
        o_narrow_full, dim=1, start=rank * head_len, length=head_len
    )

    (q_full, k_full, v_full, _o_full), (q_local, k_local, v_local, _o_local) = (
        prepare_sharded_attn_weights(rank, world, device, weights)
    )
    q_norm, k_norm = norms["attn.norm_q"].to(device), norms["attn.norm_k"].to(device)
    cos_seq, sin_seq = cos_all[:seq].contiguous(), sin_all[:seq].contiguous()
    attn_scale = LIVE_HEAD_DIM**-0.5

    torch.manual_seed(1604)
    full_h_narrow = torch.randn(batch, seq, LIVE_HIDDEN, dtype=torch.bfloat16, device=device)
    qdata_2d, scale_1d = _ops.convrot_int8_prepare_input.default(
        full_h_narrow.view(batch * seq, LIVE_HIDDEN), 64, None
    )
    full_qdata, full_scale = qdata_2d.view(batch, seq, LIVE_HIDDEN), scale_1d.view(batch, seq)
    qk_granularity = qk_quantization(device)
    k_out = _ops.convrot_int8_piper_project_key.default(
        full_qdata,
        full_scale,
        k_local.qdata,
        k_local.scale,
        k_norm,
        cos_seq,
        sin_seq,
        1e-5,
        qk_quantization=qk_granularity,
    )
    v_out = _ops.convrot_int8_piper_project_value.default(
        full_qdata,
        full_scale,
        v_local.qdata,
        v_local.scale,
        head_dim=LIVE_HEAD_DIM,
        is_causal=False,
    )

    with count_distributed_paths() as narrow_counts:
        narrow_out = _ops.convrot_int8_piper_projected_query_attention_output.default(
            full_qdata,
            full_scale,
            q_local.qdata,
            q_local.scale,
            q_norm,
            cos_seq,
            sin_seq,
            1e-5,
            attn_scale,
            None,
            *k_out,
            *v_out,
            seq,
            False,
            torch.bfloat16,
            o_narrow_local.qdata,
            o_narrow_local.scale,
            None,
            64,
            None,
            head_dim=LIVE_HEAD_DIM,
            query_chunk_rows=128,
            comm_group_size=world,
            comm_group_name=pg.group_name,
        )

    assert narrow_counts == {"peer_exchanges": 2, "fallback": 0}
    assert narrow_out.shape == (batch, local_seq, narrow_features)
    gathered_narrow = gather_seq(narrow_out, world, pg)
    if rank == 0:
        ref_k = _ops.convrot_int8_piper_project_key.default(
            full_qdata,
            full_scale,
            k_full.qdata,
            k_full.scale,
            k_norm,
            cos_seq,
            sin_seq,
            1e-5,
            qk_quantization=qk_granularity,
        )
        ref_v = _ops.convrot_int8_piper_project_value.default(
            full_qdata,
            full_scale,
            v_full.qdata,
            v_full.scale,
            head_dim=LIVE_HEAD_DIM,
            is_causal=False,
        )
        ref_narrow = _ops.convrot_int8_piper_projected_query_attention_output.default(
            full_qdata,
            full_scale,
            q_full.qdata,
            q_full.scale,
            q_norm,
            cos_seq,
            sin_seq,
            1e-5,
            attn_scale,
            None,
            *ref_k,
            *ref_v,
            seq,
            False,
            torch.bfloat16,
            o_narrow_full.qdata,
            o_narrow_full.scale,
            None,
            64,
            None,
            head_dim=LIVE_HEAD_DIM,
            query_chunk_rows=128,
        )
        assert rel_l2(gathered_narrow, ref_narrow) < 0.02


def check_dense_fp16_bias_and_narrow_output(
    mesh: DeviceMesh,
    pg: dist.ProcessGroup,
    rank: int,
    world: int,
    device: torch.device,
    weights: dict[str, torch.Tensor],
    norms: dict[str, torch.Tensor],
    cos_all: torch.Tensor,
    sin_all: torch.Tensor,
) -> None:
    """Verify FP16 bias and narrow output projection shards across 2 ranks."""
    _check_dense_fp16_bias(mesh, pg, rank, world, device, cos_all, sin_all)
    _check_dense_narrow_output(pg, rank, world, device, weights, norms, cos_all, sin_all)
