"""Tests for distributed TP+SP sparse attention FX folding, validation, and 2-GPU E2E."""

from __future__ import annotations

import operator
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from _compile_capture import FunctionalTargetCapturePass
from torch import nn
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.tensor.parallel import (
    ColwiseParallel,
    PrepareModuleInput,
    parallelize_module,
)
from torch.distributed.tensor.placement_types import Replicate, Shard

from piper_kernels import SparsePiperAttention, compile_options
from piper_kernels.fusions.convrot_int8_sparse_piper import key, kv_gather, value
from piper_kernels.fusions.convrot_int8_sparse_piper import output as sparse_output

from ._distributed_helpers import (
    ATTN_COLWISE,
    ATTN_ROWWISE,
    AUTO_FUNCTIONALIZED,
    DEVICE,
    LIVE_HEAD_DIM,
    LIVE_HEADS,
    LIVE_HIDDEN,
    LIVE_INTERMEDIATE,
    LIVE_MAX_SEQ,
    LIVE_ROTARY_DIM,
    SPARSE_RESIDUAL_ADD,
    LiveBlock,
    RotaryAttn,
    SwiGLUFFN,
    add_sequence_all_gather,
    add_sequence_reduce_scatter,
    count_distributed_paths,
    fake_distributed_group,
    fake_triton_device,
    gather_seq,
    has_c10d_collectives,
    parallelize_attention_module,
    prepare_sharded_attn_weights,
    quantize_module_linears,
    rel_l2,
    relay_available,
    residual_add_op,
    run_post_grad_pass,
    sparse_value_format,
)
from .test_distributed_dense_fusion import (
    check_dense_batched_and_standalone,
    check_dense_causal_and_unaligned,
    check_dense_direct_multichunk_and_ownership,
    check_dense_dynamic_tpsp_blocks,
    check_dense_fp16_bias_and_narrow_output,
)

_ = (fake_triton_device, key, kv_gather, sparse_output, value)
_ops = torch.ops.piper_kernels
_c10d = torch.ops._c10d_functional
_aten = torch.ops.aten

_KV_GATHER_OP = "piper_kernels.convrot_int8_sparse_piper_prepare_gather_project_kv.default"
_ATTN_RS_OP = "piper_kernels.convrot_int8_sparse_piper_projected_query_attention_output.default"
_ATTN_RS_RESIDUAL_OP = (
    "piper_kernels.convrot_int8_sparse_piper_projected_query_attention_residual_add_.default"
)
_PROFILE_2HEAD = SparsePiperAttention((0.5, 1.0))._ratio_profile
_PROFILE_4HEAD = SparsePiperAttention((0.5, 1.0, 0.5, 1.0))._ratio_profile


def _make_distributed_output_meta_args(
    *,
    key_device: str | torch.device = "meta",
    base_device: str | torch.device = "meta",
    seq: int = 128,
    local_seq: int = 64,
    cos_rows: int = 128,
    q_out_features: int = 128,
    softmax_scale: float = 0.125,
    coarse_gate: torch.Tensor | None = None,
    input_group_size: int | None = None,
    fill_tensors: bool = False,
) -> tuple[tuple[Any, ...], torch.Tensor]:
    make = torch.zeros if fill_tensors else torch.empty
    heads, head_dim, hidden, batch, tiles = 2, 64, 128, 1, 2
    base = make((batch, local_seq, hidden), device=base_device, dtype=torch.bfloat16)
    gate = make((4, hidden), device=base_device, dtype=torch.bfloat16)
    gate_indices = torch.zeros(batch * local_seq, device=base_device, dtype=torch.int64)
    query_input = make(
        (batch, seq, hidden),
        device=key_device,
        dtype=torch.bfloat16 if input_group_size is not None else torch.int8,
    )
    query_scale = (
        None
        if input_group_size is not None
        else torch.ones((batch, seq), device=key_device, dtype=torch.float32)
        if fill_tensors
        else torch.empty((batch, seq), device=key_device, dtype=torch.float32)
    )
    key = make((batch, heads, seq, head_dim), device=key_device, dtype=torch.int8)
    args = (
        base,
        gate,
        gate_indices,
        False,
        query_input,
        query_scale,
        make((q_out_features, hidden), device=key_device, dtype=torch.int8),
        make((q_out_features, 1), device=key_device, dtype=torch.float32),
        make((head_dim,), device=key_device, dtype=torch.bfloat16),
        make((cos_rows, 32), device=key_device, dtype=torch.float32),
        make((cos_rows, 32), device=key_device, dtype=torch.float32),
        1e-5,
        softmax_scale,
        key,
        make((batch, heads, tiles), device=key_device, dtype=torch.float32),
        make((batch, heads, tiles, 2, head_dim), device=key_device, dtype=torch.int8),
        make((batch, heads, tiles, 2), device=key_device, dtype=torch.float32),
        make((batch, heads, tiles, head_dim), device=key_device, dtype=torch.float32),
        make((batch, heads, 0, head_dim), device=key_device, dtype=torch.float32),
        make((batch, heads, head_dim, seq), device=key_device, dtype=torch.int8),
        make((batch, heads, tiles, 1), device=key_device, dtype=torch.float32),
        make((batch, heads, tiles, head_dim), device=key_device, dtype=torch.bfloat16),
        _PROFILE_2HEAD,
        tiles,
        seq,
        0,
        make((hidden, heads * head_dim), device=key_device, dtype=torch.int8),
        make((hidden, 1), device=key_device, dtype=torch.float32),
        None,
        64,
        64,
        None,
        coarse_gate,
        0.125 if coarse_gate is not None else None,
        tiles if coarse_gate is not None else None,
    )
    return args, base


def test_distributed_output_validation_and_fake() -> None:
    residual_op = _ops.convrot_int8_sparse_piper_projected_query_attention_residual_add_.default
    output_op = _ops.convrot_int8_sparse_piper_projected_query_attention_output.default
    comm_kw = {"comm_group_size": 2, "comm_group_name": "tp_0"}
    with FakeTensorMode():
        valid_args, valid_base = _make_distributed_output_meta_args()
        assert residual_op(*valid_args, **comm_kw) is None
        standalone_out = output_op(*valid_args[4:], **comm_kw)
        assert standalone_out.shape == (1, 64, 128)
        assert standalone_out.dtype is torch.bfloat16

        wrong_rows_args, _ = _make_distributed_output_meta_args(local_seq=128)
        with pytest.raises(ValueError, match="local rank share"):
            residual_op(*wrong_rows_args, **comm_kw)

        wrong_dev_args, _ = _make_distributed_output_meta_args(key_device="meta", base_device="cpu")
        with pytest.raises(ValueError, match="storage device"):
            residual_op(*wrong_dev_args, **comm_kw)

        with pytest.raises(ValueError, match="comm_group_size >= 2"):
            output_op(*valid_args[4:], comm_group_size=1, comm_group_name="tp_0")
        with pytest.raises(ValueError, match="comm_group_size >= 2"):
            output_op(*valid_args[4:], comm_group_size=True, comm_group_name="tp_0")
        with pytest.raises((TypeError, RuntimeError)):
            output_op(*valid_args[4:], comm_group_size=2, comm_group_name=123)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="string comm_group_name"):
            sparse_output._projected_query_attention_output_op_fake(
                *valid_args[4:],
                comm_group_size=2,
                comm_group_name=123,  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="both comm_group_size and comm_group_name"):
            output_op(*valid_args[4:], comm_group_size=2, comm_group_name=None)
        odd_args, _ = _make_distributed_output_meta_args(seq=131, local_seq=64)
        with pytest.raises(ValueError, match="divide evenly"):
            residual_op(*odd_args, **comm_kw)
        with pytest.raises(ValueError, match="does not support head slicing"):
            residual_op(*valid_args, num_head_slices=2, **comm_kw)
        assert valid_base.shape == (1, 64, 128)


def test_distributed_output_pre_mutation_validation_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    residual_op = _ops.convrot_int8_sparse_piper_projected_query_attention_residual_add_.default
    comm_calls = 0

    def fail_comm(*_args: Any, **_kwargs: Any) -> Any:
        nonlocal comm_calls
        comm_calls += 1
        raise AssertionError("collective launched despite invalid metadata")

    monkeypatch.setattr(dist, "all_gather", fail_comm)
    monkeypatch.setattr(dist, "reduce_scatter", fail_comm)
    monkeypatch.setattr(dist, "reduce_scatter_tensor", fail_comm)

    with fake_distributed_group(rank=0, world_size=2) as pg:
        for pattern, overrides in (
            ("divide evenly", {"seq": 131, "local_seq": 64, "comm_group_size": 2}),
            ("must match resolved group", {"seq": 128, "local_seq": 32, "comm_group_size": 4}),
        ):
            args, base = _make_distributed_output_meta_args(
                key_device="cpu",
                base_device="cpu",
                seq=overrides["seq"],
                local_seq=overrides["local_seq"],
                fill_tensors=True,
            )
            torch.manual_seed(11)
            base.copy_(torch.randn_like(base))
            before = base.clone()
            with pytest.raises(ValueError, match=pattern):
                residual_op(
                    *args,
                    comm_group_size=overrides["comm_group_size"],
                    comm_group_name=pg.group_name,
                )
            assert comm_calls == 0
            assert torch.equal(base, before)


@pytest.mark.gpu
def test_distributed_output_pre_mutation_validation_gpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if torch.cuda.device_count() < 1:
        pytest.skip("requires at least 1 CUDA/ROCm GPU")
    residual_op = _ops.convrot_int8_sparse_piper_projected_query_attention_residual_add_.default
    comm_calls = 0

    def fail_comm(*_args: Any, **_kwargs: Any) -> Any:
        nonlocal comm_calls
        comm_calls += 1
        raise AssertionError("collective launched despite invalid metadata")

    monkeypatch.setattr(dist, "all_gather", fail_comm)
    monkeypatch.setattr(dist, "reduce_scatter", fail_comm)
    monkeypatch.setattr(dist, "reduce_scatter_tensor", fail_comm)

    with fake_distributed_group(rank=0, world_size=2) as pg:
        cases = [
            ("RoPE cos/sin", {"cos_rows": 64, "input_group_size": None}),
            ("RoPE cos/sin", {"cos_rows": 64, "input_group_size": 64}),
            ("Q heads", {"q_out_features": 64}),
            ("softmax scale", {"softmax_scale": 0.0}),
            (
                "coarse gate",
                {"coarse_gate": torch.randn((1, 64, 2, 64), device="cuda", dtype=torch.bfloat16)},
            ),
            ("storage device", {"key_device": "cuda", "base_device": "cpu"}),
        ]
        for pattern, overrides in cases:
            make_kwargs: dict[str, Any] = {
                "key_device": "cuda",
                "base_device": "cuda",
                "fill_tensors": True,
                **overrides,
            }
            args, base = _make_distributed_output_meta_args(**make_kwargs)
            torch.manual_seed(11)
            base.copy_(torch.randn_like(base))
            before = base.clone()
            igs = overrides.get("input_group_size")
            with pytest.raises(ValueError, match=pattern):
                residual_op(
                    *args,
                    input_group_size=igs,  # type: ignore[arg-type]
                    comm_group_size=2,
                    comm_group_name=pg.group_name,
                )
            assert comm_calls == 0
            assert torch.equal(base, before)


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("residual", [True, False])
def test_fold_distributed_attention_output_fx(
    fake_triton_device: None,
    batch: int,
    residual: bool,
) -> None:
    with FakeTensorMode():
        graph = torch.fx.Graph()
        placeholders = {
            name: graph.placeholder(name)
            for name in (
                "qi",
                "qw",
                "qs",
                "cos",
                "sin",
                "k0",
                "k1",
                "k2",
                "k3",
                "k4",
                "k5",
                "v0",
                "v1",
                "v2",
                "ow",
                "os",
            )
        }
        full_val = torch.empty((batch, 128, 128), device=DEVICE, dtype=torch.bfloat16)
        attn_out = graph.call_function(
            _ops.convrot_int8_sparse_piper_projected_query_attention_output.default,
            args=(
                placeholders["qi"],
                None,
                placeholders["qw"],
                placeholders["qs"],
                None,
                placeholders["cos"],
                placeholders["sin"],
                1e-5,
                0.088,
                placeholders["k0"],
                placeholders["k1"],
                placeholders["k2"],
                placeholders["k3"],
                placeholders["k4"],
                placeholders["k5"],
                placeholders["v0"],
                placeholders["v1"],
                placeholders["v2"],
                None,
                2,
                128,
                0,
                placeholders["ow"],
                placeholders["os"],
                None,
                64,
            ),
        )
        attn_out.meta["val"] = full_val
        wait_node = add_sequence_reduce_scatter(
            graph, attn_out, batch=batch, local_seq=64, hidden=128
        )
        if residual:
            base = graph.placeholder("base")
            gate = graph.placeholder("gate")
            idx = graph.placeholder("idx")
            base_val = torch.empty((batch, 64, 128), device=DEVICE, dtype=torch.bfloat16)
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

        run_post_grad_pass(graph, attention=True)
        graph.lint()
        assert not has_c10d_collectives(graph)
        targets = [n.target for n in graph.nodes if n.op == "call_function"]
        if residual:
            assert (
                _ops.convrot_int8_sparse_piper_projected_query_attention_output.default
                not in targets
            )
            assert any(
                n.target is AUTO_FUNCTIONALIZED
                and n.args
                and n.args[0] is SPARSE_RESIDUAL_ADD
                and n.kwargs.get("comm_group_size") == 2
                and n.kwargs.get("comm_group_name") == "tp_0"
                for n in graph.nodes
            )
        else:
            assert any(
                n.target is _ops.convrot_int8_sparse_piper_projected_query_attention_output.default
                and n.kwargs.get("comm_group_size") == 2
                and n.kwargs.get("comm_group_name") == "tp_0"
                for n in graph.nodes
            )


def test_fold_distributed_attention_output_fx_shared_negative(fake_triton_device: None) -> None:
    with FakeTensorMode():
        graph = torch.fx.Graph()
        p = graph.placeholder("p")
        attn_out = graph.call_function(
            _ops.convrot_int8_sparse_piper_projected_query_attention_output.default,
            args=tuple([p] * 26),
        )
        attn_out.meta["val"] = torch.empty((1, 128, 128), device=DEVICE, dtype=torch.bfloat16)
        wait_node = add_sequence_reduce_scatter(graph, attn_out, batch=1, local_seq=64, hidden=128)
        extra = graph.call_function(_aten.neg.default, args=(attn_out,))
        graph.output((wait_node, extra))
        run_post_grad_pass(graph, attention=True)
        assert has_c10d_collectives(graph)
        assert not any(
            n.target is _ops.convrot_int8_sparse_piper_projected_query_attention_output.default
            and n.kwargs.get("comm_group_size") is not None
            for n in graph.nodes
        )


def _build_kv_sym_size_graph(*, bad_dim: bool) -> torch.fx.Graph:
    graph = torch.fx.Graph()
    x_local = graph.placeholder("x_local")
    x_local.meta["val"] = torch.empty((2, 64, 128), device=DEVICE, dtype=torch.bfloat16)
    kw, ks, nw = graph.placeholder("kw"), graph.placeholder("ks"), graph.placeholder("nw")
    cos, sin = graph.placeholder("cos"), graph.placeholder("sin")
    vw, vs = graph.placeholder("vw"), graph.placeholder("vs")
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
        extras.append(graph.call_function(_aten.sym_size.int, args=(ag_out, 3)))
    prep = graph.call_function(_ops.convrot_int8_prepare_input.default, args=(ag_out, 64, None))
    q_val = torch.empty((2, 128, 128), device=DEVICE, dtype=torch.int8)
    s_val = torch.empty((2, 128), device=DEVICE, dtype=torch.float32)
    prep.meta["val"] = (q_val, s_val)
    q_item = graph.call_function(operator.getitem, args=(prep, 0))
    q_item.meta["val"] = q_val
    s_item = graph.call_function(operator.getitem, args=(prep, 1))
    s_item.meta["val"] = s_val
    key_node = graph.call_function(
        _ops.convrot_int8_sparse_piper_project_key.default,
        args=(q_item, s_item, kw, ks, nw, cos, sin, 1e-5, 0, None, None),
        kwargs={"head_dim": 64},
    )
    val_node = graph.call_function(
        _ops.convrot_int8_sparse_piper_project_value.default,
        args=(q_item, s_item, vw, vs, None, 64, None, 0),
    )
    out_items: list[torch.fx.Node] = []
    for node, count in ((key_node, 6), (val_node, 3)):
        vals = tuple(torch.empty((1,), device=DEVICE, dtype=torch.int8) for _ in range(count))
        node.meta["val"] = vals
        for idx, val in enumerate(vals):
            item = graph.call_function(operator.getitem, args=(node, idx))
            item.meta["val"] = val
            if idx == 0:
                out_items.append(item)
    graph.output((*extras, *out_items))
    return graph


def test_rewrite_sym_size_users_negative_dims_and_static_int(fake_triton_device: None) -> None:
    with FakeTensorMode():
        valid_graph = _build_kv_sym_size_graph(bad_dim=False)
        x_local = next(n for n in valid_graph.nodes if n.op == "placeholder")
        neg_batch, neg_hidden = [
            n
            for n in valid_graph.nodes
            if n.op == "call_function" and n.target is _aten.sym_size.int and n.args[1] in (-3, -1)
        ]
        run_post_grad_pass(valid_graph, attention=True)
        valid_graph.lint()

        assert not has_c10d_collectives(valid_graph)
        assert _ops.convrot_int8_sparse_piper_prepare_gather_project_kv.default in [
            n.target for n in valid_graph.nodes if n.op == "call_function"
        ]
        assert neg_batch.args == (x_local, -3)
        assert neg_hidden.args == (x_local, -1)
        out_seq = valid_graph.output_node().args[0][0]
        assert isinstance(out_seq, torch.fx.Node)
        assert out_seq.target is operator.mul
        assert out_seq.meta["val"] == 128
        local_seq_node = out_seq.args[0]
        assert isinstance(local_seq_node, torch.fx.Node)
        assert local_seq_node.args == (x_local, 1)
        assert local_seq_node.meta["val"] == 64

        bad_graph = _build_kv_sym_size_graph(bad_dim=True)
        run_post_grad_pass(bad_graph, attention=True)
        assert has_c10d_collectives(bad_graph)
        assert _c10d.all_gather_into_tensor.default in [
            n.target for n in bad_graph.nodes if n.op == "call_function"
        ]


def _build_compile_options(capture: FunctionalTargetCapturePass) -> dict[str, Any]:
    opts = compile_options(ffn=True, attention=True, residual_updates=True)
    return capture.wrap_options(opts)


def _check_quantized_all_gather_sibling_linears(
    mesh: DeviceMesh,
    pg: dist.ProcessGroup,
    rank: int,
    world: int,
    device: torch.device,
) -> None:
    class _SiblingPair(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj_a = nn.Linear(LIVE_HIDDEN, LIVE_HIDDEN, bias=True, dtype=torch.bfloat16)
            self.proj_b = nn.Linear(LIVE_HIDDEN, LIVE_HIDDEN, bias=True, dtype=torch.bfloat16)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return self.proj_a(x), self.proj_b(x)

    class _WrapPair(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.pair = _SiblingPair()

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return self.pair(x)

    torch.manual_seed(77)
    pair_weights = {
        "pair.proj_a": torch.randn(LIVE_HIDDEN, LIVE_HIDDEN, dtype=torch.bfloat16) * 0.02,
        "pair.proj_b": torch.randn(LIVE_HIDDEN, LIVE_HIDDEN, dtype=torch.bfloat16) * 0.02,
    }
    pair_biases = {
        "pair.proj_a": torch.randn(LIVE_HIDDEN, dtype=torch.bfloat16) * 0.05,
        "pair.proj_b": torch.randn(LIVE_HIDDEN, dtype=torch.bfloat16) * 0.05,
    }

    dist_mod = _WrapPair().to(device).eval()
    quantize_module_linears(
        dist_mod,
        pair_weights,
        {},
        biases=pair_biases,
        mesh=mesh,
        rank=rank,
        world=world,
        device=device,
        colwise_names=frozenset({"pair.proj_a", "pair.proj_b"}),
    )
    parallelize_module(
        dist_mod,
        mesh,
        {
            "pair": PrepareModuleInput(
                input_layouts=(Shard(1),),
                desired_input_layouts=(Replicate(),),
                use_local_output=True,
            ),
            "pair.proj_a": ColwiseParallel(),
            "pair.proj_b": ColwiseParallel(),
        },
        src_data_rank=None,
    )
    capture = FunctionalTargetCapturePass()
    compiled_dist = torch.compile(dist_mod, options=capture.wrap_options(compile_options()))

    ref_fn = None
    if rank == 0:
        ref_mod = _WrapPair().to(device).eval()
        quantize_module_linears(ref_mod, pair_weights, {}, biases=pair_biases, device=device)
        ref_fn = torch.compile(ref_mod, options=compile_options())

    seq = 256
    local_seq = seq // world
    mine = slice(rank * local_seq, (rank + 1) * local_seq)
    torch.manual_seed(88)
    full_x = torch.randn(1, seq, LIVE_HIDDEN, dtype=torch.bfloat16)
    out_a, out_b = compiled_dist(full_x[:, mine].contiguous().to(device))
    parts_a = [torch.empty_like(out_a) for _ in range(world)]
    parts_b = [torch.empty_like(out_b) for _ in range(world)]
    dist.all_gather(parts_a, out_a.contiguous(), group=pg)
    dist.all_gather(parts_b, out_b.contiguous(), group=pg)
    if rank == 0:
        assert ref_fn is not None
        ref_a, ref_b = ref_fn(full_x.to(device))
        assert rel_l2(torch.cat(parts_a, dim=-1), ref_a) < 0.005
        assert rel_l2(torch.cat(parts_b, dim=-1), ref_b) < 0.005

    assert capture.calls == 1
    assert "piper_kernels.convrot_int8_prepare_input.default" in capture.target_names
    assert "piper_kernels.convrot_int8_linear_prepared.default" in capture.target_names
    assert "_c10d_functional.all_gather_into_tensor_coalesced.default" in capture.target_names
    assert "_c10d_functional.all_gather_into_tensor.default" not in capture.target_names


def _compile_sparse_block(
    mesh: DeviceMesh,
    rank: int,
    world: int,
    device: torch.device,
    weights: dict[str, torch.Tensor],
    norms: dict[str, torch.Tensor],
    *,
    dynamic: bool = True,
) -> tuple[Any, FunctionalTargetCapturePass]:
    block = LiveBlock(LIVE_HEADS // world, sparse=True).to(device).eval()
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
    parallelize_attention_module(block, mesh, sparse=True)
    capture = FunctionalTargetCapturePass()
    compiled = torch.compile(
        lambda h, c, s, gi, bl, cg: h.copy_(block(h, c, s, gi, bl, cg)),
        dynamic=dynamic,
        options=_build_compile_options(capture),
    )
    return compiled, capture


def _check_dynamic_tpsp_blocks(
    mesh: DeviceMesh,
    pg: dist.ProcessGroup,
    rank: int,
    world: int,
    device: torch.device,
    weights: dict[str, torch.Tensor],
    norms: dict[str, torch.Tensor],
    cos_all: torch.Tensor,
    sin_all: torch.Tensor,
    ref_fn: Any,
) -> None:
    compiled, capture = _compile_sparse_block(
        mesh, rank, world, device, weights, norms, dynamic=True
    )
    with count_distributed_paths() as path_counts:
        # Keep cos_all/sin_all shape fixed; only sequence dims are dynamic -> capture.calls == 1.
        for seq in (1024, 512):
            torch.manual_seed(100 + seq)
            full_h = torch.randn(1, seq, LIVE_HIDDEN, dtype=torch.bfloat16)
            full_gi = torch.arange(seq, dtype=torch.int64) % 4
            local_seq = seq // world
            mine = slice(rank * local_seq, (rank + 1) * local_seq)

            local_h = full_h[:, mine].clone(memory_format=torch.contiguous_format).to(device)
            local_gi = full_gi[mine].contiguous().to(device)
            torch._dynamo.mark_dynamic(local_h, 1)
            torch._dynamo.mark_dynamic(local_gi, 0)
            compiled(local_h, cos_all, sin_all, local_gi, None, None)
            gathered = gather_seq(local_h, world, pg)

            if rank == 0:
                assert ref_fn is not None
                ref_h = full_h.clone().to(device)
                ref_gi = full_gi.clone().to(device)
                torch._dynamo.mark_dynamic(ref_h, 1)
                torch._dynamo.mark_dynamic(ref_gi, 0)
                ref_fn(ref_h, cos_all, sin_all, ref_gi, None, None)
                assert rel_l2(gathered, ref_h) < 0.005, (
                    f"hybrid seq={seq} rel_l2={rel_l2(gathered, ref_h)}"
                )

    assert path_counts == {"peer_exchanges": 2, "fallback": 0}
    assert capture.calls == 1, f"hybrid recompiled: calls={capture.calls}"
    assert not any(name.startswith("_c10d_functional.") for name in capture.target_names), (
        f"hybrid leftover collectives: {capture.target_names}"
    )
    assert _KV_GATHER_OP in capture.target_names, f"hybrid: {capture.target_names}"
    assert _ATTN_RS_RESIDUAL_OP in capture.target_names, f"hybrid: {capture.target_names}"
    assert "piper_kernels.convrot_int8_ffn_update_.default" in capture.target_names, (
        f"hybrid: {capture.target_names}"
    )


def _check_block_lengths(
    mesh: DeviceMesh,
    pg: dist.ProcessGroup,
    rank: int,
    world: int,
    device: torch.device,
    weights: dict[str, torch.Tensor],
    norms: dict[str, torch.Tensor],
    cos_all: torch.Tensor,
    sin_all: torch.Tensor,
    ref_fn: Any,
) -> None:
    compiled_block, capture = _compile_sparse_block(
        mesh, rank, world, device, weights, norms, dynamic=True
    )
    seq = 512
    local_seq = seq // world
    mine = slice(rank * local_seq, (rank + 1) * local_seq)
    torch.manual_seed(202)
    full_h = torch.randn(1, seq, LIVE_HIDDEN, dtype=torch.bfloat16)
    full_gi = torch.arange(seq, dtype=torch.int64) % 4
    bl_full = torch.tensor([64, 64, 64, 64, 64, 64, 64, 52], device=device, dtype=torch.int32)
    lh = full_h[:, mine].clone(memory_format=torch.contiguous_format).to(device)
    lgi = full_gi[mine].contiguous().to(device)
    with count_distributed_paths() as path_counts:
        compiled_block(lh, cos_all, sin_all, lgi, bl_full, None)
    gathered = gather_seq(lh, world, pg)
    if rank == 0:
        assert ref_fn is not None
        rh = full_h.clone().to(device)
        rgi = full_gi.clone().to(device)
        ref_fn(rh, cos_all, sin_all, rgi, bl_full, None)
        assert rel_l2(gathered, rh) < 0.005
    assert path_counts == {"peer_exchanges": 1, "fallback": 0}
    assert capture.calls == 1
    assert not any(name.startswith("_c10d_functional.") for name in capture.target_names)
    assert _KV_GATHER_OP in capture.target_names
    assert _ATTN_RS_RESIDUAL_OP in capture.target_names


def _check_batched(
    mesh: DeviceMesh,
    pg: dist.ProcessGroup,
    rank: int,
    world: int,
    device: torch.device,
    weights: dict[str, torch.Tensor],
    norms: dict[str, torch.Tensor],
    cos_all: torch.Tensor,
    sin_all: torch.Tensor,
    ref_fn: Any,
) -> None:
    compiled_block, capture = _compile_sparse_block(
        mesh, rank, world, device, weights, norms, dynamic=True
    )
    seq = 512
    local_seq = seq // world
    mine = slice(rank * local_seq, (rank + 1) * local_seq)
    torch.manual_seed(303)
    full_h_b2 = torch.randn(2, seq, LIVE_HIDDEN, dtype=torch.bfloat16)
    full_gi_b2 = torch.arange(seq, dtype=torch.int64) % 4
    lh_b2 = full_h_b2[:, mine].clone(memory_format=torch.contiguous_format).to(device)
    lgi_b2 = full_gi_b2[mine].contiguous().to(device)
    with count_distributed_paths() as path_counts:
        compiled_block(lh_b2, cos_all, sin_all, lgi_b2, None, None)
    gathered_b2 = gather_seq(lh_b2, world, pg)
    if rank == 0:
        assert ref_fn is not None
        rh_b2 = full_h_b2.clone().to(device)
        ref_fn(rh_b2, cos_all, sin_all, full_gi_b2.clone().to(device), None, None)
        assert rel_l2(gathered_b2, rh_b2) < 0.005
    assert path_counts == {"peer_exchanges": 1, "fallback": 0}
    assert capture.calls == 1
    assert not any(name.startswith("_c10d_functional.") for name in capture.target_names)
    assert _KV_GATHER_OP in capture.target_names
    # 1D sequence-length `gate_indices` broadcast over batch=2 intentionally lowers without
    # `residual_add_`, exercising batched standalone `projected_query_attention_reduce_scatter`.
    assert _ATTN_RS_OP in capture.target_names
    assert "piper_kernels.convrot_int8_ffn.default" in capture.target_names


def _check_unaligned_local_seq_fallback(
    mesh: DeviceMesh,
    pg: dist.ProcessGroup,
    rank: int,
    world: int,
    device: torch.device,
    weights: dict[str, torch.Tensor],
    norms: dict[str, torch.Tensor],
    cos_all: torch.Tensor,
    sin_all: torch.Tensor,
    ref_fn: Any,
) -> None:
    # seq=192 -> local_seq=96 (% 64 != 0): exercises kv_gather and distributed_output fallbacks.
    compiled_block, capture = _compile_sparse_block(
        mesh, rank, world, device, weights, norms, dynamic=False
    )
    seq = 192
    local_seq = seq // world
    mine = slice(rank * local_seq, (rank + 1) * local_seq)
    torch.manual_seed(606)
    full_h = torch.randn(1, seq, LIVE_HIDDEN, dtype=torch.bfloat16)
    full_gi = torch.arange(seq, dtype=torch.int64) % 4
    lh = full_h[:, mine].clone(memory_format=torch.contiguous_format).to(device)
    lgi = full_gi[mine].contiguous().to(device)
    with count_distributed_paths() as path_counts:
        compiled_block(lh, cos_all, sin_all, lgi, None, None)
    gathered = gather_seq(lh, world, pg)
    if rank == 0:
        assert ref_fn is not None
        rh = full_h.clone().to(device)
        ref_fn(rh, cos_all, sin_all, full_gi.clone().to(device), None, None)
        assert rel_l2(gathered, rh) < 0.005
    assert path_counts == {"peer_exchanges": 0, "fallback": 1}
    assert capture.calls == 1
    assert not any(name.startswith("_c10d_functional.") for name in capture.target_names)
    assert _KV_GATHER_OP in capture.target_names
    assert _ATTN_RS_RESIDUAL_OP in capture.target_names


def _check_coarse(
    mesh: DeviceMesh,
    pg: dist.ProcessGroup,
    rank: int,
    world: int,
    device: torch.device,
    weights: dict[str, torch.Tensor],
    norms: dict[str, torch.Tensor],
    cos_all: torch.Tensor,
    sin_all: torch.Tensor,
    ref_fn: Any,
) -> None:
    seq = 512
    local_seq = seq // world
    mine = slice(rank * local_seq, (rank + 1) * local_seq)

    compiled_coarse, cap_coarse = _compile_sparse_block(
        mesh, rank, world, device, weights, norms, dynamic=False
    )
    torch.manual_seed(404)
    ch = torch.randn(1, seq, LIVE_HIDDEN, dtype=torch.bfloat16)
    cgi = torch.arange(seq, dtype=torch.int64) % 4
    coarse_g = torch.sigmoid(
        torch.randn(1, seq, LIVE_HEADS, LIVE_HEAD_DIM, dtype=torch.bfloat16)
    ).to(device)
    l_cg = coarse_g[
        :, :, rank * (LIVE_HEADS // world) : (rank + 1) * (LIVE_HEADS // world)
    ].contiguous()
    l_ch = ch[:, mine].clone(memory_format=torch.contiguous_format).to(device)
    l_cgi = cgi[mine].contiguous().to(device)
    with count_distributed_paths() as coarse_counts:
        compiled_coarse(l_ch, cos_all, sin_all, l_cgi, None, l_cg)
    gathered_c = gather_seq(l_ch, world, pg)
    if rank == 0:
        assert ref_fn is not None
        rc = ch.clone().to(device)
        ref_fn(rc, cos_all, sin_all, cgi.clone().to(device), None, coarse_g)
        assert rel_l2(gathered_c, rc) < 0.005
    assert coarse_counts == {"peer_exchanges": 1, "fallback": 0}
    assert cap_coarse.calls == 1
    assert not any(name.startswith("_c10d_functional.") for name in cap_coarse.target_names)
    assert _KV_GATHER_OP in cap_coarse.target_names
    assert _ATTN_RS_RESIDUAL_OP in cap_coarse.target_names


def _check_standalone(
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
    seq = 512
    local_seq = seq // world
    mine = slice(rank * local_seq, (rank + 1) * local_seq)

    class _WrapStandalone(nn.Module):
        def __init__(self, heads: int) -> None:
            super().__init__()
            self.attn = RotaryAttn(heads, sparse=True)
            self.ff = SwiGLUFFN()

        def forward(self, h: torch.Tensor, c: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
            a = self.attn(h, c, s, None, None)
            return a + self.ff(a)

    standalone = _WrapStandalone(LIVE_HEADS // world).to(device).eval()
    quantize_module_linears(
        standalone,
        weights,
        norms,
        mesh=mesh,
        rank=rank,
        world=world,
        device=device,
        colwise_names=ATTN_COLWISE,
        rowwise_names=ATTN_ROWWISE,
    )
    parallelize_attention_module(standalone, mesh, sparse=True)
    cap_sa = FunctionalTargetCapturePass()
    compiled_sa = torch.compile(
        standalone,
        options=cap_sa.wrap_options(compile_options(ffn=True, attention=True)),
    )
    torch.manual_seed(505)
    sa_h = torch.randn(1, seq, LIVE_HIDDEN, dtype=torch.bfloat16)
    with count_distributed_paths() as sa_counts:
        sa_out = compiled_sa(
            sa_h[:, mine].clone(memory_format=torch.contiguous_format).to(device),
            cos_all,
            sin_all,
        )
    gathered_sa = gather_seq(sa_out, world, pg)
    if rank == 0:
        sa_ref = _WrapStandalone(LIVE_HEADS).to(device).eval()
        quantize_module_linears(sa_ref, weights, norms, device=device)
        sa_ref_opts = compile_options(ffn=True, attention=True)
        compiled_sa_ref = torch.compile(sa_ref, options=sa_ref_opts)
        ref_sa_out = compiled_sa_ref(sa_h.to(device), cos_all, sin_all)
        rel = rel_l2(gathered_sa, ref_sa_out)
        assert rel < 0.02, f"standalone rel_l2={rel}"
    assert sa_counts == {"peer_exchanges": 1, "fallback": 0}
    assert cap_sa.calls == 1
    assert not any(name.startswith("_c10d_functional.") for name in cap_sa.target_names)
    assert _KV_GATHER_OP in cap_sa.target_names
    assert _ATTN_RS_OP in cap_sa.target_names
    assert "piper_kernels.convrot_int8_ffn.default" in cap_sa.target_names


def _check_bias_fp16_and_projected_gate(
    mesh: DeviceMesh,
    pg: dist.ProcessGroup,
    rank: int,
    world: int,
    device: torch.device,
    cos_all: torch.Tensor,
    sin_all: torch.Tensor,
) -> None:
    class _WrapAttnBiasGate(nn.Module):
        def __init__(self, heads: int) -> None:
            super().__init__()
            self.attn = RotaryAttn(
                heads,
                sparse=True,
                use_projected_gate=True,
                bias=True,
                dtype=torch.float16,
            )

        def forward(
            self,
            h: torch.Tensor,
            c: torch.Tensor,
            s: torch.Tensor,
            bl: torch.Tensor | None = None,
            cg: torch.Tensor | None = None,
        ) -> torch.Tensor:
            return self.attn(h, c, s, bl, cg)

    torch.manual_seed(909)
    scale = 0.02
    fp16_weights = {
        "attn.to_q": torch.randn(LIVE_HIDDEN, LIVE_HIDDEN, dtype=torch.float16) * scale,
        "attn.to_k": torch.randn(LIVE_HIDDEN, LIVE_HIDDEN, dtype=torch.float16) * scale,
        "attn.to_v": torch.randn(LIVE_HIDDEN, LIVE_HIDDEN, dtype=torch.float16) * scale,
        "attn.to_gate": torch.randn(LIVE_HIDDEN, LIVE_HIDDEN, dtype=torch.float16) * scale,
        "attn.to_out.0": torch.randn(LIVE_HIDDEN, LIVE_HIDDEN, dtype=torch.float16) * scale,
    }
    fp16_biases = {
        name: torch.randn(LIVE_HIDDEN, dtype=torch.float16) * 0.05 for name in fp16_weights
    }
    fp16_norms = {
        "attn.norm_q": torch.rand(LIVE_HEAD_DIM, dtype=torch.float16).add_(0.5),
        "attn.norm_k": torch.rand(LIVE_HEAD_DIM, dtype=torch.float16).add_(0.5),
    }

    dist_mod = _WrapAttnBiasGate(LIVE_HEADS // world).to(device).eval()
    quantize_module_linears(
        dist_mod,
        fp16_weights,
        fp16_norms,
        biases=fp16_biases,
        mesh=mesh,
        rank=rank,
        world=world,
        device=device,
        colwise_names=frozenset({*ATTN_COLWISE, "attn.to_gate"}),
        rowwise_names=ATTN_ROWWISE,
    )
    parallelize_attention_module(dist_mod, mesh, sparse=True, include_gate=True)
    capture = FunctionalTargetCapturePass()
    compiled_dist = torch.compile(
        dist_mod,
        options=capture.wrap_options(compile_options(attention=True)),
    )

    ref_fn = None
    if rank == 0:
        ref_mod = _WrapAttnBiasGate(LIVE_HEADS).to(device).eval()
        quantize_module_linears(
            ref_mod, fp16_weights, fp16_norms, biases=fp16_biases, device=device
        )
        ref_fn = torch.compile(
            ref_mod,
            options=compile_options(attention=True),
        )

    seq = 512
    local_seq = seq // world
    mine = slice(rank * local_seq, (rank + 1) * local_seq)
    torch.manual_seed(910)
    full_h = torch.randn(1, seq, LIVE_HIDDEN, dtype=torch.float16)
    with count_distributed_paths() as path_counts:
        dist_out = compiled_dist(full_h[:, mine].contiguous().to(device), cos_all, sin_all)
    gathered = gather_seq(dist_out, world, pg)
    if rank == 0:
        assert ref_fn is not None
        ref_out = ref_fn(full_h.to(device), cos_all, sin_all)
        rel = rel_l2(gathered, ref_out)
        assert rel < 0.02, f"fp16+bias+projected_gate rel_l2={rel}"
    assert path_counts == {"peer_exchanges": 1, "fallback": 0}
    assert capture.calls == 1
    assert not any(name.startswith("_c10d_functional.") for name in capture.target_names)
    assert _KV_GATHER_OP in capture.target_names
    assert _ATTN_RS_OP in capture.target_names
    # Assert `to_gate` folded into the attention output op rather than staying separate.
    assert "piper_kernels.convrot_int8_linear.default" not in capture.target_names
    assert "piper_kernels.convrot_int8_linear_prepared.default" not in capture.target_names


def _check_direct_multichunk_and_inplace_ownership(
    pg: dist.ProcessGroup,
    rank: int,
    world: int,
    device: torch.device,
    weights: dict[str, torch.Tensor],
    norms: dict[str, torch.Tensor],
    cos_all: torch.Tensor,
    sin_all: torch.Tensor,
) -> None:
    batch, seq = 2, 256
    local_seq = seq // world
    mine = slice(rank * local_seq, (rank + 1) * local_seq)
    (q_full, k_full, v_full, o_full), (q_local, k_local, v_local, o_local) = (
        prepare_sharded_attn_weights(rank, world, device, weights)
    )
    q_norm, k_norm = norms["attn.norm_q"].to(device), norms["attn.norm_k"].to(device)

    torch.manual_seed(707)
    full_h = torch.randn(batch, seq, LIVE_HIDDEN, dtype=torch.bfloat16, device=device)
    full_base = torch.randn(batch, seq, LIVE_HIDDEN, dtype=torch.bfloat16, device=device)
    gate = torch.randn(4, LIVE_HIDDEN, dtype=torch.bfloat16, device=device)
    full_gi_2d = (torch.arange(batch * seq, device=device, dtype=torch.int64) % 4).view(batch, seq)
    cos_seq, sin_seq = cos_all[:seq].contiguous(), sin_all[:seq].contiguous()

    qdata_2d, scale_1d = _ops.convrot_int8_prepare_input.default(
        full_h.view(batch * seq, LIVE_HIDDEN), 64, None
    )
    full_qdata, full_scale = qdata_2d.view(batch, seq, LIVE_HIDDEN), scale_1d.view(batch, seq)
    k_out = _ops.convrot_int8_sparse_piper_project_key.default(
        full_qdata, full_scale, k_local.qdata, k_local.scale, k_norm, cos_seq, sin_seq, 1e-5, 0
    )
    v_format = int(sparse_value_format())
    v_out = _ops.convrot_int8_sparse_piper_project_value.default(
        full_qdata, full_scale, v_local.qdata, v_local.scale, value_format=v_format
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
        LIVE_HEAD_DIM**-0.5,
        *k_out,
        *v_out,
        _PROFILE_2HEAD,
        2,
        seq,
        0,
        o_local.qdata,
        o_local.scale,
        None,
        64,
        64,
    )

    with count_distributed_paths() as path_counts:
        _ops.convrot_int8_sparse_piper_projected_query_attention_residual_add_.default(
            local_base,
            gate,
            local_gi,
            False,
            *common_args,
            comm_group_size=world,
            comm_group_name=pg.group_name,
        )

    assert local_base.data_ptr() == base_ptr
    assert path_counts == {"peer_exchanges": 2, "fallback": 0}
    gathered_base = gather_seq(local_base, world, pg)

    if rank == 0:
        ref_k_out = _ops.convrot_int8_sparse_piper_project_key.default(
            full_qdata, full_scale, k_full.qdata, k_full.scale, k_norm, cos_seq, sin_seq, 1e-5, 0
        )
        ref_v_out = _ops.convrot_int8_sparse_piper_project_value.default(
            full_qdata, full_scale, v_full.qdata, v_full.scale, value_format=v_format
        )
        ref_base = full_base.clone()
        _ops.convrot_int8_sparse_piper_projected_query_attention_residual_add_.default(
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
            LIVE_HEAD_DIM**-0.5,
            *ref_k_out,
            *ref_v_out,
            _PROFILE_4HEAD,
            2,
            seq,
            0,
            o_full.qdata,
            o_full.scale,
            None,
            64,
            64,
        )
        assert rel_l2(gathered_base, ref_base) < 0.005

    before_fail = local_base.clone()
    bad_args = (*common_args[:5], cos_seq[:-1], sin_seq[:-1], *common_args[7:])
    with pytest.raises(ValueError, match="RoPE"):
        _ops.convrot_int8_sparse_piper_projected_query_attention_residual_add_.default(
            local_base,
            gate,
            local_gi,
            False,
            *bad_args,
            comm_group_size=world,
            comm_group_name=pg.group_name,
        )
    assert local_base.data_ptr() == base_ptr
    assert torch.equal(local_base, before_fail)


def _2gpu_block_worker(rank: int, world: int, store_path: str, backend: str) -> None:
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    init_kwargs: dict[str, Any] = {
        "backend": backend,
        "rank": rank,
        "world_size": world,
        "store": dist.FileStore(store_path, world),
        "timeout": timedelta(minutes=5),
    }
    if backend == "piper_relay":
        from piper_offload.communication import (  # noqa: PLC0415
            RelayOptions,
            register_relay_backend,
        )

        register_relay_backend()
        init_kwargs["pg_options"] = RelayOptions(staging_bytes=16 << 20, transport="shared")

    dist.init_process_group(**init_kwargs)
    try:
        mesh = init_device_mesh("cuda", (world,), mesh_dim_names=("tp",))
        pg = mesh.get_group("tp")
        torch.manual_seed(42)
        scale = 0.02
        weights = {
            "attn.to_q": torch.randn(LIVE_HIDDEN, LIVE_HIDDEN, dtype=torch.bfloat16) * scale,
            "attn.to_k": torch.randn(LIVE_HIDDEN, LIVE_HIDDEN, dtype=torch.bfloat16) * scale,
            "attn.to_v": torch.randn(LIVE_HIDDEN, LIVE_HIDDEN, dtype=torch.bfloat16) * scale,
            "attn.to_out.0": torch.randn(LIVE_HIDDEN, LIVE_HIDDEN, dtype=torch.bfloat16) * scale,
            "ff.gate_proj": torch.randn(LIVE_INTERMEDIATE, LIVE_HIDDEN, dtype=torch.bfloat16)
            * scale,
            "ff.value_proj": torch.randn(LIVE_INTERMEDIATE, LIVE_HIDDEN, dtype=torch.bfloat16)
            * scale,
            "ff.down_proj": torch.randn(LIVE_HIDDEN, LIVE_INTERMEDIATE, dtype=torch.bfloat16)
            * scale,
        }
        norms = {
            "attn.norm_q": torch.rand(LIVE_HEAD_DIM, dtype=torch.bfloat16).add_(0.5),
            "attn.norm_k": torch.rand(LIVE_HEAD_DIM, dtype=torch.bfloat16).add_(0.5),
        }
        angles = torch.rand(LIVE_MAX_SEQ, LIVE_ROTARY_DIM, dtype=torch.float32) * (2 * torch.pi)
        cos_all = angles.cos().to(device)
        sin_all = angles.sin().to(device)

        with torch.inference_mode():
            ref_fn = None
            if rank == 0:
                ref_block = LiveBlock(LIVE_HEADS, sparse=True).to(device).eval()
                quantize_module_linears(ref_block, weights, norms, device=device)
                ref_opts = compile_options(ffn=True, attention=True, residual_updates=True)
                ref_fn = torch.compile(
                    lambda h, c, s, gi, bl, cg: h.copy_(ref_block(h, c, s, gi, bl, cg)),
                    dynamic=True,
                    options=ref_opts,
                )

            _check_quantized_all_gather_sibling_linears(mesh, pg, rank, world, device)
            _check_dynamic_tpsp_blocks(
                mesh, pg, rank, world, device, weights, norms, cos_all, sin_all, ref_fn
            )
            _check_block_lengths(
                mesh, pg, rank, world, device, weights, norms, cos_all, sin_all, ref_fn
            )
            _check_batched(mesh, pg, rank, world, device, weights, norms, cos_all, sin_all, ref_fn)
            _check_unaligned_local_seq_fallback(
                mesh, pg, rank, world, device, weights, norms, cos_all, sin_all, ref_fn
            )
            _check_coarse(mesh, pg, rank, world, device, weights, norms, cos_all, sin_all, ref_fn)
            _check_standalone(mesh, pg, rank, world, device, weights, norms, cos_all, sin_all)
            _check_bias_fp16_and_projected_gate(mesh, pg, rank, world, device, cos_all, sin_all)
            _check_direct_multichunk_and_inplace_ownership(
                pg, rank, world, device, weights, norms, cos_all, sin_all
            )
            check_dense_dynamic_tpsp_blocks(
                mesh, pg, rank, world, device, weights, norms, cos_all, sin_all
            )
            check_dense_causal_and_unaligned(
                mesh, pg, rank, world, device, weights, norms, cos_all, sin_all
            )
            check_dense_batched_and_standalone(
                mesh, pg, rank, world, device, weights, norms, cos_all, sin_all
            )
            check_dense_direct_multichunk_and_ownership(
                pg, rank, world, device, weights, norms, cos_all, sin_all
            )
            check_dense_fp16_bias_and_narrow_output(
                mesh, pg, rank, world, device, weights, norms, cos_all, sin_all
            )

            if backend == "piper_relay":
                from piper_offload import host_pin_manager  # noqa: PLC0415

                host_pin_manager.clear()
            dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.gpu
def test_distributed_tp_sp_end_to_end(tmp_path: Path) -> None:
    if torch.cuda.device_count() < 2:
        pytest.skip("requires at least 2 CUDA/ROCm GPUs")
    backend = "piper_relay" if relay_available() else "nccl" if dist.is_nccl_available() else None
    if backend is None:
        pytest.skip("requires piper_offload relay or NCCL distributed backend")
    mp.spawn(_2gpu_block_worker, args=(2, str(tmp_path / "store"), backend), nprocs=2, join=True)
