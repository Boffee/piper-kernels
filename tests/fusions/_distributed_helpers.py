"""Shared fixtures, FX helpers, and model builders for distributed fusion tests."""

from __future__ import annotations

import operator
import sys
from collections.abc import Iterator
from collections.abc import Set as AbstractSet
from contextlib import contextmanager
from typing import Any

import pytest
import torch
import torch.distributed as dist
from _accelerators import ensure_convrot_int8_linear_ops, mock_triton_driver
from torch import nn
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.distributed.tensor.parallel import (
    ColwiseParallel,
    PrepareModuleInput,
    RowwiseParallel,
    parallelize_module,
)
from torch.nn import functional as F  # noqa: N812
from torch.testing._internal.distributed.fake_pg import FakeStore

from piper_kernels import (
    SparsePiperAttention,
    compile_options,
    piper_attention,
    sparse_piper_coarse_residual,
)
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention.kernels.sparse_piper.layout import ValueFormat
from piper_kernels.attention.piper_attention._quantized_dispatch import select_qk_quantization
from piper_kernels.ffn import ffn
from piper_kernels.fusions import residual_updates
from piper_kernels.fusions.convrot_int8_piper import output as dense_output
from piper_kernels.fusions.convrot_int8_sparse_piper import output as sparse_output
from piper_kernels.weights.convrot.int8 import ConvRotInt8Tensor
from piper_kernels.weights.sharding import shard_quantized_weight

ensure_convrot_int8_linear_ops()
_ = (dense_output, residual_updates, sparse_output)
_ops = torch.ops.piper_kernels
_c10d = torch.ops._c10d_functional
_aten = torch.ops.aten

DEVICE = torch.device("cuda", 0)
AUTO_FUNCTIONALIZED = torch.ops.higher_order.auto_functionalized
DENSE_RESIDUAL_ADD = _ops.convrot_int8_piper_projected_query_attention_residual_add_.default
SPARSE_RESIDUAL_ADD = _ops.convrot_int8_sparse_piper_projected_query_attention_residual_add_.default


def residual_add_op() -> torch._ops.OpOverload:
    """Resolve ``piper_kernels::residual_add_`` by running public residual-update folding."""
    if hasattr(_ops, "residual_add_"):
        return _ops.residual_add_.default
    graph = torch.fx.Graph()
    with FakeTensorMode():
        base = graph.placeholder("base")
        gate = graph.placeholder("gate")
        gate_indices = graph.placeholder("gate_indices")
        update = graph.placeholder("update")
        for node, shape, dtype in (
            (base, (1, 8, 16), torch.bfloat16),
            (gate, (3, 16), torch.bfloat16),
            (gate_indices, (8,), torch.int64),
            (update, (1, 8, 16), torch.bfloat16),
        ):
            node.meta["val"] = torch.empty(shape, device="cuda:0", dtype=dtype)
        selected = graph.call_function(_aten.index.Tensor, (gate, [gate_indices]))
        scaled = graph.call_function(_aten.mul.Tensor, (selected, update))
        total = graph.call_function(_aten.add.Tensor, (base, scaled))
        graph.call_function(_aten.copy_.default, (base, total))
        graph.output(None)
        passes = compile_options(linear=False, residual_updates=True)["post_grad_custom_pre_pass"]
        assert isinstance(passes, tuple)
        for compiler_pass in passes:
            compiler_pass(graph, is_inference=True)
    return _ops.residual_add_.default


LIVE_HIDDEN = 512
LIVE_HEADS = 4
LIVE_HEAD_DIM = 128
LIVE_ROTARY_DIM = 64
LIVE_INTERMEDIATE = 1024
LIVE_MAX_SEQ = 1024

ATTN_COLWISE = frozenset({"attn.to_q", "attn.to_k", "attn.to_v"})
ATTN_ROWWISE = frozenset({"attn.to_out.0"})


def relay_available() -> bool:
    """Return whether piper_offload relay distributed backend is importable."""
    try:
        from piper_offload.communication import register_relay_backend  # noqa: F401, PLC0415
    except ImportError:
        return False
    return True


def rel_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    """Return relative L2 norm error between ``actual`` and ``expected``."""
    denom = float(expected.float().norm().item())
    if denom == 0.0:
        return float(actual.float().norm().item())
    return float((actual.float() - expected.float()).norm().item()) / denom


def qk_quantization(device: torch.device) -> str:
    """Return the dense quantized attention Q/K scale granularity for ``device``."""
    return select_qk_quantization(AcceleratorTarget.from_device(device))


def sparse_value_format() -> ValueFormat:
    """Return the sparse attention value storage format for the active runtime."""
    if sys.platform in ("linux", "win32") and torch.version.hip is not None:
        return ValueFormat.AMD_WMMA
    return ValueFormat.TRANSPOSED


@contextmanager
def fake_distributed_group(
    rank: int = 0,
    world_size: int = 2,
) -> Iterator[dist.ProcessGroup]:
    """Initialize an isolated single-process PyTorch fake process group."""
    dist.init_process_group("fake", rank=rank, world_size=world_size, store=FakeStore())
    try:
        assert dist.group.WORLD is not None
        yield dist.group.WORLD
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.fixture
def fake_triton_device(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mock SM120 CUDA Triton compiler capabilities on CPU hosts."""
    mock_triton_driver(monkeypatch, backend="cuda", arch=120)


def run_post_grad_pass(
    graph: torch.fx.Graph,
    *,
    linear: bool = False,
    attention: bool = False,
    attention_output: bool = False,
) -> None:
    """Apply public ``compile_options`` post-grad passes to ``graph``."""
    passes = compile_options(
        linear=linear,
        attention=attention,
        attention_output=attention_output,
    )["post_grad_custom_pre_pass"]
    assert isinstance(passes, tuple)
    for compiler_pass in passes:
        compiler_pass(graph, is_inference=True)


def has_c10d_collectives(graph: torch.fx.Graph) -> bool:
    """Return whether any node in ``graph`` invokes a ``_c10d_functional`` collective."""
    for node in graph.nodes:
        if node.op == "call_function" and getattr(node.target, "namespace", None) == (
            "_c10d_functional"
        ):
            return True
    return False


def add_sequence_all_gather(
    graph: torch.fx.Graph,
    x_local: torch.fx.Node,
    *,
    batch: int,
    local_seq: int | torch.SymInt,
    full_seq_arg: torch.fx.Node | int,
    hidden: int,
    group_size: int = 2,
    group_name: str = "tp_0",
    batch_split_arg: torch.fx.Node | int | None = None,
) -> tuple[torch.fx.Node, torch.fx.Node]:
    """Emit a TP+SP sequence all-gather sequence into ``graph``."""
    x_val = x_local.meta["val"]
    wait_val = x_val.new_empty((batch * group_size, local_seq, hidden))
    full_val = x_val.new_empty((batch, local_seq * group_size, hidden))

    ag = graph.call_function(
        _c10d.all_gather_into_tensor.default,
        args=(x_local, group_size, group_name),
    )
    ag.meta["val"] = wait_val
    wait = graph.call_function(_c10d.wait_tensor.default, args=(ag,))
    wait.meta["val"] = wait_val

    if batch == 1:
        out = graph.call_function(
            _aten.reshape.default,
            args=(wait, [1, full_seq_arg, hidden]),
        )
    else:
        split_arg = batch if batch_split_arg is None else batch_split_arg
        split = graph.call_function(_aten.split.Tensor, args=(wait, split_arg))
        split.meta["val"] = [wait_val.new_empty((batch, local_seq, hidden))] * group_size
        chunks = []
        for idx in range(group_size):
            item = graph.call_function(operator.getitem, args=(split, idx))
            item.meta["val"] = wait_val.new_empty((batch, local_seq, hidden))
            chunks.append(item)
        out = graph.call_function(_aten.cat.default, args=(chunks, 1))
    out.meta["val"] = full_val
    return out, wait


def add_sequence_reduce_scatter(
    graph: torch.fx.Graph,
    full_out: torch.fx.Node,
    *,
    batch: int,
    local_seq: int | torch.SymInt,
    hidden: int,
    group_size: int = 2,
    group_name: str = "tp_0",
) -> torch.fx.Node:
    """Emit a TP+SP sequence reduce-scatter sequence into ``graph``."""
    full_val = full_out.meta["val"]
    repack_val = full_val.new_empty((batch * group_size, local_seq, hidden))
    local_val = full_val.new_empty((batch, local_seq, hidden))
    if batch == 1:
        repack = graph.call_function(
            _aten.reshape.default,
            args=(full_out, [group_size, local_seq, hidden]),
        )
    else:
        split = graph.call_function(_aten.split.Tensor, args=(full_out, local_seq, 1))
        split.meta["val"] = [local_val] * group_size
        chunks = []
        for idx in range(group_size):
            item = graph.call_function(operator.getitem, args=(split, idx))
            item.meta["val"] = local_val
            chunks.append(item)
        repack = graph.call_function(_aten.cat.default, args=(chunks, 0))
    repack.meta["val"] = repack_val
    rs = graph.call_function(
        _c10d.reduce_scatter_tensor.default,
        args=(repack, "sum", group_size, group_name),
    )
    rs.meta["val"] = local_val
    wait = graph.call_function(_c10d.wait_tensor.default, args=(rs,))
    wait.meta["val"] = local_val
    return wait


@contextmanager
def count_distributed_paths() -> Iterator[dict[str, int]]:
    """Count async peer-exchange collectives vs synchronous fallback reduce-scatters."""
    counts = {"peer_exchanges": 0, "fallback": 0}
    orig_all_gather = dist.all_gather
    orig_reduce_scatter = dist.reduce_scatter
    orig_reduce_scatter_tensor = dist.reduce_scatter_tensor

    def wrapped_all_gather(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("async_op", False):
            counts["peer_exchanges"] += 1
        return orig_all_gather(*args, **kwargs)

    def wrapped_reduce_scatter(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("async_op", False):
            counts["peer_exchanges"] += 1
        return orig_reduce_scatter(*args, **kwargs)

    def wrapped_fallback(*args: Any, **kwargs: Any) -> Any:
        counts["fallback"] += 1
        return orig_reduce_scatter_tensor(*args, **kwargs)

    dist.all_gather = wrapped_all_gather  # type: ignore[assignment]
    dist.reduce_scatter = wrapped_reduce_scatter  # type: ignore[assignment]
    dist.reduce_scatter_tensor = wrapped_fallback  # type: ignore[assignment]
    try:
        yield counts
    finally:
        dist.all_gather = orig_all_gather
        dist.reduce_scatter = orig_reduce_scatter
        dist.reduce_scatter_tensor = orig_reduce_scatter_tensor


def gather_seq(local: torch.Tensor, world: int, pg: dist.ProcessGroup) -> torch.Tensor:
    """Gather sequence-sharded ``local`` activations across ``pg``."""
    parts = [torch.empty_like(local) for _ in range(world)]
    dist.all_gather(parts, local.contiguous(), group=pg)
    return torch.cat(parts, dim=1)


class RMSNorm(nn.Module):
    """Minimal RMSNorm wrapper matching compiler fusion patterns."""

    def __init__(self, dim: int, eps: float = 1e-5, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim, dtype=dtype), requires_grad=False)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (self.weight.shape[0],), self.weight, self.eps)


class RotaryAttn(nn.Module):
    """Shared sparse or dense rotary attention module for TP+SP fusion tests."""

    def __init__(
        self,
        heads: int,
        *,
        sparse: bool = True,
        is_causal: bool = False,
        use_projected_gate: bool = False,
        bias: bool = False,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = LIVE_HEAD_DIM
        self.rotary_dim = LIVE_ROTARY_DIM
        self.sparse = sparse
        self.is_causal = is_causal
        self.to_q = nn.Linear(LIVE_HIDDEN, heads * self.head_dim, bias=bias, dtype=dtype)
        self.to_k = nn.Linear(LIVE_HIDDEN, heads * self.head_dim, bias=bias, dtype=dtype)
        self.to_v = nn.Linear(LIVE_HIDDEN, heads * self.head_dim, bias=bias, dtype=dtype)
        self.to_gate = (
            nn.Linear(LIVE_HIDDEN, heads * self.head_dim, bias=bias, dtype=dtype)
            if use_projected_gate
            else None
        )
        self.norm_q = RMSNorm(self.head_dim, dtype=dtype)
        self.norm_k = RMSNorm(self.head_dim, dtype=dtype)
        self.to_out = nn.ModuleList(
            [nn.Linear(heads * self.head_dim, LIVE_HIDDEN, bias=bias, dtype=dtype)]
        )
        if sparse:
            ratios = tuple(0.5 if idx % 2 == 0 else 1.0 for idx in range(heads))
            self.sparse_attention = SparsePiperAttention(ratios, routing="mean")

    def _norm_rope(
        self, proj: torch.Tensor, norm: RMSNorm, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        batch, seq, _ = proj.shape
        x = norm(proj.view(batch, seq, self.heads, self.head_dim))
        rotary = x[..., : self.rotary_dim]
        half1, half2 = rotary.chunk(2, dim=-1)
        rot_cat = torch.cat((-half2, half1), dim=-1)
        c_slice = cos.to(proj.dtype)[None, :, None, :]
        s_slice = sin.to(proj.dtype)[None, :, None, :]
        rotary = rotary * c_slice + rot_cat * s_slice
        return torch.cat((rotary, x[..., self.rotary_dim :]), dim=-1).contiguous()

    def forward(
        self,
        hidden: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        block_lengths: torch.Tensor | None = None,
        coarse_gate: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch, seq, _ = hidden.shape
        cos_seq = cos[:seq]
        sin_seq = sin[:seq]
        q = self._norm_rope(self.to_q(hidden), self.norm_q, cos_seq, sin_seq)
        k = self._norm_rope(self.to_k(hidden), self.norm_k, cos_seq, sin_seq)
        v = self.to_v(hidden).view(batch, seq, self.heads, self.head_dim)
        if not self.sparse:
            attn = piper_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                is_causal=self.is_causal,
            ).transpose(1, 2)
            return self.to_out[0](attn.reshape(batch, seq, self.heads * self.head_dim))

        attn = self.sparse_attention(
            q,
            k,
            v,
            sparse_key_blocks=2,
            block_lengths=block_lengths,
        )
        active_gate = (
            self.to_gate(hidden).view(batch, seq, self.heads, self.head_dim)
            if self.to_gate is not None
            else coarse_gate
        )
        if active_gate is not None:
            attn = attn + sparse_piper_coarse_residual(
                q,
                k,
                v,
                active_gate,
                routing="mean",
                coarse_key_blocks=2,
                coarse_scale=0.125,
                block_lengths=block_lengths,
            )
        return self.to_out[0](attn.reshape(batch, seq, self.heads * self.head_dim))


class SwiGLUFFN(nn.Module):
    """Minimal fused-gate_up SwiGLU MLP using direct ``piper_kernels.ffn``."""

    def __init__(self) -> None:
        super().__init__()
        self.gate_up_proj = nn.Linear(
            LIVE_HIDDEN, 2 * LIVE_INTERMEDIATE, bias=False, dtype=torch.bfloat16
        )
        self.down_proj = nn.Linear(LIVE_INTERMEDIATE, LIVE_HIDDEN, bias=False, dtype=torch.bfloat16)

    def forward(
        self,
        hidden: torch.Tensor,
        *,
        residual: torch.Tensor | None = None,
        residual_gate: torch.Tensor | None = None,
        residual_gate_indices: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return ffn(
            hidden,
            self.gate_up_proj.weight,
            self.down_proj.weight,
            residual=residual,
            residual_gate=residual_gate,
            residual_gate_indices=residual_gate_indices,
            out=out,
        )


class LiveBlock(nn.Module):
    """Residual sparse or dense transformer block for TP+SP execution tests."""

    def __init__(self, heads: int, *, sparse: bool = True, is_causal: bool = False) -> None:
        super().__init__()
        self.sparse = sparse
        self.attn = RotaryAttn(heads, sparse=sparse, is_causal=is_causal)
        self.ff = SwiGLUFFN()
        self.attn_gates = nn.Parameter(
            torch.full((4, LIVE_HIDDEN), 0.5, dtype=torch.bfloat16), requires_grad=False
        )
        self.ffn_gates = nn.Parameter(
            torch.full((4, LIVE_HIDDEN), 0.5, dtype=torch.bfloat16), requires_grad=False
        )

    def forward(
        self,
        hidden: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        gate_indices: torch.Tensor,
        block_lengths: torch.Tensor | None = None,
        coarse_gate: torch.Tensor | None = None,
    ) -> torch.Tensor:
        attn_out = (
            self.attn(hidden, cos, sin, block_lengths, coarse_gate)
            if self.sparse
            else self.attn(hidden, cos, sin)
        )
        hidden.copy_(hidden + self.attn_gates[gate_indices] * attn_out)
        if hidden.shape[0] == 1:
            return self.ff(
                hidden,
                residual=hidden,
                residual_gate=self.ffn_gates,
                residual_gate_indices=gate_indices,
                out=hidden,
            )
        return hidden.copy_(hidden + self.ffn_gates[gate_indices] * self.ff(hidden))


def quantize_module_linears(
    module: nn.Module,
    weights: dict[str, torch.Tensor],
    norms: dict[str, torch.Tensor],
    *,
    biases: dict[str, torch.Tensor] | None = None,
    mesh: DeviceMesh | None = None,
    rank: int = 0,
    world: int = 1,
    device: torch.device,
    colwise_names: AbstractSet[str] = frozenset(),
    rowwise_names: AbstractSet[str] = frozenset(),
) -> None:
    """Encode linear weights with ``ConvRotInt8Tensor`` and optionally shard over ``mesh``."""
    for name, raw in weights.items():
        quant_full = ConvRotInt8Tensor.from_hp(raw.to(device), group_size=64)
        sub = module.get_submodule(name)
        assert isinstance(sub, nn.Linear)
        if mesh is not None and name in colwise_names:
            length = raw.shape[0] // world
            sharded = shard_quantized_weight(quant_full, dim=0, start=rank * length, length=length)
            param: torch.Tensor = DTensor.from_local(sharded, mesh, [Shard(0)], run_check=False)
        elif mesh is not None and name in rowwise_names:
            length = raw.shape[1] // world
            sharded = shard_quantized_weight(quant_full, dim=1, start=rank * length, length=length)
            param = DTensor.from_local(sharded, mesh, [Shard(1)], run_check=False)
        else:
            param = quant_full
        sub.weight = nn.Parameter(param, requires_grad=False)

        if biases is not None and name in biases:
            raw_bias = biases[name].to(device)
            if mesh is not None and name in colwise_names:
                length = raw_bias.shape[0] // world
                local_bias = raw_bias.narrow(0, rank * length, length).contiguous()
                bias_param: torch.Tensor = DTensor.from_local(
                    local_bias, mesh, [Shard(0)], run_check=False
                )
            elif mesh is not None and name in rowwise_names:
                bias_param = DTensor.from_local(raw_bias, mesh, [Replicate()], run_check=False)
            else:
                bias_param = raw_bias
            sub.bias = nn.Parameter(bias_param, requires_grad=False)

    for name, norm_w in norms.items():
        sub = module.get_submodule(name)
        assert hasattr(sub, "weight")
        sub.weight = nn.Parameter(norm_w.to(device), requires_grad=False)


def parallelize_attention_module(
    module: nn.Module,
    mesh: DeviceMesh,
    *,
    sparse: bool = True,
    include_gate: bool = False,
) -> None:
    """Shard ``module.attn`` across ``mesh`` with TP+SP input/output placements."""
    layouts: tuple[Any, ...] = (
        (Shard(1), None, None, None, None) if sparse else (Shard(1), None, None)
    )
    desired: tuple[Any, ...] = (
        (Replicate(), None, None, None, None) if sparse else (Replicate(), None, None)
    )
    plan: dict[str, Any] = {
        "attn": PrepareModuleInput(
            input_layouts=layouts,
            desired_input_layouts=desired,
            use_local_output=True,
        ),
        "attn.to_q": ColwiseParallel(),
        "attn.to_k": ColwiseParallel(),
        "attn.to_v": ColwiseParallel(),
        "attn.to_out.0": RowwiseParallel(output_layouts=Shard(1), use_local_output=True),
    }
    if include_gate:
        plan["attn.to_gate"] = ColwiseParallel()
    parallelize_module(module, mesh, plan, src_data_rank=None)


def prepare_sharded_attn_weights(
    rank: int,
    world: int,
    device: torch.device,
    weights: dict[str, torch.Tensor],
) -> tuple[
    tuple[ConvRotInt8Tensor, ConvRotInt8Tensor, ConvRotInt8Tensor, ConvRotInt8Tensor],
    tuple[ConvRotInt8Tensor, ConvRotInt8Tensor, ConvRotInt8Tensor, ConvRotInt8Tensor],
]:
    """Return full and per-rank sharded Q/K/V/O quantized attention weights."""
    head_len = (LIVE_HEADS // world) * LIVE_HEAD_DIM
    full = (
        ConvRotInt8Tensor.from_hp(weights["attn.to_q"].to(device), group_size=64),
        ConvRotInt8Tensor.from_hp(weights["attn.to_k"].to(device), group_size=64),
        ConvRotInt8Tensor.from_hp(weights["attn.to_v"].to(device), group_size=64),
        ConvRotInt8Tensor.from_hp(weights["attn.to_out.0"].to(device), group_size=64),
    )
    local = (
        shard_quantized_weight(full[0], dim=0, start=rank * head_len, length=head_len),
        shard_quantized_weight(full[1], dim=0, start=rank * head_len, length=head_len),
        shard_quantized_weight(full[2], dim=0, start=rank * head_len, length=head_len),
        shard_quantized_weight(full[3], dim=1, start=rank * head_len, length=head_len),
    )
    return full, local
