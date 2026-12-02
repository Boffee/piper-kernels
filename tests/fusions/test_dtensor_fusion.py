"""Ordinary DTensor boundaries retain the same local attention fusions."""

import copy
from datetime import timedelta
from functools import partial

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from _accelerators import exact_sm120_available
from _compile_capture import TargetCapturePass
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Partial, Replicate, Shard
from torch.nn import functional as F  # noqa: N812

from piper_kernels import compile_options

from .convrot_int8_sparse_piper.test_compile import _MeanPoolSparseProjectionAttentionOutput
from .nvfp4_sparse_piper.test_compile import _SparseProjectionAttentionOutput

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not exact_sm120_available(),
        reason="requires an SM120 CUDA device",
    ),
]

_ATTENTION_OPTIONS = {
    "convrot_int8": partial(compile_options, attention=True),
    "nvfp4": partial(compile_options, attention=True),
    "convrot_nvfp4": partial(compile_options, attention=True),
}
_ATTENTION_PROJECTIONS = ("query", "key", "value", "output")


@pytest.fixture(scope="module")
def mesh():
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("requires distributed Gloo support")
    dist.init_process_group(
        "gloo", store=dist.HashStore(), rank=0, world_size=1, timeout=timedelta(seconds=120)
    )
    try:
        yield DeviceMesh("cuda", [0])
    finally:
        dist.destroy_process_group()


def _compile_with_capture(model, options_fn):
    capture = TargetCapturePass()
    options = options_fn({"triton.cudagraphs": False, "compile_threads": 1})
    options["post_grad_custom_pre_pass"] = (*options["post_grad_custom_pre_pass"], capture)
    torch.compiler.reset()
    return torch.compile(model, fullgraph=True, options=options), capture


def _distribute_parameters(layer, mesh, placement=None):
    placement = Replicate() if placement is None else placement
    for name in ("weight", "bias"):
        value = getattr(layer, name)
        if value is not None:
            parameter_placement = placement
            if name == "bias" and placement == Shard(1):
                parameter_placement = Replicate()
            distributed = DTensor.from_local(
                value.detach(), mesh, [parameter_placement], run_check=False
            )
            setattr(layer, name, torch.nn.Parameter(distributed, requires_grad=False))


class _ProjectionBoundary(torch.nn.Module):
    def __init__(self, layer, mesh, placement=None):
        super().__init__()
        self.layer = layer
        self.mesh = mesh
        self.input_placement = Shard(-1) if placement == Shard(1) else Replicate()
        _distribute_parameters(layer, mesh, placement)

    def forward(self, value):
        distributed = DTensor.from_local(value, self.mesh, [self.input_placement], run_check=False)
        return self.layer(distributed).to_local()


def _distributed_attention(model, mesh, *, projections=_ATTENTION_PROJECTIONS, sharded=False):
    distributed = copy.deepcopy(model)
    for name in projections:
        placement = Shard(1 if name == "output" else 0) if sharded else Replicate()
        layer = _ProjectionBoundary(getattr(distributed, name), mesh, placement)
        setattr(distributed, name, layer)
    return distributed


def _assert_no_separate_linears(capture):
    assert not any(
        target.endswith(("_linear.default", "_linear_prepared.default"))
        for target in capture.target_names
    )


def _attention(format_name):
    if format_name == "convrot_int8":
        return _MeanPoolSparseProjectionAttentionOutput().eval()
    group_size = None if format_name == "nvfp4" else 64
    return _SparseProjectionAttentionOutput(
        dynamic=True, routing="mean", group_size=group_size
    ).eval()


def _assert_attention_fused(capture, format_name):
    projection_prefix = "convrot_int8" if format_name == "convrot_int8" else "nvfp4"
    assert (
        capture.target_names.count(
            f"piper_kernels.{projection_prefix}_sparse_piper_projected_query_attention_output.default"
        )
        == 1
    )
    for operation in ("project_key", "project_value"):
        assert (
            capture.target_names.count(
                f"piper_kernels.{projection_prefix}_sparse_piper_{operation}.default"
            )
            == 1
        )
    _assert_no_separate_linears(capture)


@pytest.mark.parametrize("format_name", tuple(_ATTENTION_OPTIONS))
@pytest.mark.parametrize(
    "projections",
    [
        pytest.param(("query", "key", "value"), id="qkv"),
        pytest.param(("output",), id="output"),
        pytest.param(_ATTENTION_PROJECTIONS, id="both"),
    ],
)
def test_dtensor_attention_boundaries_preserve_complete_fusion(mesh, format_name, projections):
    torch.manual_seed(112)
    model = _attention(format_name)
    distributed = _distributed_attention(model, mesh, projections=projections)
    value = torch.randn(1, 192, 256, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        local, local_capture = _compile_with_capture(model, _ATTENTION_OPTIONS[format_name])
        expected = local(value)
        _assert_attention_fused(local_capture, format_name)
        compiled, capture = _compile_with_capture(distributed, _ATTENTION_OPTIONS[format_name])
        actual = compiled(value)
    _assert_attention_fused(capture, format_name)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


class _DynamicAttention(torch.nn.Module):
    def __init__(self, attention):
        super().__init__()
        self.attention = attention

    def _norm_rope(self, projected, norm, cos, sin):
        model = self.attention
        batch, rows, _ = projected.shape
        normalized = F.rms_norm(
            projected.view(batch, rows, model.heads, model.head_dim),
            (model.head_dim,),
            norm,
            1e-5,
        )
        rotary = normalized[..., : model.rotary_dim]
        first, second = rotary.chunk(2, dim=-1)
        rotated = torch.cat((-second, first), dim=-1)
        rotary = rotary * cos.to(torch.bfloat16)[None, :, None, :]
        rotary = rotary + rotated * sin.to(torch.bfloat16)[None, :, None, :]
        return torch.cat((rotary, normalized[..., model.rotary_dim :]), dim=-1).contiguous()

    def forward(self, value, cos, sin):
        model = self.attention
        batch, rows, _ = value.shape
        query = self._norm_rope(model.query(value), model.query_norm, cos, sin)
        key = self._norm_rope(model.key(value), model.key_norm, cos, sin)
        projected_value = model.value(value).view(batch, rows, model.heads, model.head_dim)
        attention = model.sparse_attention(query, key, projected_value, sparse_key_blocks=2)
        return model.output(attention.flatten(2))


@pytest.mark.parametrize("format_name", tuple(_ATTENTION_OPTIONS))
def test_dtensor_attention_reuses_symbolic_sequence_length(mesh, format_name):
    torch.manual_seed(113)
    model = _DynamicAttention(_attention(format_name))
    distributed = _DynamicAttention(_distributed_attention(model.attention, mesh))
    inputs = []
    for rows in (192, 256):
        value = torch.randn(1, rows, 256, device="cuda", dtype=torch.bfloat16)
        angles = torch.rand(rows, 96, device="cuda")
        cos, sin = angles.cos(), angles.sin()
        torch._dynamo.mark_dynamic(value, 1)
        torch._dynamo.mark_dynamic(cos, 0)
        torch._dynamo.mark_dynamic(sin, 0)
        inputs.append((value, cos, sin))
    with torch.no_grad():
        local, local_capture = _compile_with_capture(model, _ATTENTION_OPTIONS[format_name])
        expected = [local(*values) for values in inputs]
        _assert_attention_fused(local_capture, format_name)
        compiled, capture = _compile_with_capture(distributed, _ATTENTION_OPTIONS[format_name])
        for values, reference in zip(inputs, expected, strict=True):
            actual = compiled(*values)
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    _assert_attention_fused(capture, format_name)
    assert capture.calls == 1


def _check_partial_output(local, expected, cpu_mesh):
    # Two Gloo ranks share one GPU. Only dense partial outputs are communicated,
    # after the fused local computation, and all collectives operate on CPU.
    torch.testing.assert_close(local, expected, rtol=0, atol=0)
    full_expected = expected.cpu()
    dist.all_reduce(full_expected, op=dist.ReduceOp.SUM)
    actual = DTensor.from_local(local.cpu(), cpu_mesh, [Partial()], run_check=False).full_tensor()
    torch.testing.assert_close(actual, full_expected, rtol=0, atol=0)


def _check_sharded_attention(format_name, mesh, cpu_mesh):
    model = _attention(format_name)
    # Each rank owns complete local heads; output projection consumes only
    # those heads and produces a partial result in the shared output width.
    distributed = _distributed_attention(model, mesh, sharded=True)
    # DTensor divides the replicated output bias across partial products.
    with torch.no_grad():
        model.output.bias.div_(2)
    torch.manual_seed(115)
    value = torch.randn(1, 192, 256, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        local, local_capture = _compile_with_capture(model, _ATTENTION_OPTIONS[format_name])
        expected = local(value)
        _assert_attention_fused(local_capture, format_name)
        compiled, capture = _compile_with_capture(distributed, _ATTENTION_OPTIONS[format_name])
        actual = compiled(value)
    _assert_attention_fused(capture, format_name)
    _check_partial_output(actual, expected, cpu_mesh)


def _two_rank_fusions(rank, store_path):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        store=dist.FileStore(store_path, 2),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=180),
    )
    try:
        mesh = DeviceMesh("cuda", [0, 1])
        cpu_mesh = DeviceMesh("cpu", [0, 1])
        for format_name in _ATTENTION_OPTIONS:
            torch.manual_seed(116 + rank)
            try:
                _check_sharded_attention(format_name, mesh, cpu_mesh)
            except Exception as error:
                raise AssertionError(
                    f"rank={rank}, format={format_name}, check=_check_sharded_attention: {error}"
                ) from error
    finally:
        dist.destroy_process_group()


@pytest.mark.usefixtures("large_device_memory")
def test_two_rank_local_fusions_and_partial_output_sums(tmp_path):
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("requires distributed Gloo support")
    mp.spawn(_two_rank_fusions, args=(str(tmp_path / "store"),), nprocs=2, join=True)
