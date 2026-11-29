"""Sparse fusion owns tensor contracts; selected operations own execution."""

import importlib.abc
import importlib.util
import operator
import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch
import triton
from _accelerators import (
    ensure_convrot_int8_linear_ops,
    ensure_nvfp4_linear_ops,
    forbid_device_probes,
    forbid_triton_driver,
    mock_cuda_target,
    mock_rocm_target,
    rocm_fences_only_lds,
)
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.node import map_arg
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.experimental.gluon._runtime import GluonASTSource

from piper_kernels import SparsePiperAttention, compile_options
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention.kernels.sparse_piper.layout import ValueFormat
from piper_kernels.attention.sparse_piper_attention._contracts import _SparsePiperRatioProfile
from piper_kernels.fusions.attention import _sparse_output as output_common
from piper_kernels.fusions.convrot_int8_projection._plan import resolve_row_block_launches
from piper_kernels.fusions.convrot_int8_sparse_piper import (
    _backend,
    _compile,
    key,
    output,
    query,
    value,
)
from piper_kernels.fusions.convrot_int8_sparse_piper import triton as shared_triton
from piper_kernels.fusions.convrot_int8_sparse_piper._amd import gluon as amd
from piper_kernels.fusions.nvfp4_sparse_piper import output as nvfp4_output

_ = (key, nvfp4_output, output, query, value)
_MEAN_ROUTING = 1
_MINMAX_ROUTING = 0
_DEFAULT_PROFILE = SparsePiperAttention((0.5, 1.0))._ratio_profile


def _apply_attention_passes(graph: torch.fx.Graph) -> list[object]:
    passes = compile_options(linear=False, ffn=False, attention=True)["post_grad_custom_pre_pass"]
    assert isinstance(passes, tuple)
    for compiler_pass in passes:
        compiler_pass(graph, is_inference=True)
    return [node.target for node in graph.nodes if node.op == "call_function"]


def _mock_target(
    monkeypatch,
    backend: str,
    arch: tuple[int, int] | str | None,
    *,
    platform: str = "linux",
) -> None:
    monkeypatch.setattr(sys, "platform", platform)
    if backend == "cuda":
        assert isinstance(arch, tuple)
        mock_cuda_target(monkeypatch, arch)
    elif backend == "hip":
        assert isinstance(arch, str)
        mock_rocm_target(monkeypatch, arch)


def _fx_call(graph: torch.fx.Graph, target, *args, **kwargs) -> torch.fx.Node:
    node = graph.call_function(target, args=args, kwargs=kwargs or None)
    val_args = map_arg(args, lambda value_node: value_node.meta["val"])
    val_kwargs = map_arg(kwargs, lambda value_node: value_node.meta["val"])
    node.meta["val"] = target(*val_args, **val_kwargs)
    return node


def _fx_placeholder(graph: torch.fx.Graph, name: str, shape, dtype, device: str) -> torch.fx.Node:
    node = graph.placeholder(name)
    node.meta["val"] = torch.empty(shape, dtype=dtype, device=device)
    return node


def _normalized_rope_fx(
    graph: torch.fx.Graph,
    projected: torch.fx.Node,
    norm: torch.fx.Node,
    cos: torch.fx.Node,
    sin: torch.fx.Node,
    *,
    sequence: int,
    heads: int,
    head_dim: int,
) -> torch.fx.Node:
    rotary_dim = head_dim * 3 // 4
    half_rotary = rotary_dim // 2
    reshaped = _fx_call(
        graph, torch.ops.aten.reshape.default, projected, (1, sequence, heads, head_dim)
    )
    promoted = _fx_call(
        graph, torch.ops.prims.convert_element_type.default, reshaped, torch.float32
    )
    squared = _fx_call(graph, torch.ops.aten.pow.Tensor_Scalar, promoted, 2)
    mean = _fx_call(graph, torch.ops.aten.mean.dim, squared, [3], True)
    variance = _fx_call(graph, torch.ops.aten.add.Scalar, mean, 1e-5)
    inverse_rms = _fx_call(graph, torch.ops.aten.rsqrt.default, variance)
    normalized = _fx_call(graph, torch.ops.aten.mul.Tensor, promoted, inverse_rms)
    scaled = _fx_call(graph, torch.ops.aten.mul.Tensor, normalized, norm)
    rounded = _fx_call(graph, torch.ops.prims.convert_element_type.default, scaled, torch.bfloat16)
    rotary = _fx_call(graph, torch.ops.aten.slice.Tensor, rounded, 3, 0, rotary_dim)
    split = _fx_call(graph, torch.ops.aten.split.Tensor, rotary, half_rotary, -1)
    first = _fx_call(graph, operator.getitem, split, 0)
    second = _fx_call(graph, operator.getitem, split, 1)

    def _table(table: torch.fx.Node) -> torch.fx.Node:
        bf16 = _fx_call(graph, torch.ops.prims.convert_element_type.default, table, torch.bfloat16)
        return _fx_call(
            graph,
            torch.ops.aten.unsqueeze.default,
            _fx_call(graph, torch.ops.aten.unsqueeze.default, bf16, 0),
            2,
        )

    direct = _fx_call(graph, torch.ops.aten.mul.Tensor, rotary, _table(cos))
    rotated = _fx_call(
        graph,
        torch.ops.aten.cat.default,
        [_fx_call(graph, torch.ops.aten.neg.default, second), first],
        -1,
    )
    rotated = _fx_call(graph, torch.ops.aten.mul.Tensor, rotated, _table(sin))
    rotary_out = _fx_call(graph, torch.ops.aten.add.Tensor, direct, rotated)
    tail = _fx_call(
        graph, torch.ops.aten.slice.Tensor, rounded, 3, rotary_dim, torch.iinfo(torch.int64).max
    )
    return _fx_call(graph, torch.ops.aten.cat.default, [rotary_out, tail], -1)


def _sparse_projection_graph(
    *,
    device: str = "cuda:0",
    head_dim: int = 128,
    input_features: int = 256,
    sequence: int = 128,
    heads: int = 2,
    group_size: int | None = None,
) -> torch.fx.Graph:
    ensure_convrot_int8_linear_ops()
    resolved_group_size = input_features if group_size is None else group_size
    rotary_dim = head_dim * 3 // 4
    graph = torch.fx.Graph()
    with FakeTensorMode():
        hidden = _fx_placeholder(
            graph, "hidden", (1, sequence, input_features), torch.bfloat16, device
        )
        projected = []
        for kind in ("q", "k", "v"):
            weight = _fx_placeholder(
                graph, f"{kind}_weight", (heads * head_dim, input_features), torch.int8, device
            )
            scale = _fx_placeholder(
                graph, f"{kind}_scale", (heads * head_dim, 1), torch.float32, device
            )
            node = graph.call_function(
                torch.ops.piper_kernels.convrot_int8_linear.default,
                (hidden, weight, scale, None, resolved_group_size, None, None),
            )
            node.meta["val"] = torch.empty(
                (1, sequence, heads * head_dim), dtype=torch.bfloat16, device=device
            )
            projected.append(node)
        q_norm = _fx_placeholder(graph, "q_norm", (head_dim,), torch.bfloat16, device)
        k_norm = _fx_placeholder(graph, "k_norm", (head_dim,), torch.bfloat16, device)
        cos = _fx_placeholder(graph, "cos", (sequence, rotary_dim), torch.float32, device)
        sin = _fx_placeholder(graph, "sin", (sequence, rotary_dim), torch.float32, device)
        query_rope = _normalized_rope_fx(
            graph, projected[0], q_norm, cos, sin, sequence=sequence, heads=heads, head_dim=head_dim
        )
        key_rope = _normalized_rope_fx(
            graph, projected[1], k_norm, cos, sin, sequence=sequence, heads=heads, head_dim=head_dim
        )
        value_view = _fx_call(
            graph, torch.ops.aten.reshape.default, projected[2], (1, sequence, heads, head_dim)
        )
        profile = graph.placeholder("ratio_profile")
        profile.meta["val"] = _DEFAULT_PROFILE
        attention = graph.call_function(
            torch.ops.piper_kernels.sparse_piper_attention.default,
            args=(query_rope, key_rope, value_view, profile, 2, head_dim**-0.5, _MINMAX_ROUTING),
        )
        attention.meta["val"] = torch.empty(
            (1, sequence, heads, head_dim), dtype=torch.bfloat16, device=device
        )
        graph.output(attention)
    return graph


def _sparse_output_graph(
    *,
    device: str = "cuda:0",
    group_size: int = 16,
    bad_bias: bool = False,
    head_dim: int = 128,
    use_nvfp4_linear: bool = False,
    nvfp4_dynamic: bool = False,
) -> torch.fx.Graph:
    ensure_convrot_int8_linear_ops()
    if use_nvfp4_linear:
        ensure_nvfp4_linear_ops()
    graph = torch.fx.Graph()
    with FakeTensorMode():
        operand_specs = (
            ("query", (1, 2, 128, head_dim), torch.int8),
            ("query_scale", (1, 2, 4), torch.float32),
            ("query_summary", (1, 2, 2, head_dim), torch.float32),
            ("key", (1, 2, 128, head_dim), torch.int8),
            ("key_scale", (1, 2, 2), torch.float32),
            ("key_center", (1, 2, 2, 2, head_dim), torch.int8),
            ("key_center_scale", (1, 2, 2, 2), torch.float32),
            ("key_summary", (1, 2, 2, head_dim), torch.float32),
            ("key_aux", (1, 2, 2, head_dim), torch.float32),
            ("value", (1, 2, head_dim, 128), torch.int8),
            ("value_scale_multiplier", (1, 2, 2, 1), torch.float32),
            ("value_mean", (1, 2, 2, head_dim), torch.bfloat16),
        )
        operands = [_fx_placeholder(graph, n, s, d, device) for n, s, d in operand_specs]
        profile = graph.placeholder("ratio_profile")
        profile.meta["val"] = _DEFAULT_PROFILE
        attention = graph.call_function(
            torch.ops.piper_kernels.sparse_piper_attention_from_quantized.default,
            args=(*operands, profile, 2, 128, _MINMAX_ROUTING),
        )
        attention.meta["val"] = torch.empty(
            (1, 128, 2, head_dim), dtype=torch.bfloat16, device=device
        )
        width = 2 * head_dim
        reshaped = graph.call_function(
            torch.ops.aten.reshape.default, args=(attention, (1, 128, width))
        )
        reshaped.meta["val"] = torch.empty((1, 128, width), dtype=torch.bfloat16, device=device)
        if use_nvfp4_linear:
            wq = _fx_placeholder(graph, "weight_qdata", (384, width // 2), torch.uint8, device)
            ws = _fx_placeholder(graph, "weight_scale", (96, 64), torch.float8_e4m3fn, device)
            wgs = _fx_placeholder(graph, "weight_global_scale", (), torch.float32, device)
            act_scale = (
                None
                if nvfp4_dynamic
                else _fx_placeholder(graph, "act_scale", (), torch.float32, device)
            )
            projected = graph.call_function(
                torch.ops.piper_kernels.nvfp4_linear.default,
                (reshaped, wq, ws, wgs, act_scale, None, nvfp4_dynamic, False),
            )
        else:
            weight = _fx_placeholder(graph, "weight", (384, width), torch.int8, device)
            scale = _fx_placeholder(graph, "scale", (384, 1), torch.float32, device)
            bias = (
                _fx_placeholder(graph, "bias", (383,), torch.float32, device) if bad_bias else None
            )
            projected = graph.call_function(
                torch.ops.piper_kernels.convrot_int8_linear.default,
                (reshaped, weight, scale, bias, group_size),
            )
        projected.meta["val"] = torch.empty((1, 128, 384), dtype=torch.bfloat16, device=device)
        graph.output(projected)
    return graph


def _operands(sequence=193, heads=3, head_dim=128, input_features=272, device="cuda:1"):
    return (
        torch.empty((2, sequence, input_features), device=device, dtype=torch.int8),
        torch.empty((2, sequence), device=device),
        torch.empty((heads * head_dim, input_features), device=device, dtype=torch.int8),
        torch.empty((heads * head_dim, 1), device=device),
        torch.empty(head_dim, device=device, dtype=torch.bfloat16),
        torch.empty((sequence, head_dim * 3 // 4), device=device),
        torch.empty((sequence, head_dim * 3 // 4), device=device),
    )


def _call(
    operation,
    operands,
    routing=_MINMAX_ROUTING,
    *,
    bias=None,
    value_format=ValueFormat.TRANSPOSED,
):
    head_dim = operands[4].shape[0]
    if operation == "query":
        return torch.ops.piper_kernels.convrot_int8_sparse_piper_project_query.default(
            *operands, 1e-6, head_dim**-0.5, routing, None, head_dim=head_dim, bias=bias
        )
    if operation == "key":
        return torch.ops.piper_kernels.convrot_int8_sparse_piper_project_key.default(
            *operands, 1e-6, routing, None, head_dim=head_dim, bias=bias
        )
    qdata, scale, weight, weight_scale, *_ = operands
    return torch.ops.piper_kernels.convrot_int8_sparse_piper_project_value.default(
        qdata,
        scale,
        weight,
        weight_scale,
        None,
        head_dim=head_dim,
        bias=bias,
        value_format=int(value_format),
    )


@pytest.mark.parametrize(
    ("backend", "arch", "expected_target"),
    [
        ("cuda", (12, 0), True),
        ("cuda", (12, 1), False),
        ("cuda", (8, 9), True),
        ("cuda", (8, 6), True),
        ("cuda", (8, 0), True),
        ("cuda", (9, 0), False),
        ("hip", "gfx1201", True),
        ("hip", "gfx1200", True),
        ("hip", "gfx1100", False),
        ("cpu", None, False),
    ],
)
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("platform", ["linux", "win32", "darwin"])
def test_projection_selection_uses_operand_target_and_keeps_support_closed(
    monkeypatch, backend, arch, expected_target, head_dim, platform
):
    _mock_target(monkeypatch, backend, arch, platform=platform)
    supported = expected_target and (backend != "hip" or platform in ("linux", "win32"))
    graph = _sparse_projection_graph(
        device="cpu" if backend == "cpu" else "cuda:0",
        head_dim=head_dim,
    )
    targets = _apply_attention_passes(graph)
    ops = torch.ops.piper_kernels
    assert (ops.convrot_int8_sparse_piper_project_query.default in targets) is supported
    assert (ops.convrot_int8_sparse_piper_project_key.default in targets) is supported
    assert (ops.convrot_int8_sparse_piper_project_value.default in targets) is supported
    assert (ops.sparse_piper_attention_from_quantized.default in targets) is supported


@pytest.mark.parametrize("is_hip", [False, True])
def test_selectors_resolve_operand_device_not_current_device(monkeypatch, is_hip):
    device = torch.device("cuda:1")
    monkeypatch.setattr(
        torch.cuda, "current_device", Mock(side_effect=AssertionError("current GPU"))
    )
    if is_hip:
        monkeypatch.setattr(sys, "platform", "linux")
        monkeypatch.setattr(torch.version, "hip", "7.0")
        probe = Mock(return_value=SimpleNamespace(gcnArchName="gfx1201"))
        monkeypatch.setattr(torch.cuda, "get_device_properties", probe)
    else:
        monkeypatch.setattr(torch.version, "hip", None)
        probe = Mock(return_value=(12, 0))
        monkeypatch.setattr(torch.cuda, "get_device_capability", probe)

    projection_targets = _apply_attention_passes(_sparse_projection_graph(device="cuda:1"))
    output_targets = _apply_attention_passes(_sparse_output_graph(device="cuda:1"))
    ops = torch.ops.piper_kernels
    assert ops.convrot_int8_sparse_piper_project_query.default in projection_targets
    assert ops.convrot_int8_sparse_piper_attention_output.default in output_targets
    assert probe.call_count >= 2
    assert all(call.args == (device,) for call in probe.call_args_list)


class _MissingModuleFinder(importlib.abc.MetaPathFinder):
    def __init__(self, blocked_name: str, error: ModuleNotFoundError) -> None:
        self._blocked_name = blocked_name
        self._error = error

    def find_spec(self, fullname, path=None, target=None):
        if fullname == self._blocked_name:
            raise self._error


@pytest.mark.parametrize("missing", ["triton", "triton.language.extra.cuda", "triton_extra", None])
@pytest.mark.parametrize("vendor", ["_nvidia", "_amd"])
def test_projection_import_only_tolerates_absent_top_level_triton(monkeypatch, missing, vendor):
    package = "piper_kernels.fusions.convrot_int8_sparse_piper"
    fullname = f"{package}.{vendor}.gluon"
    error = ModuleNotFoundError("missing dependency", name=missing)
    vendor_pkg = sys.modules.get(f"{package}.{vendor}")
    if vendor_pkg is not None:
        monkeypatch.delitem(vendor_pkg.__dict__, "gluon", raising=False)
    monkeypatch.delitem(sys.modules, fullname, raising=False)
    monkeypatch.setattr(sys, "meta_path", [_MissingModuleFinder(fullname, error), *sys.meta_path])
    spec = importlib.util.spec_from_file_location(_backend.__name__, _backend.__file__)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    if missing == "triton":
        spec.loader.exec_module(module)
        assert getattr(module, f"{vendor}_projection") is None
    else:
        with pytest.raises(ModuleNotFoundError) as caught:
            spec.loader.exec_module(module)
        assert caught.value is error


@pytest.mark.parametrize("operation", ["query", "key", "value"])
@pytest.mark.parametrize("routing", [_MINMAX_ROUTING, _MEAN_ROUTING])
def test_projection_facades_forward_shared_buffers_without_execution_plans(
    monkeypatch, operation, routing
):
    execute = Mock()
    backend = SimpleNamespace(**{f"project_{operation}": execute})
    select = Mock(return_value=backend)
    monkeypatch.setattr(_backend, "require_projection_backend", select)
    monkeypatch.setattr(
        torch.cuda, "get_device_capability", Mock(side_effect=AssertionError("direct target probe"))
    )
    with FakeTensorMode():
        operands = _operands()
        result = _call_impl(operation, operands, routing=routing)
    select.assert_called_once_with(operands[0], head_dim=128)
    execute.assert_called_once()
    assert execute.call_args.args[0] is operands[0]
    assert all(
        left is right for left, right in zip(result, execute.call_args.kwargs["out"], strict=True)
    )
    assert result[0].dtype is torch.int8
    assert (
        set(execute.call_args.kwargs)
        == {
            "query": {"out", "chunk_start", "chunk_rows", "bias"},
            "key": {"out", "bias"},
            "value": {"out", "bias", "value_format"},
        }[operation]
    )
    if operation == "query":
        assert all(tensor.dtype is torch.float32 for tensor in result[1:])
        assert result[0].shape == (2, 3, 192, 128)
        assert result[1].shape == (2, 3, 6)
        assert result[2].shape == (2, 3, 3, 128)
        assert execute.call_args.kwargs["chunk_start"] == 64
        assert execute.call_args.kwargs["chunk_rows"] == 129
    elif operation == "key":
        assert [tensor.dtype for tensor in result] == [
            torch.int8,
            torch.float32,
            torch.int8,
            torch.float32,
            torch.float32,
            torch.float32,
        ]
        assert result[0].shape == (2, 3, 256, 128)
        assert result[2].shape == (2, 3, 4, 2, 128)
        assert result[3].shape == (2, 3, 4, 2)
        assert result[4].shape == (2, 3, 4, 128)
        assert result[5].shape == (2, 3, 0 if routing == _MEAN_ROUTING else 4, 128)
    else:
        assert [tensor.dtype for tensor in result] == [torch.int8, torch.float32, torch.bfloat16]
        assert result[0].shape == (2, 3, 128, 256)
        assert result[2].shape == (2, 3, 4, 128)


@pytest.mark.parametrize("operation", ["query", "key", "value"])
@pytest.mark.parametrize("head_dim", [64, 128])
def test_unvalidated_projection_rejects_before_output_allocation(monkeypatch, operation, head_dim):
    operands = _operands(head_dim=head_dim, device="cpu")
    monkeypatch.setattr(torch, "empty", Mock(side_effect=AssertionError("allocated outputs")))
    with pytest.raises(ValueError, match="sparse projections are unavailable"):
        _call(operation, operands)


@pytest.mark.parametrize(
    ("rows", "overrides", "error"),
    [
        (63, {}, "at least 64 sequence rows"),
        (64, {"routing_mode": -1}, "routing mode"),
        (64, {"softmax_scale": 0.0}, "softmax scale"),
        (64, {"block_lengths": torch.empty(2, dtype=torch.int32)}, "block lengths"),
    ],
)
def test_standalone_query_rejects_invalid_metadata_before_dispatch(rows, overrides, error):
    options = {"norm_epsilon": 1e-6, "softmax_scale": 128**-0.5, "routing_mode": _MINMAX_ROUTING}
    with pytest.raises(ValueError, match=error):
        torch.ops.piper_kernels.convrot_int8_sparse_piper_project_query.default(
            *_operands(sequence=rows, device="cpu"), **(options | overrides)
        )


@pytest.mark.parametrize("missing", [None, "attention", "linear"])
@pytest.mark.parametrize(
    "target",
    [
        AcceleratorTarget("cuda", "sm120"),
        AcceleratorTarget("cuda", "sm89"),
        AcceleratorTarget("hip", "gfx1200"),
        AcceleratorTarget("hip", "gfx1201"),
    ],
)
@pytest.mark.parametrize("platform", ["linux", "win32"])
def test_output_support_is_independent_of_qkv_projection_support(
    monkeypatch, missing, target, platform
):
    monkeypatch.setattr(sys, "platform", platform)
    attention = Mock(return_value=None if missing == "attention" else object())
    linear = Mock(return_value=None if missing == "linear" else object())
    monkeypatch.setattr(_backend.attention_backend, "select_attention_backend", attention)
    monkeypatch.setattr(_backend.linear_backend, "select_linear_backend", linear)
    operand = torch.empty(1)
    assert _backend.select_output_backend(operand, target=target) is (
        linear.return_value if missing is None else None
    )
    attention.assert_called_once_with(operand, target=target)
    if missing == "attention":
        linear.assert_not_called()
    else:
        linear.assert_called_once_with(operand, target=target)


@pytest.mark.parametrize(
    ("platform", "target"),
    [
        ("linux", AcceleratorTarget("hip", "gfx1100")),
        ("linux", AcceleratorTarget("cuda", "sm121")),
        ("linux", AcceleratorTarget("cuda", "sm90")),
        ("win32", AcceleratorTarget("cuda", "sm90")),
        ("linux", AcceleratorTarget("cpu")),
        ("win32", AcceleratorTarget("hip", "gfx1100")),
        ("win32", AcceleratorTarget("cpu")),
        ("darwin", AcceleratorTarget("hip", "gfx1200")),
        ("darwin", AcceleratorTarget("hip", "gfx1201")),
    ],
)
def test_unvalidated_output_integration_is_rejected(monkeypatch, platform, target):
    monkeypatch.setattr(sys, "platform", platform)
    forbid_device_probes(monkeypatch, "resolved unsupported device")
    assert _backend.select_output_backend(torch.empty(1), target=target) is None


def _run_output_fusion(projected_query, operands, storage, *, query_chunk_rows=128, direct=False):
    ops = torch.ops.piper_kernels
    arguments = (
        storage,
        storage,
        storage,
        storage,
        storage,
        storage,
        storage,
        storage,
        storage,
        _DEFAULT_PROFILE,
        4,
        193,
        _MINMAX_ROUTING,
        storage,
        storage,
        None,
        16,
        query_chunk_rows,
    )
    if direct:
        if not projected_query:
            return output._attention_output_op._init_fn(storage, storage, storage, *arguments)
        return output._projected_query_attention_output_op._init_fn(
            *operands, 1e-6, 128**-0.5, *arguments
        )
    if not projected_query:
        return ops.convrot_int8_sparse_piper_attention_output.default(
            storage, storage, storage, *arguments
        )
    return ops.convrot_int8_sparse_piper_projected_query_attention_output.default(
        *operands, 1e-6, 128**-0.5, *arguments
    )


@pytest.mark.parametrize(
    ("projected_query", "missing"),
    [(False, "output"), (True, "output"), (True, "projection")],
)
def test_output_fusion_rejects_before_attention_preparation_or_allocation(
    monkeypatch, projected_query, missing
):
    if projected_query and missing == "output":
        mock_cuda_target(monkeypatch, (12, 0))
        monkeypatch.setattr(
            torch.cuda,
            "get_device_capability",
            lambda dev=None: (12, 0) if dev is None or torch.device(dev).index == 0 else (9, 0),
        )
        operand_device = "cuda:0"
    else:
        mock_cuda_target(monkeypatch, (9, 0))
        operand_device = "cuda:1"
    with FakeTensorMode():
        operands = _operands(device=operand_device)
        storage = torch.empty((2, 3, 256, 128), device="cuda:1", dtype=torch.int8)
        allocate = Mock(side_effect=AssertionError("allocated unsupported workspace"))
        monkeypatch.setattr(torch, "empty", allocate)
        message = (
            "sparse projections are unavailable"
            if missing == "projection"
            else "sparse output fusion is unavailable"
        )
        with (
            forbid_triton_driver("prepared unsupported attention"),
            pytest.raises(ValueError, match=message),
        ):
            _run_output_fusion(projected_query, operands, storage, direct=True)
    allocate.assert_not_called()


@pytest.mark.parametrize("projected_query", [False, True])
def test_output_fusion_selects_once_before_preparation_and_reuses_backend(
    monkeypatch, projected_query
):
    events = []
    projection = SimpleNamespace(project_query=Mock())
    linear = object()
    select_projection = Mock(
        side_effect=lambda operand, **kwargs: events.append("projection") or projection
    )
    select_output = Mock(side_effect=lambda operand: events.append("output") or linear)
    monkeypatch.setattr(_backend, "require_projection_backend", select_projection)
    monkeypatch.setattr(_backend, "require_output_backend", select_output)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        Mock(side_effect=AssertionError("direct target probe")),
    )
    prepare = Mock(
        side_effect=lambda *args, **kwargs: (
            events.append("prepare") or SimpleNamespace(sequence_length=193)
        )
    )
    monkeypatch.setattr(output_common, "prepare_attention", prepare)
    monkeypatch.setattr(output_common, "prepare_attention_context", prepare)
    projector = Mock(return_value=(384, Mock(), ()))
    monkeypatch.setattr(output, "_prepare_output_chunk_projector", projector)
    result = object()

    def run(*args, **kwargs):
        if projected_query:
            project_query = args[3]
            project_query(0, 128)
            project_query(128, 65)
            with pytest.raises(ValueError, match="aligned sequence window"):
                project_query(128, 66)
        return result

    monkeypatch.setattr(output_common, "run_chunked_attention_output", run)
    monkeypatch.setattr(output_common, "run_chunked_projected_query_attention_output", run)
    with FakeTensorMode():
        operands = _operands()
        storage = torch.empty((2, 3, 256, 128), device="cuda:1", dtype=torch.int8)
        assert _run_output_fusion(projected_query, operands, storage, direct=True) is result
    assert events == (
        ["projection", "output", "prepare"] if projected_query else ["output", "prepare"]
    )
    select_output.assert_called_once_with(storage)
    assert projector.call_args.kwargs["backend"] is linear
    if projected_query:
        select_projection.assert_called_once_with(operands[0], head_dim=128)
        assert projection.project_query.call_count == 2
        assert [call.kwargs["chunk_start"] for call in projection.project_query.call_args_list] == [
            0,
            128,
        ]
        assert [call.kwargs["chunk_rows"] for call in projection.project_query.call_args_list] == [
            128,
            65,
        ]
    else:
        select_projection.assert_not_called()


@pytest.mark.parametrize(
    ("chunk_start", "chunk_rows"),
    [
        (-64, 64),
        (1, 64),
        (True, 64),
        (0, 0),
        (0, True),
        (128, 66),
    ],
)
def test_query_projection_range_validation_rejects_invalid_windows(
    monkeypatch, chunk_start, chunk_rows
):
    mock_cuda_target(monkeypatch, (12, 0))
    with FakeTensorMode():
        operands = _operands(sequence=193, device="cuda:0")
        allocate = Mock(side_effect=AssertionError("allocated storage for invalid window"))
        monkeypatch.setattr(torch, "empty", allocate)
        with (
            forbid_triton_driver("compiled projection for invalid window"),
            pytest.raises(
                ValueError, match="Q projection range must be a nonempty aligned sequence window"
            ),
        ):
            query._launch_query_projection_range(
                *operands,
                1e-6,
                128**-0.5,
                _MINMAX_ROUTING,
                chunk_start=chunk_start,
                chunk_rows=chunk_rows,
                head_dim=128,
            )
    allocate.assert_not_called()


@pytest.mark.parametrize("dynamic_activation_scale", [False, True])
def test_shared_output_validation_has_no_target_policy_but_nvfp4_still_does(
    monkeypatch, dynamic_activation_scale
):
    _mock_target(monkeypatch, "hip", "gfx1201", platform="linux")
    convrot_targets = _apply_attention_passes(_sparse_output_graph(device="cuda:0"))
    assert (
        torch.ops.piper_kernels.convrot_int8_sparse_piper_attention_output.default
        in convrot_targets
    )
    nvfp4_rocm_targets = _apply_attention_passes(
        _sparse_output_graph(
            device="cuda:0", use_nvfp4_linear=True, nvfp4_dynamic=dynamic_activation_scale
        )
    )
    nvfp4_op = torch.ops.piper_kernels.nvfp4_sparse_piper_attention_output.default
    assert nvfp4_op not in nvfp4_rocm_targets

    mock_cuda_target(monkeypatch, (12, 0))
    nvfp4_sm120_targets = _apply_attention_passes(
        _sparse_output_graph(
            device="cuda:0", use_nvfp4_linear=True, nvfp4_dynamic=dynamic_activation_scale
        )
    )
    assert nvfp4_op in nvfp4_sm120_targets


def _projection_match(head_dim, input_features=256, device="cpu"):
    graph = torch.fx.Graph()

    def operand(name, shape, dtype):
        node = graph.placeholder(name)
        node.meta["val"] = torch.empty(shape, dtype=dtype, device=device)
        return node

    input_node = operand("sparse_input", (1, 128, input_features), torch.bfloat16)
    projections = []
    for kind in ("q", "k", "v"):
        weight_qdata = operand(
            f"sparse_{kind}_weight_qdata", (2 * head_dim, input_features), torch.int8
        )
        weight_scale = operand(f"sparse_{kind}_weight_scale", (2 * head_dim, 1), torch.float32)
        projections.append(
            _compile._compile_fx.BoundLinearNodes(
                node=input_node,
                input=input_node,
                weight_qdata=weight_qdata,
                weight_scale=weight_scale,
                bias=None,
                group_size=16,
                input_scale=None,
            )
        )
    attention_output = operand("attention_output", (1, 128, 2, head_dim), torch.bfloat16)
    cos = operand("cos", (128, head_dim // 2), torch.float32)
    sin = operand("sin", (128, head_dim // 2), torch.float32)
    ratio_profile = graph.placeholder("ratio_profile")
    ratio_profile.meta["val"] = _SparsePiperRatioProfile((5_000, 10_000))
    matched = _compile.sparse_piper_compile.SparsePiperProjectionMatch(
        output_node=attention_output,
        fine_node=attention_output,
        coarse_node=None,
        query_projection=input_node,
        key_projection=input_node,
        value_projection=input_node,
        attention_shape=(1, 128, 2, head_dim),
        q_norm_weight=None,
        q_norm_epsilon=1e-5,
        k_norm_weight=None,
        k_norm_epsilon=1e-5,
        cos=cos,
        sin=sin,
        rotary_dim=head_dim // 2,
        half_rotary_dim=head_dim // 4,
        activation_dtype=torch.bfloat16,
        ratio_profile=ratio_profile,
        sparse_key_blocks=2,
        softmax_scale=head_dim**-0.5,
        routing_mode=_MINMAX_ROUTING,
        block_lengths=None,
        sparse_query_blocks=None,
        force_tile_ids=None,
        force_tile_counts=None,
        coarse_gate=None,
        coarse_key_blocks=None,
        coarse_scale=None,
        coarse_routing_mode=None,
    )
    return matched, tuple(projections), input_node.meta["val"]


@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("input_features", [128, 256])
def test_amd_projection_compiler_selects_actual_attention_width(
    monkeypatch, head_dim, input_features
):
    mock_rocm_target(monkeypatch, "gfx1201")
    monkeypatch.setattr(sys, "platform", "linux")
    graph = _sparse_projection_graph(
        device="cuda:0", head_dim=head_dim, input_features=input_features
    )
    targets = _apply_attention_passes(graph)
    ops = torch.ops.piper_kernels
    assert ops.convrot_int8_sparse_piper_project_query.default in targets
    assert ops.convrot_int8_sparse_piper_project_key.default in targets
    assert ops.convrot_int8_sparse_piper_project_value.default in targets
    assert ops.sparse_piper_attention_from_quantized.default in targets


@pytest.mark.parametrize("missing", [None, "projection", "linear", "attention"])
def test_projection_compiler_requires_each_emitted_operation(monkeypatch, missing):
    selectors = {
        "projection": (_backend, "select_projection_backend"),
        "linear": (_compile.linear_backend, "select_linear_backend"),
        "attention": (_compile.attention_backend, "select_attention_backend"),
    }
    probes = []
    for name, (module, attribute) in selectors.items():
        probe = Mock(return_value=None if name == missing else object())
        monkeypatch.setattr(module, attribute, probe)
        probes.append(probe)
    validate_attention = Mock(return_value=True)
    monkeypatch.setattr(
        _compile.sparse_piper_compile, "valid_sparse_piper_attention", validate_attention
    )
    matched, projections, input_value = _projection_match(128)
    assert _compile._valid_sparse_piper_projection(matched, *projections) is (missing is None)
    for probe in probes:
        if probe.called:
            if probe is probes[0]:
                probe.assert_called_once_with(input_value, head_dim=128)
            else:
                probe.assert_called_once_with(input_value)
    assert validate_attention.called is (missing is None)


@pytest.mark.parametrize(
    ("architecture", "supported"),
    [("sm120", True), ("gfx1201", True), ("sm90", False)],
)
def test_output_compiler_uses_selected_operation_not_device_family(
    monkeypatch, architecture, supported
):
    if architecture == "sm120":
        mock_cuda_target(monkeypatch, (12, 0))
    elif architecture == "gfx1201":
        mock_rocm_target(monkeypatch, "gfx1201")
        monkeypatch.setattr(sys, "platform", "linux")
    else:
        mock_cuda_target(monkeypatch, (9, 0))
    targets = _apply_attention_passes(_sparse_output_graph(device="cuda:0"))
    fused_op = torch.ops.piper_kernels.convrot_int8_sparse_piper_attention_output.default
    assert (fused_op in targets) is supported


@pytest.mark.parametrize(
    ("case", "group_size", "bad_bias"),
    [
        ("valid", 16, False),
        ("invalid-group-size", 0, False),
        ("invalid-bias", 16, True),
    ],
)
def test_output_compiler_rejects_invalid_metadata_before_backend_selection(
    monkeypatch, case, group_size, bad_bias
):
    graph = _sparse_output_graph(device="cuda:0", group_size=group_size, bad_bias=bad_bias)
    if case == "valid":
        mock_cuda_target(monkeypatch, (12, 0))
    else:
        forbid_device_probes(monkeypatch)

    targets = _apply_attention_passes(graph)
    attention_op = torch.ops.piper_kernels.sparse_piper_attention_from_quantized.default
    fused_op = torch.ops.piper_kernels.convrot_int8_sparse_piper_attention_output.default
    linear_op = torch.ops.piper_kernels.convrot_int8_linear.default
    if case == "valid":
        assert targets.count(fused_op) == 1
        assert attention_op not in targets
        assert linear_op not in targets
    else:
        assert fused_op not in targets
        assert targets.count(attention_op) == 1
        assert targets.count(linear_op) == 1
    graph.lint()


def _call_impl(
    operation,
    operands,
    routing=_MINMAX_ROUTING,
    *,
    bias=None,
    value_format=ValueFormat.TRANSPOSED,
):
    head_dim = operands[4].shape[0]
    if operation == "query":
        return query._launch_query_projection_range(
            *operands,
            1e-6,
            head_dim**-0.5,
            routing,
            chunk_start=64,
            chunk_rows=129,
            bias=bias,
        )
    if operation == "key":
        return key._launch_key_projection(*operands, 1e-6, routing, bias=bias)
    qdata, scale, weight, weight_scale, *_ = operands
    return value._launch_value_projection(
        qdata,
        scale,
        weight,
        weight_scale,
        None,
        value_format=int(value_format),
        head_dim=head_dim,
        bias=bias,
    )


def _capture_projection(
    monkeypatch,
    operation,
    implementation=None,
    head_dim=128,
    *,
    with_bias=False,
    target_spec=("cuda", (12, 0)),
    sequence=193,
    heads=3,
    input_features=272,
    execution_plan=None,
):
    backend_kind, arch = target_spec
    _mock_target(monkeypatch, backend_kind, arch, platform="linux")
    functions = {
        "query": shared_triton._convrot_project_rmsnorm_rope_quantize_query_kernel,
        "key": shared_triton._convrot_project_rmsnorm_rope_quantize_sparse_key_kernel,
        "value": shared_triton._convrot_project_quantize_sparse_value_kernel,
    }
    function = functions[operation]
    kernel = MagicMock()
    monkeypatch.setattr(shared_triton, function.__name__, kernel)
    guard = Mock(side_effect=lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "device", guard)
    with FakeTensorMode():
        operands = _operands(
            sequence=sequence,
            heads=heads,
            head_dim=head_dim,
            input_features=input_features,
        )
        bias = operands[3].new_empty((heads * head_dim,)) if with_bias else None
        if execution_plan is None:
            _call_impl(
                operation,
                operands,
                bias=bias,
                value_format=(
                    ValueFormat.AMD_WMMA if backend_kind == "hip" else ValueFormat.TRANSPOSED
                ),
            )
        else:
            assert operation == "value"
            qdata, scale, weight, weight_scale, *_ = operands
            out = value.allocate_value_output(
                qdata, qdata.shape[0], heads, sequence, head_dim, ValueFormat.AMD_WMMA
            )
            implementation.project_value(
                qdata,
                scale,
                weight,
                weight_scale,
                None,
                value_format=ValueFormat.AMD_WMMA,
                out=out,
                bias=bias,
                execution_plan=execution_plan,
            )
    guard.assert_called_once_with(torch.device("cuda:1"))
    for call in kernel.__getitem__.return_value.call_args_list:
        assert call.kwargs["bias_ptr"] is bias
    return function, kernel


@pytest.mark.parametrize("operation", ["query", "key", "value"])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize(
    "target_spec",
    [
        ("cuda", (12, 0)),
        ("cuda", (8, 9)),
        ("hip", "gfx1201"),
    ],
)
def test_backend_launch_schedule_and_fp32_math_are_preserved(
    monkeypatch, operation, head_dim, target_spec
):
    is_amd = target_spec[0] == "hip"
    _, kernel = _capture_projection(monkeypatch, operation, None, head_dim, target_spec=target_spec)
    rows = 129 if operation == "query" else 193
    calls = kernel.__getitem__.return_value.call_args_list
    assert len(calls) == 2
    block_m = calls[0].kwargs["block_m"]
    heads_per_program = calls[0].kwargs["heads_per_program"]
    assert block_m in (64, 128)
    assert heads_per_program in (1, 2)
    if operation == "query":
        assert block_m == 64
    grid_heads = triton.cdiv(3, heads_per_program)
    grids = [call.args[0] for call in kernel.__getitem__.call_args_list]
    assert grids == [(rows // block_m, grid_heads, 2), (1, grid_heads, 2)]
    for index, call in enumerate(calls):
        assert call.kwargs["block_m"] == block_m
        assert call.kwargs["block_n"] == head_dim * heads_per_program
        assert call.kwargs["block_k"] in (32, 64, 128)
        assert call.kwargs["heads_per_program"] == heads_per_program
        assert call.kwargs["group_m"] >= 0
        assert call.kwargs["num_warps"] in (2, 4, 8)
        assert 1 <= call.kwargs["num_stages"] <= 4
        assert call.kwargs["aligned_projection"] is False
        assert call.kwargs["mask_block_lengths"] is False
        if operation != "value":
            assert call.kwargs["round_rsqrt_to_nearest"] is (not is_amd)
            assert call.kwargs["mask_ragged_tail"] is (index == 1)
        if operation != "query":
            assert call.args[-1] == (0 if index == 0 else rows // block_m)


def _compile_projection_call(function, call, target, *, operation, affine=True):
    arguments = dict(zip(function.arg_names, call.args, strict=False))
    arguments.update(
        {name: item for name, item in call.kwargs.items() if name in function.arg_names}
    )
    arguments.setdefault("round_rsqrt_to_nearest", False)
    arguments.setdefault("group_m", 0)
    if not affine and operation != "value":
        arguments["norm_weight_ptr"] = None
    constants, signature = {}, {}
    types = {
        torch.int8: "*i8",
        torch.int32: "*i32",
        torch.float32: "*fp32",
        torch.bfloat16: "*bf16",
    }
    for parameter in function.params:
        argument = arguments[parameter.name]
        if parameter.is_constexpr:
            constants[parameter.name] = argument
        elif argument is None:
            constants[parameter.name] = None
            signature[parameter.name] = "constexpr"
        else:
            signature[parameter.name] = (
                types[argument.dtype] if isinstance(argument, torch.Tensor) else "i32"
            )
    return triton.compile(
        ASTSource(function, signature, constexprs=constants),
        target=target,
        options={
            name: call.kwargs[name]
            for name in ("num_warps", "num_stages", "llvm_fn_attrs")
            if name in call.kwargs
        },
    )


# Covering compile matrix instead of the 5x2x3x2 (60-case) Cartesian product:
# - Every target family (SM120, SM89, RDNA4) compiles all three operands (Q, K, V) and
#   checks its target-specific codegen/shared-memory/precision contracts (including both
#   full-tile and ragged-tail Q/K launches via sequence=193 and TRANSPOSED vs AMD_WMMA V).
# - SM120 covers both head_dims (64, 128), affine/weightless RMSNorm, and bias/no-bias
#   across Q, K, and V; SM89 compiles worst-case D128 shared memory (<= 99 KiB) with both
#   affine and bias variants; RDNA4 compiles worst-case D128 across Q/K/V plus D64 V
#   (its unique two-head-per-program Triton schedule).
_PRODUCTION_COMPILE_CASES = [
    (GPUTarget("cuda", 120, 32), "query", 128, True, False),
    (GPUTarget("cuda", 120, 32), "query", 64, False, True),
    (GPUTarget("cuda", 120, 32), "key", 128, True, True),
    (GPUTarget("cuda", 120, 32), "key", 64, False, False),
    (GPUTarget("cuda", 120, 32), "value", 128, True, False),
    (GPUTarget("cuda", 120, 32), "value", 64, True, True),
    (GPUTarget("cuda", 89, 32), "query", 128, True, True),
    (GPUTarget("cuda", 89, 32), "key", 128, False, False),
    (GPUTarget("cuda", 89, 32), "value", 128, True, False),
    (GPUTarget("hip", "gfx1201", 32), "query", 128, False, False),
    (GPUTarget("hip", "gfx1201", 32), "key", 128, True, True),
    (GPUTarget("hip", "gfx1201", 32), "value", 128, True, False),
    (GPUTarget("hip", "gfx1201", 32), "value", 64, True, True),
]


@pytest.mark.parametrize(
    ("target", "operation", "head_dim", "affine", "with_bias"),
    _PRODUCTION_COMPILE_CASES,
)
def test_production_launches_compile_with_expected_storage_precision(
    monkeypatch, operation, target, head_dim, affine, with_bias
):
    if target.backend == "hip" and sys.platform != "linux":
        pytest.skip("ROCm support is Linux-only")
    function, kernel = _capture_projection(
        monkeypatch,
        operation,
        None,
        head_dim,
        with_bias=with_bias,
        target_spec=(
            (target.backend, (target.arch // 10, target.arch % 10))
            if target.backend == "cuda"
            else (target.backend, str(target.arch))
        ),
    )
    for call in kernel.__getitem__.return_value.call_args_list:
        compiled = _compile_projection_call(
            function, call, target, operation=operation, affine=affine
        )
        if target.backend == "cuda":
            assert compiled.asm["cubin"]
            if target.arch == 89:
                # SM89 caps one block's dynamic shared memory at 99 KiB.
                assert compiled.metadata.shared <= 99 * 1024
        else:
            assert "v_wmma_i32_16x16x16_iu8" in compiled.asm["amdgcn"]
            assert compiled.metadata.shared <= 65536
            if rocm_fences_only_lds():
                assert "global_inv" not in compiled.asm["amdgcn"]
        truncations = [
            line for line in compiled.asm["ttgir"].splitlines() if "arith.truncf" in line
        ]
        assert bool(truncations) is (operation == "value")
        assert all("f32" in line and "bf16" in line for line in truncations)


@pytest.mark.parametrize("head_dim", [64, 128])
def test_amd_aligned_value_projection_compiles_without_vgpr_spills(monkeypatch, head_dim):
    if sys.platform != "linux":
        pytest.skip("ROCm support is Linux-only")
    plan = amd.policy.select_execution_plan(
        "value",
        head_dim=head_dim,
        input_features=256,
        heads=4,
        operands_aligned=False,
        value_format=ValueFormat.AMD_WMMA,
    )
    function, kernel = _capture_projection(
        monkeypatch,
        "value",
        amd,
        head_dim,
        target_spec=("hip", "gfx1201"),
        sequence=256,
        heads=4,
        input_features=256,
        execution_plan=plan,
    )
    target = GPUTarget("hip", "gfx1201", 32)
    calls = kernel.__getitem__.return_value.call_args_list
    assert len(calls) == 1
    assert calls[0].kwargs["aligned_projection"] is True
    compiled = _compile_projection_call(function, calls[0], target, operation="value")
    assert ".vgpr_spill_count: 0" in compiled.asm["amdgcn"]


_AMD_GLUON_POINTER_TYPES = {
    "input_ptr": "*i8",
    "weight_ptr": "*i8",
    "query_ptr": "*i8",
    "key_ptr": "*i8",
    "key_center_ptr": "*i8",
    "value_ptr": "*i8",
    "value_mean_ptr": "*bf16",
    "block_lengths_ptr": "*i32",
    "norm_weight_ptr": "*bf16",
    "bias_ptr": "*bf16",
}


def _compile_amd_gluon_kernel(
    architecture: str,
    operation: str,
    *,
    head_dim: int,
    rotary_dim: int,
    affine: bool,
    with_bias: bool,
    mean_pool_summary: bool,
    mask_rows: bool,
    mask_block_lengths: bool,
    input_features: int = 5376,
):
    function = getattr(amd, f"_{operation}_kernel")
    heads = 56 if head_dim == 128 else 32
    constants = {
        "input_features": input_features,
        "heads": heads,
        "head_dim": head_dim,
        "rotary_dim": rotary_dim,
        "norm_epsilon": 1e-5,
        "softmax_scale": head_dim**-0.5,
        "mean_pool_summary": mean_pool_summary,
        "mask_block_lengths": mask_block_lengths,
        "mask_rows": mask_rows,
        "group_m": amd.policy.GLUON_GROUP_M,
    }
    constants = {name: item for name, item in constants.items() if name in function.arg_names}
    signature, attributes = {}, {}
    for index, name in enumerate(function.arg_names):
        if name in constants:
            continue
        if (name == "bias_ptr" and not with_bias) or (name == "norm_weight_ptr" and not affine):
            constants[name], signature[name] = None, "constexpr"
        elif name.endswith("_ptr"):
            signature[name] = _AMD_GLUON_POINTER_TYPES.get(name, "*fp32")
            attributes[(index,)] = [["tt.divisibility", 16]]
        else:
            signature[name] = "i32"
    extra = (
        amd._build_key_kernel_options(
            head_dim,
            rotary_dim,
            mask_rows=mask_rows,
            mask_block_lengths=mask_block_lengths,
            mean_pool_summary=mean_pool_summary,
        )
        if operation == "key"
        else amd._build_kernel_options()
    )
    compiled = triton.compile(
        GluonASTSource(function, signature, constexprs=constants, attrs=attributes),
        target=GPUTarget("hip", architecture, 32),
        options={"num_warps": amd.policy.GLUON_NUM_WARPS, **extra},
    )
    amdgcn = compiled.asm["amdgcn"]
    assert "v_wmma_i32_16x16x16_iu8" in amdgcn
    if operation != "value":
        assert "v_permlanex16_b32" in amdgcn
    assert "buffer_load_b64" in amdgcn
    assert "buffer_store_b64" in amdgcn
    assert compiled.metadata.shared <= 16384
    assert ".vgpr_spill_count: 0" in amdgcn
    if rocm_fences_only_lds():
        assert "global_inv" not in amdgcn
    truncations = [line for line in compiled.asm["ttgir"].splitlines() if "arith.truncf" in line]
    assert bool(truncations) is (operation == "value")
    assert all("f32" in line and "bf16" in line for line in truncations)
    return compiled


def test_amd_policy_and_gluon_eligibility_contracts():
    assert amd.policy.supports_gluon(
        "query", head_dim=64, input_features=192, heads=2, rotary_dim=48
    )
    assert amd.policy.supports_gluon(
        "key", head_dim=128, input_features=256, heads=1, rotary_dim=96
    )
    assert amd.policy.supports_gluon(
        "value", head_dim=64, input_features=64, heads=2, value_format=ValueFormat.AMD_WMMA
    )
    # Unsupported shapes, counts, rotary widths, alignment, or value layout fall back to Triton.
    assert not amd.policy.supports_gluon("query", head_dim=64, input_features=192, heads=3)
    assert not amd.policy.supports_gluon("query", head_dim=64, input_features=272, heads=4)
    assert not amd.policy.supports_gluon("key", head_dim=64, input_features=32, heads=2)
    assert not amd.policy.supports_gluon(
        "query", head_dim=64, input_features=256, heads=4, rotary_dim=16
    )
    assert not amd.policy.supports_gluon(
        "key", head_dim=128, input_features=256, heads=3, rotary_dim=48
    )
    assert not amd.policy.supports_gluon("query", head_dim=32, input_features=256, heads=4)
    assert not amd.policy.supports_gluon(
        "value", head_dim=128, input_features=256, heads=4, value_format=ValueFormat.TRANSPOSED
    )
    assert not amd.policy.supports_gluon(
        "query", head_dim=128, input_features=256, heads=4, operands_aligned=False
    )

    with FakeTensorMode():
        q_in = torch.empty((1, 256, 256), device="cuda:0", dtype=torch.int8)
        w_d64_even = torch.empty((4 * 64, 256), device="cuda:0", dtype=torch.int8)
        w_d64_odd = torch.empty((3 * 64, 256), device="cuda:0", dtype=torch.int8)
        w_d128 = torch.empty((3 * 128, 256), device="cuda:0", dtype=torch.int8)

        assert amd.operands_aligned(
            q_in, w_d64_even, storage_sequence_length=256, rotary_dim=48, head_dim=64
        )
        assert not amd.operands_aligned(
            q_in[:, ::2], w_d64_even, storage_sequence_length=128, rotary_dim=48, head_dim=64
        )
        assert not amd.operands_aligned(
            q_in, w_d64_even[:, ::2], storage_sequence_length=256, rotary_dim=48, head_dim=64
        )
        # Signed 32-bit FP32 byte-offset check: 8_388_608 * 64 * 4 exceeds 2**31 bytes.
        q_large_fp32 = torch.empty((1, 8_388_608, 64), device="cuda:0", dtype=torch.int8)
        w_small = torch.empty((4 * 64, 64), device="cuda:0", dtype=torch.int8)
        assert not amd.operands_aligned(
            q_large_fp32, w_small, storage_sequence_length=8_388_608, rotary_dim=64, head_dim=64
        )

        q_plan = amd.default_execution_plan(
            q_in, w_d64_even, operation="query", head_dim=64, rotary_dim=48
        )
        assert q_plan.kernel == "gluon"
        assert q_plan.block_m == 128
        assert q_plan.heads_per_program == 2
        assert q_plan.num_warps == amd.policy.GLUON_NUM_WARPS

        d128_plan = amd.default_execution_plan(
            q_in, w_d128, operation="key", head_dim=128, rotary_dim=96
        )
        assert d128_plan.kernel == "gluon"
        assert d128_plan.block_m == 128
        assert d128_plan.heads_per_program == 1
        assert (
            amd.partial_row_block_size(
                q_in, w_d64_even, operation="key", head_dim=64, rotary_dim=48
            )
            == 128
        )
        assert (
            amd.partial_row_block_size(
                q_in, w_d128, operation="value", head_dim=128, value_format=ValueFormat.AMD_WMMA
            )
            == 128
        )
        assert amd.partial_row_block_size(q_in, w_d64_odd, operation="key", head_dim=64) == 64
        assert (
            amd.partial_row_block_size(
                q_in, w_d128, operation="value", head_dim=128, value_format=ValueFormat.TRANSPOSED
            )
            == 128
        )


def test_resolve_row_block_launches_covers_full_tail_and_partial_ranges():
    assert resolve_row_block_launches(0, 128) == ()
    assert resolve_row_block_launches(256, 128) == ((2, 0, True),)
    assert resolve_row_block_launches(205, 128) == ((1, 0, True), (1, 1, False))
    assert resolve_row_block_launches(384, 128, start_row_block=1, num_row_blocks=None) == (
        (2, 1, True),
    )
    assert resolve_row_block_launches(384, 128, start_row_block=1, num_row_blocks=0) == ()
    with pytest.raises(ValueError, match="non-negative"):
        resolve_row_block_launches(256, 128, start_row_block=-1)
    with pytest.raises(ValueError, match="alignment"):
        resolve_row_block_launches(205, 128, start_row_block=1, num_row_blocks=None)
    with pytest.raises(ValueError, match="full block_m"):
        resolve_row_block_launches(256, 128, start_row_block=1, num_row_blocks=2)


_AMD_QK_COMPILE_VARIANTS = [
    ("full_tiles_mean_routing", True, False, True, False, False, False),
    ("ragged_tail", True, False, False, True, False, False),
    ("block_lengths", True, False, True, True, True, False),
    ("bias_without_norm", False, True, False, True, False, False),
    ("full_rotary", True, True, False, False, False, True),
]
_AMD_V_COMPILE_VARIANTS = [
    ("ragged_tail", False, True, False),
    ("bias_block_lengths", True, True, True),
]


@pytest.mark.parametrize("operation", ["query", "key", "value"])
@pytest.mark.parametrize("head_dim", [64, 128])
def test_amd_gluon_kernels_compile_offline_for_rdna4(operation, head_dim):
    if sys.platform != "linux":
        pytest.skip("ROCm support is Linux-only")
    rotary_dim = 0 if operation == "value" else (48 if head_dim == 64 else 96)
    _compile_amd_gluon_kernel(
        "gfx1201",
        operation,
        head_dim=head_dim,
        rotary_dim=rotary_dim,
        affine=True,
        with_bias=False,
        mean_pool_summary=False,
        mask_rows=False,
        mask_block_lengths=False,
    )


@pytest.mark.parametrize("operation", ["query", "key"])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize(
    ("variant", "affine", "with_bias", "mean_pool_summary", "mask_rows", "mask_bl", "full_rotary"),
    _AMD_QK_COMPILE_VARIANTS,
)
def test_amd_gluon_qk_compile_variants_keep_zero_spills(
    operation,
    head_dim,
    variant,
    affine,
    with_bias,
    mean_pool_summary,
    mask_rows,
    mask_bl,
    full_rotary,
):
    if sys.platform != "linux":
        pytest.skip("ROCm support is Linux-only")
    rotary_dim = head_dim if full_rotary else (48 if head_dim == 64 else 96)
    _compile_amd_gluon_kernel(
        "gfx1201",
        operation,
        head_dim=head_dim,
        rotary_dim=rotary_dim,
        affine=affine,
        with_bias=with_bias,
        mean_pool_summary=mean_pool_summary,
        mask_rows=mask_rows,
        mask_block_lengths=mask_bl,
    )


@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize(("variant", "with_bias", "mask_rows", "mask_bl"), _AMD_V_COMPILE_VARIANTS)
def test_amd_gluon_value_compile_variants_keep_zero_spills(
    head_dim,
    variant,
    with_bias,
    mask_rows,
    mask_bl,
):
    if sys.platform != "linux":
        pytest.skip("ROCm support is Linux-only")
    _compile_amd_gluon_kernel(
        "gfx1201",
        "value",
        head_dim=head_dim,
        rotary_dim=0,
        affine=True,
        with_bias=with_bias,
        mean_pool_summary=False,
        mask_rows=mask_rows,
        mask_block_lengths=mask_bl,
    )


@pytest.mark.parametrize("operation", ["query", "key", "value"])
@pytest.mark.parametrize("invalid", ["size", "rank", "dtype", "device", "strides"])
def test_projection_rejects_invalid_bias_before_backend_selection(operation, invalid):
    if invalid == "device":
        with FakeTensorMode():
            operands = _operands(device="cpu")
            bias = torch.empty(384, device="meta", dtype=torch.float32)
            with pytest.raises(ValueError, match=r"bias|device|contiguous"):
                _call_impl(operation, operands, bias=bias)
        return
    operands = _operands(device="cpu")
    bias = torch.empty(384, device="cpu", dtype=torch.float32)
    if invalid == "size":
        bias = torch.empty(383, device="cpu")
    elif invalid == "rank":
        bias = torch.empty((1, 384), device="cpu")
    elif invalid == "dtype":
        bias = bias.to(torch.int8)
    elif invalid == "strides":
        bias = torch.empty_strided((384,), (2,), device="cpu")
    with pytest.raises(ValueError, match=r"bias|device|contiguous"):
        _call(operation, operands, bias=bias)


def _quantized_kv_placeholders(
    graph: torch.fx.Graph,
    *,
    batch: int,
    padded_sequence: int,
    head_dim: int,
    device: str = "cuda:0",
) -> list[torch.fx.Node]:
    tiles = padded_sequence // 64
    specs = (
        ("key", (batch, 2, padded_sequence, head_dim), torch.int8),
        ("key_scale", (batch, 2, tiles), torch.float32),
        ("key_center", (batch, 2, tiles, 2, head_dim), torch.int8),
        ("key_center_scale", (batch, 2, tiles, 2), torch.float32),
        ("key_summary", (batch, 2, tiles, head_dim), torch.float32),
        ("key_aux", (batch, 2, tiles, head_dim), torch.float32),
        ("value", (batch, 2, head_dim, padded_sequence), torch.int8),
        ("value_scale_multiplier", (batch, 2, tiles, 1), torch.float32),
        ("value_mean", (batch, 2, tiles, head_dim), torch.bfloat16),
    )
    return [_fx_placeholder(graph, name, shape, dtype, device) for name, shape, dtype in specs]


@pytest.mark.parametrize("bias_argument", ["positional", "keyword", "duplicate"])
def test_output_folding_preserves_query_bias(monkeypatch, bias_argument):
    mock_cuda_target(monkeypatch, (12, 0))
    ensure_convrot_int8_linear_ops()
    graph = torch.fx.Graph()
    ops = torch.ops.piper_kernels
    with FakeTensorMode():
        q_specs = (
            ("input", (1, 64, 256), torch.int8),
            ("input_scale", (1, 64), torch.float32),
            ("q_weight", (128, 256), torch.int8),
            ("q_weight_scale", (128, 1), torch.float32),
            ("norm", (64,), torch.bfloat16),
            ("cos", (64, 48), torch.float32),
            ("sin", (64, 48), torch.float32),
        )
        projection = (
            *(_fx_placeholder(graph, n, s, d, "cuda:0") for n, s, d in q_specs),
            1e-5,
            64**-0.5,
        )
        bias = _fx_placeholder(graph, "bias", (128,), torch.bfloat16, "cuda:0")
        arguments = (*projection, _MINMAX_ROUTING, None)
        keywords: dict[str, object] = {"head_dim": 64}
        if bias_argument != "keyword":
            arguments += (bias,)
        if bias_argument != "positional":
            keywords["bias"] = bias
        producer = graph.call_function(
            ops.convrot_int8_sparse_piper_project_query.default,
            args=arguments,
            kwargs=keywords,
        )
        q_outs = tuple(graph.call_function(operator.getitem, args=(producer, i)) for i in range(3))
        q_outs[0].meta["val"] = torch.empty((1, 2, 64, 64), dtype=torch.int8, device="cuda:0")
        q_outs[1].meta["val"] = torch.empty((1, 2, 2), dtype=torch.float32, device="cuda:0")
        q_outs[2].meta["val"] = torch.empty((1, 2, 1, 64), dtype=torch.float32, device="cuda:0")
        kv_nodes = _quantized_kv_placeholders(graph, batch=1, padded_sequence=64, head_dim=64)
        profile = graph.placeholder("ratio_profile")
        profile.meta["val"] = _DEFAULT_PROFILE
        attention = graph.call_function(
            ops.sparse_piper_attention_from_quantized.default,
            args=(*q_outs, *kv_nodes, profile, 2, 64, _MINMAX_ROUTING),
        )
        attention.meta["val"] = torch.empty((1, 64, 2, 64), dtype=torch.bfloat16, device="cuda:0")
        reshaped = graph.call_function(
            torch.ops.aten.reshape.default, args=(attention, (1, 64, 128))
        )
        reshaped.meta["val"] = torch.empty((1, 64, 128), dtype=torch.bfloat16, device="cuda:0")
        out_weight = _fx_placeholder(graph, "out_weight", (384, 128), torch.int8, "cuda:0")
        out_scale = _fx_placeholder(graph, "out_scale", (384, 1), torch.float32, "cuda:0")
        projected = graph.call_function(
            ops.convrot_int8_linear.default,
            (reshaped, out_weight, out_scale, None, 16),
        )
        projected.meta["val"] = torch.empty((1, 64, 384), dtype=torch.bfloat16, device="cuda:0")
        graph.output(projected)

    _apply_attention_passes(graph)
    projected_nodes = [
        node
        for node in graph.nodes
        if node.target is ops.convrot_int8_sparse_piper_projected_query_attention_output.default
    ]
    if bias_argument == "duplicate":
        assert projected_nodes == []
    else:
        assert len(projected_nodes) == 1
        assert projected_nodes[0].kwargs["query_bias"] is bias


@pytest.mark.parametrize("source_kind", ["fresh", "input", "alias", "escaped", "different-shape"])
def test_output_input_reuse_requires_exclusive_fresh_matching_storage(monkeypatch, source_kind):
    mock_cuda_target(monkeypatch, (12, 0))
    ensure_convrot_int8_linear_ops()
    graph = torch.fx.Graph()
    ops = torch.ops.piper_kernels
    with FakeTensorMode():
        input_node = _fx_placeholder(graph, "input", (2, 257, 256), torch.bfloat16, "cuda:0")
        if source_kind == "input":
            source = input_node
        elif source_kind == "alias":
            source = graph.call_function(torch.ops.aten.alias.default, args=(input_node,))
        else:
            source = graph.call_function(torch.ops.aten.silu.default, args=(input_node,))
        source.meta["val"] = torch.empty((2, 257, 256), device="cuda:0", dtype=torch.bfloat16)
        escaped_alias = (
            graph.call_function(torch.ops.aten.alias.default, args=(source,))
            if source_kind == "escaped"
            else None
        )
        graph.call_function(torch.ops.aten.sym_size.int, args=(source, 1))
        prep_q = _fx_call(
            graph,
            ops.convrot_int8_prepare_input.default,
            source,
            256,
            None,
            _fx_placeholder(graph, "q_act_scale", (), torch.float32, "cuda:0"),
        )
        prep_g = _fx_call(
            graph,
            ops.convrot_int8_prepare_input.default,
            source,
            256,
            None,
            _fx_placeholder(graph, "g_act_scale", (), torch.float32, "cuda:0"),
        )
        q_in, q_s = (_fx_call(graph, operator.getitem, prep_q, i) for i in (0, 1))
        g_in, g_s = (_fx_call(graph, operator.getitem, prep_g, i) for i in (0, 1))
        producer = graph.call_function(
            ops.convrot_int8_sparse_piper_project_query.default,
            args=(
                q_in,
                q_s,
                _fx_placeholder(graph, "q_weight", (256, 256), torch.int8, "cuda:0"),
                _fx_placeholder(graph, "q_weight_scale", (256, 1), torch.float32, "cuda:0"),
                _fx_placeholder(graph, "norm", (128,), torch.bfloat16, "cuda:0"),
                _fx_placeholder(graph, "cos", (257, 96), torch.float32, "cuda:0"),
                _fx_placeholder(graph, "sin", (257, 96), torch.float32, "cuda:0"),
                1e-5,
                128**-0.5,
                _MINMAX_ROUTING,
                None,
            ),
            kwargs={"head_dim": 128},
        )
        q_outs = tuple(graph.call_function(operator.getitem, args=(producer, i)) for i in range(3))
        q_outs[0].meta["val"] = torch.empty((2, 2, 320, 128), dtype=torch.int8, device="cuda:0")
        q_outs[1].meta["val"] = torch.empty((2, 2, 10), dtype=torch.float32, device="cuda:0")
        q_outs[2].meta["val"] = torch.empty((2, 2, 5, 128), dtype=torch.float32, device="cuda:0")
        gate_lin = graph.call_function(
            ops.convrot_int8_linear_prepared.default,
            args=(
                g_in,
                g_s,
                _fx_placeholder(graph, "g_weight", (256, 256), torch.int8, "cuda:0"),
                _fx_placeholder(graph, "g_weight_scale", (256, 1), torch.float32, "cuda:0"),
                None,
                torch.bfloat16,
            ),
        )
        gate_lin.meta["val"] = torch.empty((2, 257, 256), dtype=torch.bfloat16, device="cuda:0")
        coarse_gate = _fx_call(graph, torch.ops.aten.reshape.default, gate_lin, (2, 257, 2, 128))
        kv_nodes = _quantized_kv_placeholders(graph, batch=2, padded_sequence=320, head_dim=128)
        profile = graph.placeholder("ratio_profile")
        profile.meta["val"] = _DEFAULT_PROFILE
        attention = graph.call_function(
            ops.sparse_piper_attention_from_quantized.default,
            args=(*q_outs, *kv_nodes, profile, 2, 257, _MINMAX_ROUTING),
            kwargs={
                "coarse_gate": coarse_gate,
                "coarse_scale": 0.125,
                "coarse_key_blocks": 2,
            },
        )
        attention.meta["val"] = torch.empty((2, 257, 2, 128), dtype=torch.bfloat16, device="cuda:0")
        reshaped = _fx_call(graph, torch.ops.aten.reshape.default, attention, (2, 257, 256))
        out_features = 320 if source_kind == "different-shape" else 256
        projected = graph.call_function(
            ops.convrot_int8_linear.default,
            (
                reshaped,
                _fx_placeholder(graph, "out_w", (out_features, 256), torch.int8, "cuda:0"),
                _fx_placeholder(graph, "out_ws", (out_features, 1), torch.float32, "cuda:0"),
                None,
                16,
            ),
        )
        projected.meta["val"] = torch.empty(
            (2, 257, out_features), dtype=torch.bfloat16, device="cuda:0"
        )
        graph.output(projected if escaped_alias is None else (projected, escaped_alias))

    targets = _apply_attention_passes(graph)
    reuse_op = ops.convrot_int8_sparse_piper_projected_query_attention_output_.default
    out_op = ops.convrot_int8_sparse_piper_projected_query_attention_output.default
    assert (reuse_op in targets) is (source_kind == "fresh")
    assert (out_op in targets) is (source_kind != "fresh")
