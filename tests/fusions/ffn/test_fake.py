"""Portable fake/meta, chunk-row policy, and lazy-import isolation tests for FFN ops."""

from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Literal, cast

import pytest
import torch
from _accelerators import (
    ensure_convrot_int8_linear_ops,
    ensure_nvfp4_linear_ops,
    mock_cuda_target,
    mock_triton_driver,
)
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv

from piper_kernels import compile_options

from ._helpers import ensure_ffn_ops, nvfp4_scale_shape

type _Format = Literal["convrot_int8", "nvfp4", "convrot_nvfp4"]
type _Activation = Literal["gelu_tanh", "swiglu"]
type _Mode = Literal["ffn", "residual_add", "gated_updates"]

_FORMATS: tuple[_Format, ...] = ("convrot_int8", "nvfp4", "convrot_nvfp4")
_ACTIVATIONS: tuple[_Activation, ...] = ("gelu_tanh", "swiglu")
_MODES: tuple[_Mode, ...] = ("ffn", "residual_add", "gated_updates")
_SCALE_ROW_TILE = 128
_INT8_DEFAULT_CHUNK_ROWS = 4_096
_NVFP4_DEFAULT_CHUNK_ROWS = 1_536


def _qdata_shape(rows: int, features: int) -> tuple[int, int]:
    return (rows, features // 2)


def _case(
    fmt: _Format,
    activation: _Activation,
    *,
    mode: _Mode = "ffn",
    input_features: int = 256,
    intermediate_features: int = 64,
    output_features: int = 32,
) -> tuple[object, dict[str, object]]:
    ensure_ffn_ops("convrot_int8" if fmt == "convrot_int8" else "nvfp4")
    args: dict[str, object] = {
        "input": torch.empty(2, 3, input_features, device="meta", dtype=torch.bfloat16),
        "activation_fn": activation,
        "chunk_rows": 128,
    }
    prefixes = ("up", "gate", "down") if activation == "swiglu" else ("up", "down")
    for prefix in prefixes:
        width = intermediate_features if prefix == "down" else input_features
        height = output_features if prefix == "down" else intermediate_features
        if fmt == "convrot_int8":
            operands: dict[str, object] = {
                "weight_qdata": torch.empty(height, width, device="meta", dtype=torch.int8),
                "weight_scale": torch.empty(height, 1, device="meta", dtype=torch.float32),
                "bias": None,
                "group_size": 64,
                "input_scale": None,
            }
        else:
            operands = {
                "weight_qdata": torch.empty(height, width // 2, device="meta", dtype=torch.uint8),
                "weight_scale": torch.empty(
                    nvfp4_scale_shape(height, width),
                    device="meta",
                    dtype=torch.float8_e4m3fn,
                ),
                "weight_per_tensor_scale": None,
                "activation_per_tensor_scale": None,
                "bias": None,
                "dynamic_activation_scale": True,
                "group_size": 64 if fmt == "convrot_nvfp4" else None,
                "high_first": False,
            }
        args.update({f"{prefix}_{key}": value for key, value in operands.items()})

    if mode != "ffn":
        args.update(
            output=torch.empty(2, 3, output_features, device="meta", dtype=torch.bfloat16),
            ffn_gate=torch.empty(4, output_features, device="meta", dtype=torch.bfloat16),
            gate_indices=torch.empty(6, device="meta", dtype=torch.int64),
            python_indexing=False,
        )
    if mode == "gated_updates":
        args.update(
            base=torch.empty(2, 3, output_features, device="meta", dtype=torch.bfloat16),
            update_gate=torch.empty(4, output_features, device="meta", dtype=torch.bfloat16),
        )

    kernels = torch.ops.piper_kernels
    if fmt == "convrot_int8":
        op = (
            kernels.convrot_int8_ffn.default
            if mode == "ffn"
            else kernels.convrot_int8_ffn_update_.default
        )
    else:
        op = kernels.nvfp4_ffn.default if mode == "ffn" else kernels.nvfp4_ffn_update_.default
    return op, args


@pytest.mark.parametrize("fmt", _FORMATS)
@pytest.mark.parametrize("activation", _ACTIVATIONS)
@pytest.mark.parametrize("mode", _MODES)
def test_fake_ffn_validates_projection_metadata(
    fmt: _Format, activation: _Activation, mode: _Mode
) -> None:
    with FakeTensorMode():
        op, args = _case(fmt, activation, mode=mode)
        result = op(**args)  # type: ignore[operator]
        if mode != "ffn":
            assert result is None
        else:
            assert isinstance(result, torch.Tensor)
            assert result.shape == (2, 3, 32)

        scale = args["down_weight_scale"]
        assert isinstance(scale, torch.Tensor)
        with pytest.raises(ValueError, match="scale"):
            op(**{**args, "down_weight_scale": scale.to(torch.bfloat16)})  # type: ignore[operator]
        with pytest.raises(ValueError, match="chunk_rows"):
            op(**{**args, "chunk_rows": 0})  # type: ignore[operator]
        with pytest.raises(ValueError, match="activation_fn"):
            op(**{**args, "activation_fn": "silu"})  # type: ignore[operator]


@pytest.mark.parametrize("fmt", _FORMATS)
@pytest.mark.parametrize("activation", _ACTIVATIONS)
@pytest.mark.parametrize("mode", _MODES)
def test_fake_ffn_rejects_noncontiguous_input(
    fmt: _Format, activation: _Activation, mode: _Mode
) -> None:
    with FakeTensorMode():
        op, args = _case(fmt, activation, mode=mode)
        noncontiguous = torch.empty(2, 3, 256, device="meta", dtype=torch.bfloat16).transpose(0, 1)
        with pytest.raises(ValueError, match="contiguous"):
            op(**{**args, "input": noncontiguous})  # type: ignore[operator]


@pytest.mark.parametrize("fmt", ["convrot_int8", "nvfp4"])
@pytest.mark.parametrize("mode", _MODES)
def test_fake_ffn_validates_activation_gate_pairing(fmt: _Format, mode: _Mode) -> None:
    with FakeTensorMode():
        gelu_op, gelu_args = _case(fmt, "gelu_tanh", mode=mode)
        with pytest.raises(ValueError, match="gate"):
            gelu_op(  # type: ignore[operator]
                **{**gelu_args, "gate_weight_qdata": gelu_args["up_weight_qdata"]}
            )

        swiglu_op, swiglu_args = _case(fmt, "swiglu", mode=mode)
        with pytest.raises(ValueError, match="gate"):
            swiglu_op(**{**swiglu_args, "gate_weight_qdata": None})  # type: ignore[operator]


@pytest.mark.parametrize("activation", _ACTIVATIONS)
@pytest.mark.parametrize("mode", _MODES)
@pytest.mark.parametrize(
    ("input_features", "intermediate_features", "match"),
    [(80, 64, "source features"), (256, 80, "activated features")],
)
def test_fake_convrot_nvfp4_validates_rotation_divisibility(
    activation: _Activation,
    mode: _Mode,
    input_features: int,
    intermediate_features: int,
    match: str,
) -> None:
    with FakeTensorMode():
        op, args = _case(
            "convrot_nvfp4",
            activation,
            mode=mode,
            input_features=input_features,
            intermediate_features=intermediate_features,
        )
        with pytest.raises(ValueError, match=match):
            op(**args)  # type: ignore[operator]


@pytest.mark.parametrize("fmt", _FORMATS)
@pytest.mark.parametrize("activation", _ACTIVATIONS)
def test_fake_update_validates_output_base_and_pairing(
    fmt: _Format, activation: _Activation
) -> None:
    with FakeTensorMode():
        op, gated_args = _case(fmt, activation, mode="gated_updates")
        invalid = torch.empty(2, 3, 32, device="meta", dtype=torch.float16)
        with pytest.raises(ValueError, match="reusable update"):
            op(**{**gated_args, "output": invalid})  # type: ignore[operator]
        with pytest.raises(ValueError, match="base"):
            op(**{**gated_args, "base": invalid})  # type: ignore[operator]
        with pytest.raises(ValueError, match="both be provided or both omitted"):
            op(**{**gated_args, "update_gate": None})  # type: ignore[operator]

        op, residual_args = _case(fmt, activation, mode="residual_add")
        with pytest.raises(ValueError, match="base"):
            op(**{**residual_args, "output": invalid})  # type: ignore[operator]


@pytest.mark.parametrize("fmt", ["convrot_int8", "nvfp4"])
def test_update_op_mutates_only_output_and_shares_ffn_argument_names(fmt: str) -> None:
    ensure_ffn_ops(cast(Literal["convrot_int8", "nvfp4"], fmt))
    kernels = torch.ops.piper_kernels
    plain_op = (
        kernels.convrot_int8_ffn.default if fmt == "convrot_int8" else kernels.nvfp4_ffn.default
    )
    update_op = (
        kernels.convrot_int8_ffn_update_.default
        if fmt == "convrot_int8"
        else kernels.nvfp4_ffn_update_.default
    )
    plain_schema = plain_op._schema
    update_schema = update_op._schema
    plain_names = {arg.name for arg in plain_schema.arguments}
    update_names = {arg.name for arg in update_schema.arguments}
    assert plain_names <= update_names
    assert update_names - plain_names == {
        "output",
        "base",
        "update_gate",
        "ffn_gate",
        "gate_indices",
        "python_indexing",
    }
    assert [
        arg.name
        for arg in update_schema.arguments
        if arg.alias_info is not None and arg.alias_info.is_write
    ] == ["output"]


def _gelu_tanh_node(
    graph: torch.fx.Graph,
    up: torch.fx.Node,
    rows: int,
    intermediate_features: int,
) -> torch.fx.Node:
    p = graph.call_function(torch.ops.prims.convert_element_type.default, (up, torch.float32))
    p.meta["val"] = torch.empty(
        (1, rows, intermediate_features), device="cuda:0", dtype=torch.float32
    )
    sq = graph.call_function(torch.ops.aten.mul.Tensor, (p, p))
    sq.meta["val"] = p.meta["val"]
    cb = graph.call_function(torch.ops.aten.mul.Tensor, (sq, p))
    cb.meta["val"] = p.meta["val"]
    kcb = graph.call_function(torch.ops.aten.mul.Tensor, (cb, 0.044715))
    kcb.meta["val"] = p.meta["val"]
    inn = graph.call_function(torch.ops.aten.add.Tensor, (p, kcb))
    inn.meta["val"] = p.meta["val"]
    sc = graph.call_function(torch.ops.aten.mul.Tensor, (inn, math.sqrt(2.0 / math.pi)))
    sc.meta["val"] = p.meta["val"]
    th = graph.call_function(torch.ops.aten.tanh.default, (sc,))
    th.meta["val"] = p.meta["val"]
    sh = graph.call_function(torch.ops.aten.add.Tensor, (th, 1.0))
    sh.meta["val"] = p.meta["val"]
    hf = graph.call_function(torch.ops.aten.mul.Tensor, (p, 0.5))
    hf.meta["val"] = p.meta["val"]
    g0 = graph.call_function(torch.ops.aten.mul.Tensor, (hf, sh))
    g0.meta["val"] = p.meta["val"]
    activated = graph.call_function(
        torch.ops.prims.convert_element_type.default, (g0, torch.bfloat16)
    )
    activated.meta["val"] = up.meta["val"]
    return activated


def _add_residual_copy_node(
    graph: torch.fx.Graph,
    down: torch.fx.Node,
    rows: int,
    output_features: int | torch.SymInt,
) -> None:
    def ph(name: str, shape: tuple[object, ...], dtype: torch.dtype) -> torch.fx.Node:
        node = graph.placeholder(name)
        node.meta["val"] = torch.empty(shape, device="cuda:0", dtype=dtype)  # type: ignore[arg-type]
        return node

    base = ph("base", (1, rows, output_features), torch.bfloat16)
    gt = ph("gt", (4, output_features), torch.bfloat16)
    gi = ph("gi", (rows,), torch.int64)
    sel = graph.call_function(torch.ops.aten.index_select.default, (gt, 0, gi))
    sel.meta["val"] = torch.empty((rows, output_features), device="cuda:0", dtype=torch.bfloat16)  # type: ignore[arg-type]
    scaled = graph.call_function(torch.ops.aten.mul.Tensor, (sel, down))
    scaled.meta["val"] = down.meta["val"]
    added = graph.call_function(torch.ops.aten.add.Tensor, (base, scaled))
    added.meta["val"] = base.meta["val"]
    graph.call_function(torch.ops.aten.copy_.default, (base, added))
    graph.output(None)


def _compiled_chunk_rows(
    fmt: Literal["convrot_int8", "nvfp4"],
    activation: _Activation,
    *,
    rows: int,
    input_features: int | torch.SymInt,
    intermediate_features: int,
    output_features: int | torch.SymInt,
    adds_residual: bool,
    mode: FakeTensorMode | None = None,
) -> int:
    if fmt == "convrot_int8":
        ensure_convrot_int8_linear_ops()
    else:
        ensure_nvfp4_linear_ops()
    graph = torch.fx.Graph()
    active_mode = FakeTensorMode() if mode is None else mode
    with active_mode:

        def ph(name: str, shape: tuple[object, ...], dtype: torch.dtype) -> torch.fx.Node:
            node = graph.placeholder(name)
            node.meta["val"] = torch.empty(shape, device="cuda:0", dtype=dtype)  # type: ignore[arg-type]
            return node

        x = ph("x", (1, rows, input_features), torch.bfloat16)

        def linear(
            name: str, src: torch.fx.Node, in_f: int | torch.SymInt, out_f: int | torch.SymInt
        ) -> torch.fx.Node:
            if fmt == "convrot_int8":
                wq = ph(f"{name}_wq", (out_f, in_f), torch.int8)
                ws = ph(f"{name}_ws", (out_f, 1), torch.float32)
                node = graph.call_function(
                    torch.ops.piper_kernels.convrot_int8_linear.default,
                    (src, wq, ws, None, 64),
                )
            else:
                half_in = in_f // 2
                scale_shape = (
                    nvfp4_scale_shape(cast(int, out_f), cast(int, in_f))
                    if isinstance(in_f, int) and isinstance(out_f, int)
                    else (nvfp4_scale_shape(cast(int, out_f), 64)[0], (in_f // 64) * 16)
                )
                wq = ph(f"{name}_wq", (out_f, half_in), torch.uint8)
                ws = ph(f"{name}_ws", scale_shape, torch.float8_e4m3fn)
                node = graph.call_function(
                    torch.ops.piper_kernels.nvfp4_linear.default,
                    (src, wq, ws, None, None, None, True, False),
                )
            node.meta["val"] = torch.empty((1, rows, out_f), device="cuda:0", dtype=torch.bfloat16)  # type: ignore[arg-type]
            return node

        up = linear("up", x, input_features, intermediate_features)
        if activation == "swiglu":
            gate = linear("gate", x, input_features, intermediate_features)
            silu = graph.call_function(torch.ops.aten.silu.default, (gate,))
            silu.meta["val"] = gate.meta["val"]
            activated = graph.call_function(torch.ops.aten.mul.Tensor, (up, silu))
            activated.meta["val"] = up.meta["val"]
        else:
            activated = _gelu_tanh_node(graph, up, rows, intermediate_features)

        down = linear("down", activated, intermediate_features, output_features)
        if adds_residual:
            _add_residual_copy_node(graph, down, rows, output_features)
        else:
            graph.output(down)

        passes = compile_options(linear=False, residual_updates=adds_residual, ffn=True)[
            "post_grad_custom_pre_pass"
        ]
        assert isinstance(passes, tuple)
        for compiler_pass in passes:
            compiler_pass(graph, is_inference=True)

    kernels = torch.ops.piper_kernels
    if adds_residual:
        target = (
            kernels.convrot_int8_ffn_update_.default
            if fmt == "convrot_int8"
            else kernels.nvfp4_ffn_update_.default
        )
        node = next(
            n
            for n in graph.nodes
            if n.op == "call_function"
            and n.target is torch.ops.higher_order.auto_functionalized
            and n.args[0] is target
        )
        return cast(int, node.kwargs["chunk_rows"])
    target = (
        kernels.convrot_int8_ffn.default if fmt == "convrot_int8" else kernels.nvfp4_ffn.default
    )
    node = next(n for n in graph.nodes if n.op == "call_function" and n.target is target)
    return cast(int, node.args[10 if fmt == "convrot_int8" else 18])


@pytest.mark.parametrize("activation", _ACTIVATIONS)
@pytest.mark.parametrize(
    ("output_features", "adds_residual"),
    [(5_120, False), (16_384, True), (32_768, True)],
)
def test_convrot_int8_chunk_rows_bounds_workspace(
    monkeypatch: pytest.MonkeyPatch,
    activation: _Activation,
    output_features: int,
    adds_residual: bool,
) -> None:
    mock_triton_driver(monkeypatch, backend="cuda", arch=120)
    mock_cuda_target(monkeypatch, (12, 0))
    rows = _compiled_chunk_rows(
        "convrot_int8",
        activation,
        rows=100_000,
        input_features=5_120,
        intermediate_features=13_824,
        output_features=output_features,
        adds_residual=adds_residual,
    )
    projection_features = (2 if activation == "swiglu" else 1) * 13_824
    projected_output_bytes = (
        output_features * torch.bfloat16.itemsize
        if adds_residual and output_features > projection_features
        else 0
    )
    bytes_per_row = (
        projection_features * torch.bfloat16.itemsize
        + 13_824
        + torch.float32.itemsize
        + projected_output_bytes
    )
    limit = 512 * 1_024**2
    assert rows % 128 == 0
    assert rows * bytes_per_row <= limit
    assert (rows + 128) * bytes_per_row > limit

    # Ultra-wide intermediates clamp cleanly to the 128-row granularity floor.
    assert (
        _compiled_chunk_rows(
            "convrot_int8",
            activation,
            rows=100_000,
            input_features=5_120,
            intermediate_features=2_097_152,
            output_features=5_120,
            adds_residual=False,
        )
        == 128
    )

    # Symbolic feature widths fall back to DEFAULT_CHUNK_ROWS (4,096).
    shape_env = ShapeEnv()
    sym_mode = FakeTensorMode(shape_env=shape_env)
    sym_width = shape_env.create_unbacked_symint()
    assert (
        _compiled_chunk_rows(
            "convrot_int8",
            activation,
            rows=1_024,
            input_features=sym_width,
            intermediate_features=1_024,
            output_features=sym_width,
            adds_residual=False,
            mode=sym_mode,
        )
        == _INT8_DEFAULT_CHUNK_ROWS
    )


def _nvfp4_prepared_bytes_per_row(features: int) -> int:
    rows = _SCALE_ROW_TILE
    qdata_shape = _qdata_shape(rows, features)
    scale_shape = nvfp4_scale_shape(rows, features)
    return (math.prod(qdata_shape) + math.prod(scale_shape)) // rows


@pytest.mark.parametrize("activation", _ACTIVATIONS)
@pytest.mark.parametrize(
    ("input_features", "intermediate_features", "output_features", "adds_residual"),
    [
        (5_120, 13_824, 5_120, False),
        (80, 144, 192, True),
        (80, 144, 320, True),
        (512, 256, 256, False),
    ],
)
def test_nvfp4_chunk_rows_bounds_workspace(
    monkeypatch: pytest.MonkeyPatch,
    activation: _Activation,
    input_features: int,
    intermediate_features: int,
    output_features: int,
    adds_residual: bool,
) -> None:
    mock_triton_driver(monkeypatch, backend="cuda", arch=120)
    mock_cuda_target(monkeypatch, (12, 0))
    rows = _compiled_chunk_rows(
        "nvfp4",
        activation,
        rows=100_000,
        input_features=input_features,
        intermediate_features=intermediate_features,
        output_features=output_features,
        adds_residual=adds_residual,
    )
    projection_features = (2 if activation == "swiglu" else 1) * intermediate_features
    projected_output_bytes = (
        output_features * torch.bfloat16.itemsize
        if adds_residual and output_features > projection_features
        else 0
    )
    bytes_per_row = (
        max(
            _nvfp4_prepared_bytes_per_row(input_features),
            _nvfp4_prepared_bytes_per_row(intermediate_features),
        )
        + projection_features * torch.bfloat16.itemsize
        + projected_output_bytes
    )
    limit = 256 * 1_024**2
    assert rows % 128 == 0
    assert rows * bytes_per_row <= limit
    assert (rows + 128) * bytes_per_row > limit

    # Ultra-wide intermediates clamp cleanly to the 128-row granularity floor.
    assert (
        _compiled_chunk_rows(
            "nvfp4",
            activation,
            rows=100_000,
            input_features=input_features,
            intermediate_features=2_097_152,
            output_features=output_features,
            adds_residual=False,
        )
        == 128
    )

    # Symbolic feature widths fall back to DEFAULT_CHUNK_ROWS (1,536).
    shape_env = ShapeEnv()
    sym_mode = FakeTensorMode(shape_env=shape_env)
    sym_tile = shape_env.create_unbacked_symint()
    assert (
        _compiled_chunk_rows(
            "nvfp4",
            activation,
            rows=1_024,
            input_features=64 * sym_tile,
            intermediate_features=1_024,
            output_features=256,
            adds_residual=False,
            mode=sym_mode,
        )
        == _NVFP4_DEFAULT_CHUNK_ROWS
    )


def test_ffn_package_and_compile_options_are_triton_and_extra_free() -> None:
    script = """
import builtins
import importlib.util
import sys

original_import = builtins.__import__
original_find_spec = importlib.util.find_spec
blocked = ("triton", "torchao")

def guarded_import(name, *args, **kwargs):
    if any(name == pkg or name.startswith(pkg + ".") for pkg in blocked):
        raise ModuleNotFoundError(f"{name} intentionally unavailable", name=name)
    return original_import(name, *args, **kwargs)

def guarded_find_spec(name, *args, **kwargs):
    if any(name == pkg or name.startswith(pkg + ".") for pkg in blocked):
        return None
    return original_find_spec(name, *args, **kwargs)

builtins.__import__ = guarded_import
importlib.util.find_spec = guarded_find_spec

import piper_kernels
import piper_kernels.fusions.ffn as ffn_pkg
assert "piper_kernels.fusions.ffn._compile" not in sys.modules
assert "piper_kernels.fusions.ffn._convrot_int8" not in sys.modules
assert "piper_kernels.fusions.ffn._nvfp4" not in sys.modules

options = piper_kernels.compile_options(ffn=True)
assert "post_grad_custom_pre_pass" in options
assert "piper_kernels.fusions.ffn._compile" not in sys.modules
assert "piper_kernels.fusions.ffn._convrot_int8" not in sys.modules
assert "piper_kernels.fusions.ffn._nvfp4" not in sys.modules
assert "piper_kernels.linear.convrot" not in sys.modules
assert "piper_kernels.linear.nvfp4" not in sys.modules
assert "triton" not in sys.modules
assert "torchao" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", script], check=True, timeout=60)


def test_plain_nvfp4_graph_folding_does_not_register_convrot() -> None:
    script = """
import sys
import torch
from _accelerators import ensure_nvfp4_linear_ops
from torch._subclasses.fake_tensor import FakeTensorMode
from piper_kernels import compile_options

ensure_nvfp4_linear_ops()
options = compile_options(ffn=True)
compiler_pass = options["post_grad_custom_pre_pass"][0]
assert "piper_kernels.linear.convrot" not in sys.modules

def scale_shape(rows, features):
    return ((rows + 127) // 128 * 32, (features + 63) // 64 * 16)

with FakeTensorMode():
    graph = torch.fx.Graph()
    def ph(name, shape, dtype):
        node = graph.placeholder(name)
        node.meta["val"] = torch.empty(shape, dtype=dtype, device="meta")
        return node

    def linear(name, src, in_f, out_f):
        wq = ph(f"{name}_q", (out_f, in_f // 2), torch.uint8)
        ws = ph(f"{name}_s", scale_shape(out_f, in_f), torch.float8_e4m3fn)
        node = graph.call_function(
            torch.ops.piper_kernels.nvfp4_linear.default,
            (src, wq, ws, None, None, None, True, False),
        )
        node.meta["val"] = torch.empty(16, out_f, dtype=torch.bfloat16, device="meta")
        return node

    x = ph("x", (16, 64), torch.bfloat16)
    gate = linear("gate", x, 64, 128)
    val = linear("val", x, 64, 128)
    silu = graph.call_function(torch.ops.aten.silu.default, (gate,))
    silu.meta["val"] = torch.empty(16, 128, dtype=torch.bfloat16, device="meta")
    mul = graph.call_function(torch.ops.aten.mul.Tensor, (val, silu))
    mul.meta["val"] = torch.empty(16, 128, dtype=torch.bfloat16, device="meta")
    down = linear("down", mul, 128, 64)
    graph.output(down)

    compiler_pass(graph, is_inference=True)
    targets = [n.target for n in graph.nodes if n.op == "call_function"]
    assert torch.ops.piper_kernels.nvfp4_ffn.default in targets

assert not hasattr(torch.ops.piper_kernels, "convrot_int8_linear")
assert "piper_kernels.linear.convrot" not in sys.modules
assert "piper_kernels.fusions.ffn._convrot_int8" not in sys.modules
"""
    tests_dir = str(Path(__file__).resolve().parents[2])
    env = {**os.environ, "PYTHONPATH": tests_dir}
    subprocess.run([sys.executable, "-c", script], check=True, timeout=60, env=env)
