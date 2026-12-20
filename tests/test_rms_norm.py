"""Contract, numerical, strided, and compiler tests for generalized rms_norm."""

from __future__ import annotations

import math

import pytest
import torch
from _oracles import standard_dtype_tolerance
from _triton_inspection import capture_triton_launches
from torch._dynamo.testing import CompileCounterWithBackend
from torch._subclasses.fake_tensor import FakeTensorMode

from piper_kernels import _rms_norm as rms_norm_triton
from piper_kernels._rms_norm.reference import rms_norm_reference
from piper_kernels.attention import SparseIndexerKeyCache, update_sparse_indexer_keys_
from piper_kernels.collectives._collectives.reference import all_reduce_reference
from piper_kernels.ops import (
    Norm,
    NormGateType,
    gated_delta_net,
    hc_prepare,
    linear_projections,
    prepare_input,
    rms_norm,
)
from piper_kernels.weights import ConvRotInt8Tensor

rms_norm_kernel = rms_norm_triton.rms_norm_kernel

_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm")

_DEVICES = [
    pytest.param("cuda", marks=[pytest.mark.gpu, _gpu]),
]


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    ("dtype", "hidden_dim", "has_weight", "weight_offset", "gate_mode"),
    [
        pytest.param(torch.bfloat16, 64, False, 0.0, None, id="bf16-h64-weightless"),
        pytest.param(torch.bfloat16, 128, True, 0.0, None, id="bf16-h128-plain"),
        pytest.param(torch.bfloat16, 160, True, 1.0, None, id="bf16-h160-zero-centered"),
        pytest.param(torch.bfloat16, 2048, True, 0.0, "silu", id="bf16-h2048-gated-silu"),
        pytest.param(torch.bfloat16, 5120, True, 0.0, "sigmoid", id="bf16-h5120-gated-sigmoid"),
        pytest.param(torch.float16, 64, True, 1.0, None, id="fp16-h64-zero-centered"),
        pytest.param(torch.float16, 160, True, 0.0, "silu", id="fp16-h160-gated-silu"),
        pytest.param(torch.float16, 2048, False, 0.0, None, id="fp16-h2048-weightless"),
        pytest.param(torch.float16, 5120, True, 0.0, None, id="fp16-h5120-plain"),
        pytest.param(torch.float32, 128, True, 0.0, "sigmoid", id="fp32-h128-gated-sigmoid"),
        pytest.param(torch.float32, 2048, True, 1.0, None, id="fp32-h2048-zero-centered"),
        pytest.param(torch.float32, 5120, True, 0.0, "silu", id="fp32-h5120-gated-silu"),
    ],
)
def test_rms_norm_matches_reference(
    device: str,
    dtype: torch.dtype,
    hidden_dim: int,
    has_weight: bool,
    weight_offset: float,
    gate_mode: NormGateType | None,
) -> None:
    torch.manual_seed(401 + hidden_dim)
    x = torch.randn(2, 3, hidden_dim, device=device, dtype=dtype)
    weight = torch.randn(hidden_dim, device=device, dtype=dtype) if has_weight else None
    gate = torch.randn_like(x) if gate_mode is not None else None
    gate_type: NormGateType = gate_mode if gate_mode is not None else "silu"

    with torch.inference_mode():
        actual = rms_norm(
            x,
            weight,
            gate=gate,
            gate_type=gate_type,
            eps=1e-6,
            weight_offset=weight_offset,
        )
        expected = rms_norm_reference(
            x,
            weight,
            gate=gate,
            gate_type=gate_type,
            eps=1e-6,
            weight_offset=weight_offset,
        )
    rtol, atol = standard_dtype_tolerance(dtype)
    assert actual.dtype is dtype
    assert actual.device == x.device
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)


@pytest.mark.parametrize("device", _DEVICES)
def test_rms_norm_strided_packed_slices_and_fallbacks(device: str) -> None:
    torch.manual_seed(411)
    # 4-D non-contiguous view mimicking Q/K/V sliced from a packed projection [B, T, C_total].
    packed = torch.randn(2, 7, 16 * 128 + 32 * 128, device=device, dtype=torch.bfloat16)
    x_4d = packed[..., : 16 * 128].view(2, 7, 16, 128)
    gate_4d = packed[..., 16 * 128 : 32 * 128].view(2, 7, 16, 128)
    assert not x_4d.is_contiguous()
    w = torch.randn(128, device=device, dtype=torch.float32)

    # 1-D vector, 5-D non-collapsible strided view, and non-unit last-dim fallback.
    x_1d = torch.randn(128, device=device, dtype=torch.bfloat16)
    x_5d = torch.randn(2, 3, 2, 4, 128, device=device, dtype=torch.bfloat16).transpose(1, 3)
    x_last_strided = torch.randn(2, 5, 256, device=device, dtype=torch.bfloat16)[..., ::2]

    with torch.inference_mode():
        for inp, gate in (
            (x_4d, gate_4d),
            (x_1d, None),
            (x_5d, None),
            (x_last_strided, None),
            (torch._neg_view(x_4d), torch._neg_view(gate_4d)),
        ):
            actual = rms_norm(inp, w, gate=gate, gate_type="sigmoid")
            expected = rms_norm_reference(inp, w, gate=gate, gate_type="sigmoid")
            torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("device", _DEVICES)
def test_rms_norm_compile_fullgraph_dynamic(device: str) -> None:
    torch.compiler.reset()
    w = torch.randn(128, device=device, dtype=torch.bfloat16)

    def run(inp: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        return rms_norm(inp, w, gate=gate, gate_type="sigmoid")

    backend = "inductor" if device == "cuda" else "aot_eager"
    counter = CompileCounterWithBackend(backend)
    compiled = torch.compile(run, backend=counter, fullgraph=True, dynamic=True)

    with torch.no_grad():
        for shape in ((2, 5, 32, 128), (3, 7, 32, 128)):
            x = torch.randn(shape, device=device, dtype=torch.bfloat16)
            g = torch.randn(shape, device=device, dtype=torch.bfloat16)
            actual = compiled(x, g)
            expected = rms_norm_reference(x, w, gate=g, gate_type="sigmoid")
            torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)
    assert counter.frame_count == 1

    torch.compiler.reset()
    compiled_neg = torch.compile(
        lambda inp, gate: rms_norm(
            torch._neg_view(inp), w, gate=torch._neg_view(gate), gate_type="sigmoid"
        ),
        backend=backend,
        fullgraph=True,
    )
    with torch.no_grad():
        x_n = torch.randn(2, 4, 16, 128, device=device, dtype=torch.bfloat16)
        g_n = torch.randn(2, 4, 16, 128, device=device, dtype=torch.bfloat16)
        torch.testing.assert_close(
            compiled_neg(x_n, g_n),
            rms_norm_reference(-x_n, w, gate=-g_n, gate_type="sigmoid"),
            rtol=1e-2,
            atol=1e-2,
        )


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    ("dtype", "hidden_dim", "has_weight", "weight_offset", "gate_mode"),
    [
        pytest.param(torch.bfloat16, 64, False, 0.0, None, id="bf16-h64-weightless"),
        pytest.param(torch.bfloat16, 160, True, 0.0, None, id="bf16-h160-plain"),
        pytest.param(torch.bfloat16, 2048, True, 1.0, None, id="bf16-h2048-zero-centered"),
        pytest.param(torch.bfloat16, 5120, True, 0.0, "silu", id="bf16-h5120-gated-silu"),
        pytest.param(torch.bfloat16, 9216, True, 0.0, "sigmoid", id="bf16-h9216-gated-sigmoid"),
        pytest.param(torch.bfloat16, 9216, False, 0.0, None, id="bf16-h9216-weightless"),
        pytest.param(torch.float16, 160, True, 1.0, None, id="fp16-h160-zero-centered"),
        pytest.param(torch.float16, 2048, True, 0.0, "sigmoid", id="fp16-h2048-gated-sigmoid"),
        pytest.param(torch.float16, 9216, True, 0.0, "silu", id="fp16-h9216-gated-silu"),
        pytest.param(torch.float32, 64, True, 0.0, "silu", id="fp32-h64-gated-silu"),
        pytest.param(torch.float32, 5120, True, 1.0, None, id="fp32-h5120-zero-centered"),
        pytest.param(torch.float32, 9216, True, 0.0, None, id="fp32-h9216-plain"),
    ],
)
def test_rms_norm_residual_matches_reference(
    device: str,
    dtype: torch.dtype,
    hidden_dim: int,
    has_weight: bool,
    weight_offset: float,
    gate_mode: NormGateType | None,
) -> None:
    torch.manual_seed(501 + hidden_dim)
    x = torch.randn(2, 3, hidden_dim, device=device, dtype=dtype)
    x_orig = x.clone()
    residual = torch.randn_like(x)
    residual_ref = residual.clone()
    weight = torch.randn(hidden_dim, device=device, dtype=dtype) if has_weight else None
    gate = torch.randn_like(x) if gate_mode is not None else None
    gate_type: NormGateType = gate_mode if gate_mode is not None else "silu"

    with torch.inference_mode():
        actual = rms_norm(
            x,
            weight,
            gate=gate,
            gate_type=gate_type,
            eps=1e-6,
            weight_offset=weight_offset,
            residual=residual,
        )
        expected = rms_norm_reference(
            x,
            weight,
            gate=gate,
            gate_type=gate_type,
            eps=1e-6,
            weight_offset=weight_offset,
            residual=residual_ref,
        )
    rtol, atol = standard_dtype_tolerance(dtype)
    assert actual.dtype is dtype
    assert actual.device == x.device
    torch.testing.assert_close(x, x_orig, rtol=0.0, atol=0.0)
    torch.testing.assert_close(residual, residual_ref, rtol=0.0, atol=0.0)
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)


@pytest.mark.parametrize("device", _DEVICES)
def test_rms_norm_residual_strided_alias_and_fallbacks(device: str) -> None:
    torch.manual_seed(511)
    # 4-D non-contiguous view mimicking packed slices [B, T, H, D].
    packed = torch.randn(2, 7, 16 * 128 + 32 * 128, device=device, dtype=torch.bfloat16)
    x_4d = packed[..., : 16 * 128].view(2, 7, 16, 128)
    gate_4d = packed[..., 16 * 128 : 32 * 128].view(2, 7, 16, 128)
    res_buf = torch.randn(2, 7, 32 * 128, device=device, dtype=torch.bfloat16)
    res_4d = res_buf[..., : 16 * 128].view(2, 7, 16, 128)
    assert not x_4d.is_contiguous()
    assert not res_4d.is_contiguous()
    w = torch.randn(128, device=device, dtype=torch.float32)

    # 1-D vector, 5-D non-collapsible strided view, non-unit last-dim fallback, and neg x view.
    x_1d = torch.randn(128, device=device, dtype=torch.bfloat16)
    res_1d = torch.randn_like(x_1d)
    x_5d = torch.randn(2, 3, 2, 4, 128, device=device, dtype=torch.bfloat16).transpose(1, 3)
    res_5d = torch.randn(2, 3, 2, 4, 128, device=device, dtype=torch.bfloat16).transpose(1, 3)
    x_last_strided = torch.randn(2, 5, 256, device=device, dtype=torch.bfloat16)[..., ::2]
    res_last_strided = torch.randn(2, 5, 256, device=device, dtype=torch.bfloat16)[..., ::2]
    res_neg_x = torch.randn(2, 7, 16, 128, device=device, dtype=torch.bfloat16)

    with torch.inference_mode():
        for inp, res, gate in (
            (x_4d, res_4d, gate_4d),
            (x_1d, res_1d, None),
            (x_5d, res_5d, None),
            (x_last_strided, res_last_strided, None),
            (torch._neg_view(x_4d), res_neg_x, torch._neg_view(gate_4d)),
        ):
            res_ref = res.clone()
            actual = rms_norm(inp, w, gate=gate, gate_type="sigmoid", residual=res)
            expected = rms_norm_reference(inp, w, gate=gate, gate_type="sigmoid", residual=res_ref)
            torch.testing.assert_close(res, res_ref, rtol=0.0, atol=0.0)
            torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)

        # Identical alias (residual is x) across single-pass and two-pass widths.
        for dim in (128, 9216):
            alias_x = torch.randn(2, 3, dim, device=device, dtype=torch.bfloat16)
            alias_ref = alias_x.clone()
            alias_w = torch.randn(dim, device=device, dtype=torch.bfloat16)
            actual_a = rms_norm(alias_x, alias_w, weight_offset=1.0, residual=alias_x)
            expected_a = rms_norm_reference(
                alias_ref, alias_w, weight_offset=1.0, residual=alias_ref
            )
            torch.testing.assert_close(alias_x, alias_ref, rtol=0.0, atol=0.0)
            torch.testing.assert_close(actual_a, expected_a, rtol=1e-2, atol=1e-2)

        # Non-overlapping interleaved strided views succeed on both CPU and GPU.
        inter_buf = torch.randn(64, device=device, dtype=torch.bfloat16)
        for inter_shape, inter_strides in (
            ((3, 2), (2, 3)),
            ((3, 2, 4), (8, 12, 1)),
            ((2, 2, 2), (2, 3, 6)),
        ):
            res_inter = torch.as_strided(inter_buf, inter_shape, inter_strides)
            res_inter_ref = res_inter.clone()
            x_inter = torch.randn(inter_shape, device=device, dtype=torch.bfloat16)
            w_inter = torch.randn(inter_shape[-1], device=device, dtype=torch.bfloat16)
            out_inter = rms_norm(x_inter, w_inter, residual=res_inter)
            exp_inter = rms_norm_reference(x_inter, w_inter, residual=res_inter_ref)
            torch.testing.assert_close(res_inter, res_inter_ref, rtol=0.0, atol=0.0)
            torch.testing.assert_close(out_inter, exp_inter, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("device", _DEVICES)
def test_rms_norm_residual_compile_fullgraph_dynamic(device: str) -> None:
    dims = (128, 5120, 9216) if device == "cuda" else (128,)
    backend = "inductor" if device == "cuda" else "aot_eager"
    for dim in dims:
        torch.compiler.reset()
        w = torch.randn(dim, device=device, dtype=torch.bfloat16)

        def run(inp: torch.Tensor, res: torch.Tensor, w_: torch.Tensor = w) -> torch.Tensor:
            return rms_norm(inp, w_, weight_offset=1.0, residual=res)

        counter = CompileCounterWithBackend(backend)
        compiled = torch.compile(run, backend=counter, fullgraph=True, dynamic=True)

        with torch.no_grad():
            for shape in ((2, 3, dim), (3, 5, dim)):
                x = torch.randn(shape, device=device, dtype=torch.bfloat16)
                x_orig = x.clone()
                res = torch.randn(shape, device=device, dtype=torch.bfloat16)
                res_ref = res.clone()
                actual = compiled(x, res)
                expected = rms_norm_reference(x, w, weight_offset=1.0, residual=res_ref)
                torch.testing.assert_close(x, x_orig, rtol=0.0, atol=0.0)
                torch.testing.assert_close(res, res_ref, rtol=0.0, atol=0.0)
                torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)
        assert counter.frame_count == 1

    # Verify residual=None never falsely marks x as mutated under torch.compile.
    torch.compiler.reset()
    w0 = torch.randn(128, device=device, dtype=torch.bfloat16)
    counter_ro = CompileCounterWithBackend(backend)
    compiled_ro = torch.compile(
        lambda inp: rms_norm(inp, w0, weight_offset=1.0),
        backend=counter_ro,
        fullgraph=True,
        dynamic=True,
    )
    with torch.no_grad():
        x_ro = torch.randn(2, 4, 128, device=device, dtype=torch.bfloat16)
        x_ro_orig = x_ro.clone()
        out_ro = compiled_ro(x_ro)
        torch.testing.assert_close(x_ro, x_ro_orig, rtol=0.0, atol=0.0)
        torch.testing.assert_close(
            out_ro, rms_norm_reference(x_ro, w0, weight_offset=1.0), rtol=1e-2, atol=1e-2
        )
    assert counter_ro.frame_count == 1


@pytest.mark.gpu
@_gpu
def test_rms_norm_cudagraph_and_noncurrent_device() -> None:
    shape = (2, 4, 48, 128)
    w = torch.randn(128, device="cuda", dtype=torch.bfloat16)
    static_x = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    static_g = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    static_h = torch.randn(shape, device="cuda", dtype=torch.bfloat16)

    with torch.inference_mode():
        _ = rms_norm(static_x, w, gate=static_g, gate_type="sigmoid")
        _ = rms_norm(static_x, w, gate=static_g, gate_type="sigmoid", residual=static_h.clone())
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            cg_out = rms_norm(static_x, w, gate=static_g, gate_type="sigmoid")
        graph_res = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph_res):
            cg_res_out = rms_norm(
                static_x, w, gate=static_g, gate_type="sigmoid", residual=static_h
            )

        new_x = torch.randn_like(static_x)
        new_g = torch.randn_like(static_g)
        new_h = torch.randn_like(static_h)
        static_x.copy_(new_x)
        static_g.copy_(new_g)
        static_h.copy_(new_h)
        graph.replay()
        graph_res.replay()
        torch.cuda.synchronize()
        ref = rms_norm_reference(new_x, w, gate=new_g, gate_type="sigmoid")
        torch.testing.assert_close(cg_out, ref, rtol=1e-2, atol=1e-2)
        h_ref = new_h.clone()
        res_ref = rms_norm_reference(new_x, w, gate=new_g, gate_type="sigmoid", residual=h_ref)
        torch.testing.assert_close(static_h, h_ref, rtol=0.0, atol=0.0)
        torch.testing.assert_close(cg_res_out, res_ref, rtol=1e-2, atol=1e-2)

    if torch.cuda.device_count() >= 2:
        with torch.cuda.device(0):
            dev1 = torch.device("cuda", 1)
            x1 = torch.randn(shape, device=dev1, dtype=torch.bfloat16)
            g1 = torch.randn(shape, device=dev1, dtype=torch.bfloat16)
            h1 = torch.randn(shape, device=dev1, dtype=torch.bfloat16)
            h1_ref = h1.clone()
            w1 = torch.randn(128, device=dev1, dtype=torch.bfloat16)
            with torch.inference_mode():
                y1 = rms_norm(x1, w1, gate=g1, gate_type="silu", residual=h1)
                y1_ref = rms_norm_reference(x1, w1, gate=g1, gate_type="silu", residual=h1_ref)
            assert torch.cuda.current_device() == 0
            assert y1.device == dev1
            torch.testing.assert_close(h1, h1_ref, rtol=0.0, atol=0.0)
            torch.testing.assert_close(y1, y1_ref, rtol=1e-2, atol=1e-2)


@pytest.mark.gpu
@_gpu
def test_rms_norm_autograd_and_empty_edges() -> None:
    x = torch.randn(2, 4, 64, device="cuda", dtype=torch.float32, requires_grad=True)
    w = torch.randn(64, device="cuda", dtype=torch.float32, requires_grad=True)
    g = torch.randn(2, 4, 64, device="cuda", dtype=torch.float32, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)
    w_ref = w.detach().clone().requires_grad_(True)
    g_ref = g.detach().clone().requires_grad_(True)

    rms_norm(x, w, gate=g, gate_type="sigmoid", weight_offset=1.0).sum().backward()
    rms_norm_reference(
        x_ref, w_ref, gate=g_ref, gate_type="sigmoid", weight_offset=1.0
    ).sum().backward()
    assert x.grad is not None
    assert x_ref.grad is not None
    assert w.grad is not None
    assert w_ref.grad is not None
    assert g.grad is not None
    assert g_ref.grad is not None
    torch.testing.assert_close(x.grad, x_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(w.grad, w_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(g.grad, g_ref.grad, rtol=1e-5, atol=1e-5)


@pytest.mark.gpu
@_gpu
def test_rms_norm_empty_edges_gpu() -> None:
    # Empty tensor edges (non-grad and residual).
    empty_y = rms_norm(torch.empty((2, 0, 128), device="cuda", dtype=torch.bfloat16))
    assert empty_y.shape == (2, 0, 128)
    assert not empty_y.requires_grad
    empty_x = torch.empty((2, 0, 64), device="cuda", dtype=torch.bfloat16)
    empty_h = torch.empty((2, 0, 64), device="cuda", dtype=torch.bfloat16)
    empty_w = torch.randn(64, device="cuda", dtype=torch.bfloat16)
    assert rms_norm(empty_x, empty_w, residual=empty_h).shape == (2, 0, 64)

    # Empty autograd connectivity on GPU.
    x_e = torch.empty((0, 64), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w_e = torch.randn(64, device="cuda", dtype=torch.float32, requires_grad=True)
    g_e = torch.empty((0, 64), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y_e = rms_norm(x_e, w_e, gate=g_e, gate_type="sigmoid")
    assert y_e.requires_grad
    assert y_e.grad_fn is not None
    y_e.sum().backward()
    assert x_e.grad is not None
    assert x_e.grad.shape == (0, 64)
    assert w_e.grad is not None
    torch.testing.assert_close(w_e.grad, torch.zeros_like(w_e))
    assert g_e.grad is not None
    assert g_e.grad.shape == (0, 64)

    w_only = torch.randn(64, device="cuda", dtype=torch.float32, requires_grad=True)
    y_w = rms_norm(torch.empty((0, 64), device="cuda", dtype=torch.float32), w_only)
    assert y_w.requires_grad
    assert y_w.grad_fn is not None
    y_w.sum().backward()
    assert w_only.grad is not None
    torch.testing.assert_close(w_only.grad, torch.zeros_like(w_only))

    x_d0 = torch.empty((2, 0), device="cuda", dtype=torch.float32, requires_grad=True)
    w_d0 = torch.empty((0,), device="cuda", dtype=torch.float32, requires_grad=True)
    y_d0 = rms_norm(x_d0, w_d0)
    assert y_d0.requires_grad
    y_d0.sum().backward()
    assert x_d0.grad is not None
    assert x_d0.grad.shape == (2, 0)
    assert w_d0.grad is not None
    assert w_d0.grad.shape == (0,)


def test_rms_norm_validation_meta_and_cpu_rejection() -> None:
    # Meta device propagation (with and without autograd).
    meta_y = rms_norm(torch.empty((2, 3, 128), device="meta", dtype=torch.bfloat16))
    assert meta_y.device.type == "meta"
    assert meta_y.shape == (2, 3, 128)
    assert not meta_y.requires_grad
    for meta_shape in ((2, 3, 64), (0, 64)):
        mx = torch.empty(meta_shape, device="meta", dtype=torch.float32, requires_grad=True)
        mw = torch.empty((64,), device="meta", dtype=torch.float32, requires_grad=True)
        my = rms_norm(mx, mw)
        assert my.device.type == "meta"
        assert my.shape == meta_shape
        assert my.requires_grad
        assert my.grad_fn is not None

    # Reference empty autograd connectivity stays covered on CPU.
    x_e = torch.empty((0, 64), dtype=torch.bfloat16, requires_grad=True)
    w_e = torch.randn(64, dtype=torch.float32, requires_grad=True)
    g_e = torch.empty((0, 64), dtype=torch.bfloat16, requires_grad=True)
    y_e = rms_norm_reference(x_e, w_e, gate=g_e, gate_type="sigmoid")
    y_e.sum().backward()
    assert w_e.grad is not None
    torch.testing.assert_close(w_e.grad, torch.zeros_like(w_e))

    # Validation errors.
    with pytest.raises(TypeError, match=r"torch\.Tensor"):
        rms_norm([1.0])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="weight_offset"):
        rms_norm(torch.randn(2, 64), None, weight_offset=1.0)
    with pytest.raises(ValueError, match="gate_type"):
        rms_norm(torch.randn(2, 64), gate=torch.randn(2, 64), gate_type="relu")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-negative"):
        rms_norm(torch.randn(2, 64), eps=-1e-6)
    with pytest.raises(ValueError, match="gate shape"):
        rms_norm(torch.randn(2, 64), gate=torch.randn(2, 32))

    # CPU runtime execution is rejected.
    with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
        rms_norm(torch.randn(2, 64), torch.ones(64))


def test_rms_norm_residual_validation_meta_and_cpu_rejection() -> None:
    x = torch.randn(4, 64, dtype=torch.bfloat16)
    h = torch.randn(4, 64, dtype=torch.bfloat16)
    h_orig = h.clone()
    h_version = h._version
    w = torch.randn(64, dtype=torch.bfloat16)

    # Meta edge propagates shape/dtype cleanly without a GPU.
    meta_x = torch.empty((2, 3, 128), device="meta", dtype=torch.bfloat16)
    meta_h = torch.empty((2, 3, 128), device="meta", dtype=torch.bfloat16)
    meta_y = rms_norm(meta_x, residual=meta_h)
    assert meta_y.device.type == "meta"
    assert meta_y.shape == (2, 3, 128)

    # Validation errors must never mutate residual.
    with pytest.raises(TypeError, match=r"torch\.Tensor"):
        rms_norm(x, w, residual=[1.0])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="residual shape"):
        rms_norm(x, w, residual=torch.randn(2, 64, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="residual dtype"):
        rms_norm(x, w, residual=torch.randn(4, 64, dtype=torch.float32))
    with pytest.raises(ValueError, match="negated or conjugated"):
        rms_norm(x, w, residual=torch._neg_view(h))
    with pytest.raises(ValueError, match="broadcast or negative strides"):
        rms_norm(x, w, residual=h[:1].expand(4, 64))

    # Autograd rejected whenever residual is supplied.
    with pytest.raises(RuntimeError, match="autograd"):
        rms_norm(x.clone().requires_grad_(True), w, residual=h)
    with pytest.raises(RuntimeError, match="autograd"):
        rms_norm(x, w, residual=h.clone().requires_grad_(True))
    with pytest.raises(RuntimeError, match="autograd"):
        rms_norm(x, w.clone().requires_grad_(True), residual=h)

    # Mutating an inference tensor outside inference_mode fails before mutation.
    with torch.inference_mode():
        inf_h = torch.randn(4, 64, dtype=torch.bfloat16)
    inf_h_orig = inf_h.clone()
    with pytest.raises(RuntimeError, match="InferenceMode"):
        rms_norm(x, w, residual=inf_h)
    torch.testing.assert_close(inf_h, inf_h_orig, rtol=0.0, atol=0.0)

    # CPU runtime execution is rejected before mutating residual.
    with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
        rms_norm(x, w, weight_offset=1.0, residual=h)
    torch.testing.assert_close(h, h_orig, rtol=0.0, atol=0.0)
    assert h._version == h_version


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    ("dtype", "num_groups", "hidden_dim", "weight_offset", "gate_mode", "with_residual"),
    [
        pytest.param(torch.bfloat16, 2, 2048, 0.0, None, False, id="bf16-g2-h2048-plain"),
        pytest.param(torch.bfloat16, 4, 2560, 1.0, None, True, id="bf16-g4-h2560-zero-res"),
        pytest.param(torch.bfloat16, 4, 5120, 1.0, "silu", True, id="bf16-g4-h5120-silu-res"),
        pytest.param(torch.bfloat16, 2, 9216, 0.0, "sigmoid", False, id="bf16-g2-h9216-sig"),
        pytest.param(torch.bfloat16, 2, 9216, 1.0, "silu", True, id="bf16-g2-h9216-silu-res"),
        pytest.param(torch.float16, 2, 2048, 1.0, "silu", True, id="fp16-g2-h2048-silu-res"),
        pytest.param(torch.float16, 4, 5120, 0.0, "sigmoid", False, id="fp16-g4-h5120-sig"),
        pytest.param(torch.float16, 2, 9216, 0.0, None, False, id="fp16-g2-h9216-plain"),
        pytest.param(torch.float32, 4, 2560, 0.0, "sigmoid", False, id="fp32-g4-h2560-sig"),
        pytest.param(torch.float32, 2, 9216, 1.0, None, True, id="fp32-g2-h9216-zero-res"),
    ],
)
def test_rms_norm_grouped_2d_weight_matches_reference(
    device: str,
    dtype: torch.dtype,
    num_groups: int,
    hidden_dim: int,
    weight_offset: float,
    gate_mode: NormGateType | None,
    with_residual: bool,
) -> None:
    torch.manual_seed(601 + num_groups * 100 + hidden_dim)
    x = torch.randn(2, 3, num_groups, hidden_dim, device=device, dtype=dtype)
    weight = torch.randn(num_groups, hidden_dim, device=device, dtype=dtype)
    gate = torch.randn_like(x) if gate_mode is not None else None
    res = torch.randn_like(x) if with_residual else None
    res_ref = res.clone() if res is not None else None
    with torch.inference_mode():
        y = rms_norm(
            x,
            weight,
            gate=gate,
            gate_type="silu" if gate_mode is None else gate_mode,
            eps=1e-6,
            weight_offset=weight_offset,
            residual=res,
        )
        y_ref = rms_norm_reference(
            x,
            weight,
            gate=gate,
            gate_type="silu" if gate_mode is None else gate_mode,
            eps=1e-6,
            weight_offset=weight_offset,
            residual=res_ref,
        )
    rtol, atol = standard_dtype_tolerance(dtype)
    torch.testing.assert_close(y, y_ref, rtol=rtol, atol=atol)
    if res is not None and res_ref is not None:
        torch.testing.assert_close(res, res_ref, rtol=rtol, atol=atol)


@pytest.mark.parametrize("device", _DEVICES)
def test_rms_norm_grouped_strided_and_autograd(device: str) -> None:
    torch.manual_seed(750)
    # Strided 2-D weight + strided input views + autograd on grouped weight.
    x_buf = torch.randn(2, 6, 4, 256, device=device, dtype=torch.bfloat16)
    x_strided = x_buf[:, ::2]
    w_buf = torch.randn(8, 512, device=device, dtype=torch.bfloat16)
    w_strided = w_buf[::2, ::2]
    with torch.inference_mode():
        y_s = rms_norm(x_strided, w_strided, weight_offset=1.0)
        y_s_ref = rms_norm_reference(x_strided, w_strided, weight_offset=1.0)
    torch.testing.assert_close(y_s, y_s_ref, rtol=1e-2, atol=1e-2)

    # Read-only grouped autograd preserves gradients for x and 2-D weight.
    xg = torch.randn(2, 4, 128, device=device, dtype=torch.float32, requires_grad=True)
    wg = torch.randn(4, 128, device=device, dtype=torch.float32, requires_grad=True)
    yg = rms_norm(xg, wg, weight_offset=1.0)
    yg.sum().backward()
    assert xg.grad is not None
    assert wg.grad is not None


@pytest.mark.parametrize("device", _DEVICES)
def test_rms_norm_grouped_compile_graph_and_device(device: str) -> None:
    torch.manual_seed(755)
    # Full-graph dynamic torch.compile for grouped 2-D weight + single-stream residual.
    torch.compiler.reset()
    counter = CompileCounterWithBackend("inductor")
    w_q4 = torch.randn(4, 2048, device=device, dtype=torch.bfloat16)

    def _grouped_norm(blk: torch.Tensor, res: torch.Tensor) -> torch.Tensor:
        return rms_norm(blk, w_q4, weight_offset=1.0, residual=res)

    compiled = torch.compile(_grouped_norm, backend=counter, fullgraph=True, dynamic=True)
    with torch.inference_mode():
        for m in (2, 5):
            bx = torch.randn(m, 4, 2048, device=device, dtype=torch.bfloat16)
            br = torch.randn(m, 4, 2048, device=device, dtype=torch.bfloat16)
            br_ref = br.clone()
            yc = compiled(bx, br)
            ye = _grouped_norm(bx, br_ref)
            torch.testing.assert_close(yc, ye, rtol=1e-2, atol=1e-2)
            torch.testing.assert_close(br, br_ref, rtol=1e-2, atol=1e-2)
    assert counter.frame_count == 1

    if torch.cuda.device_count() >= 2:
        with torch.cuda.device(0):
            dev1 = torch.device("cuda", 1)
            x1 = torch.randn(2, 4, 256, device=dev1, dtype=torch.bfloat16)
            w1 = torch.randn(4, 256, device=dev1, dtype=torch.bfloat16)
            with torch.inference_mode():
                y1 = rms_norm(x1, w1, weight_offset=1.0)
            assert torch.cuda.current_device() == 0
            assert y1.device == dev1


@pytest.mark.parametrize("device", _DEVICES)
def test_rms_norm_grouped_cudagraph_replay(device: str) -> None:
    torch.manual_seed(756)
    w_q4 = torch.randn(4, 2048, device=device, dtype=torch.bfloat16)

    def _grouped_norm(blk: torch.Tensor, res: torch.Tensor) -> torch.Tensor:
        return rms_norm(blk, w_q4, weight_offset=1.0, residual=res)

    with torch.inference_mode():
        gx = torch.randn(4, 4, 2048, device=device, dtype=torch.bfloat16)
        gr = torch.randn(4, 4, 2048, device=device, dtype=torch.bfloat16)
        _ = _grouped_norm(gx, gr.clone())
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            gy = _grouped_norm(gx, gr)
        nx = torch.randn_like(gx)
        nr = torch.randn_like(gr)
        nr_ref = nr.clone()
        gx.copy_(nx)
        gr.copy_(nr)
        graph.replay()
        torch.cuda.synchronize()
        ny_ref = _grouped_norm(nx, nr_ref)
        torch.testing.assert_close(gy, ny_ref, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(gr, nr_ref, rtol=1e-2, atol=1e-2)


def test_rms_norm_grouped_validation_meta_and_fake() -> None:
    x = torch.randn(2, 3, 4, 64, dtype=torch.bfloat16)
    res = torch.randn(2, 3, 4, 64, dtype=torch.bfloat16)
    res_orig = res.clone()
    w_2d = torch.randn(4, 64, dtype=torch.bfloat16)

    # Meta and FakeTensorMode propagation.
    meta_y = rms_norm(
        torch.empty((2, 3, 4, 64), device="meta", dtype=torch.bfloat16),
        torch.empty((4, 64), device="meta", dtype=torch.bfloat16),
        weight_offset=1.0,
        residual=torch.empty((2, 3, 4, 64), device="meta", dtype=torch.bfloat16),
    )
    assert meta_y.device.type == "meta"
    assert meta_y.shape == (2, 3, 4, 64)

    with FakeTensorMode():
        fake_y = rms_norm(
            torch.empty((2, 3, 4, 64), device="cuda", dtype=torch.bfloat16),
            torch.empty((4, 64), device="cuda", dtype=torch.bfloat16),
            residual=torch.empty((2, 3, 4, 64), device="cuda", dtype=torch.bfloat16),
        )
        assert fake_y.shape == (2, 3, 4, 64)

    # Validation errors must not mutate residual, and HC-only kwargs are rejected.
    with pytest.raises(ValueError, match="at least 2 dimensions"):
        rms_norm(torch.randn(64, dtype=torch.bfloat16), w_2d)
    with pytest.raises(ValueError, match="weight must have shape"):
        rms_norm(x, torch.randn(2, 64, dtype=torch.bfloat16))
    with pytest.raises(TypeError, match="residual_scale"):
        rms_norm(x, w_2d, residual=res, residual_scale=torch.ones(2, 3, 4))  # type: ignore[call-arg]
    torch.testing.assert_close(res, res_orig, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("hidden_dim", [2048, 9216], ids=["single-pass", "two-pass"])
def test_rms_norm_kernel_ttir_writes(device: str, hidden_dim: int) -> None:
    """Verify single/two-pass rms_norm_kernel reports exact TTIR write targets."""
    from torch._higher_order_ops.triton_kernel_wrap import (  # noqa: PLC0415
        identify_accessed_tensors,
    )

    dtype = torch.bfloat16
    x = torch.randn(2, hidden_dim, device=device, dtype=dtype)
    res = torch.randn(2, hidden_dim, device=device, dtype=dtype)
    y = torch.empty_like(x)
    single_pass = hidden_dim <= 8192
    base_kw: dict[str, object] = {
        **dict.fromkeys(("sx0", "sx1", "sr0", "sr1", "sw_group", "sw", "sg0", "sg1"), 0),
        **dict.fromkeys(("sx2", "sr2", "sg2", "sy_row", "hidden_dim"), hidden_dim),
        **dict.fromkeys(("n1", "n2", "num_groups"), 1),
        **dict.fromkeys(
            ("has_weight", "is_grouped_weight", "has_weight_offset", "has_gate", "gate_is_sigmoid"),
            False,
        ),
        "norm_before_gate": True,
        "x_ptr": x,
        "w_ptr": x,
        "gate_ptr": x,
        "y_ptr": y,
        "eps": 1e-6,
        "weight_offset": 0.0,
        "in_w_ptr": x,
        "in_sw": 1,
        "in_eps": 1e-6,
        "in_weight_offset": 0.0,
        "is_2d_strided": True,
        "single_pass": single_pass,
        "block_d": 2048 if single_pass else 1024,
    }
    in_w = torch.randn(hidden_dim, device=device, dtype=dtype)
    for has_res, has_in_norm, has_rms, store_out in (
        (False, False, True, True),
        (True, False, True, True),
        (True, True, True, True),
        (True, True, False, True),
        (True, True, False, False),
    ):
        kw = {
            **base_kw,
            "res_ptr": res if has_res else y,
            "y_ptr": y if store_out else res,
            "in_w_ptr": in_w if has_in_norm else x,
            "has_residual": has_res,
            "has_input_norm": has_in_norm,
            "has_input_norm_weight": has_in_norm,
            "has_rms_norm": has_rms,
            "store_out": store_out,
        }
        acc = identify_accessed_tensors(rms_norm_kernel, kw, {})
        writes = sorted(d.name for d in acc.read_writes.writes)
        expected = sorted((["res_ptr"] if has_res else []) + (["y_ptr"] if store_out else []))
        assert writes == expected


def test_norm_value_object_properties_equality_and_repr() -> None:
    """Verify frozen Norm API, defaults, equality/hashing, immutability, and zero-sync repr."""
    with pytest.raises(TypeError, match="Construct Norm via Norm\\.rms"):
        Norm()

    w = torch.ones(64, dtype=torch.bfloat16)
    b = torch.zeros(64, dtype=torch.bfloat16)
    g = torch.ones(2, 64, dtype=torch.bfloat16)

    n_default = Norm.rms()
    assert (n_default.name, n_default.is_gated) == ("rms", False)
    assert (n_default._weight, n_default._bias, n_default._gate) == (None, None, None)
    assert (
        n_default._eps_value,
        n_default._weight_offset_value,
        n_default._gate_type,
        n_default._norm_before_gate,
    ) == (
        1e-6,
        0.0,
        "silu",
        True,
    )
    assert repr(n_default) == "Norm.rms()"

    n_rms = Norm.rms(w)
    n_rms_explicit = Norm.rms(w, eps=1e-6, weight_offset=0.0)
    n_rms_none = Norm.rms(w, eps=None, weight_offset=None)
    assert n_rms == n_rms_explicit == n_rms_none
    assert hash(n_rms) == hash(n_rms_explicit) == hash(n_rms_none)
    assert {n_rms: 1}[n_rms_explicit] == 1
    assert n_rms != Norm.rms(w.clone())
    assert n_rms != Norm.layer(w)
    assert n_rms != "not a norm"

    n_gated = Norm.rms(
        w, eps=1e-5, weight_offset=1.0, gate=g, gate_type="sigmoid", norm_before_gate=False
    )
    assert (n_gated.name, n_gated.is_gated) == ("rms", True)
    assert (
        n_gated._eps_value,
        n_gated._weight_offset_value,
        n_gated._gate,
        n_gated._gate_type,
        n_gated._norm_before_gate,
    ) == (1e-5, 1.0, g, "sigmoid", False)
    assert n_gated == Norm.rms(
        w, eps=1e-5, weight_offset=1, gate=g, gate_type="sigmoid", norm_before_gate=False
    )
    assert hash(n_gated) == hash(
        Norm.rms(w, eps=1e-5, weight_offset=1, gate=g, gate_type="sigmoid", norm_before_gate=False)
    )
    r_gated = repr(n_gated)
    assert r_gated.startswith("Norm.rms(")
    for token in (
        "eps=1e-05",
        "weight_offset=1.0",
        "gate_type='sigmoid'",
        "norm_before_gate=False",
    ):
        assert token in r_gated

    n_layer = Norm.layer(w, b, eps=1e-5, weight_offset=0.5)
    assert (n_layer.name, n_layer.is_gated) == ("layer", False)
    assert (
        n_layer._weight,
        n_layer._bias,
        n_layer._eps_value,
        n_layer._weight_offset_value,
        n_layer._gate,
        n_layer._gate_type,
        n_layer._norm_before_gate,
    ) == (w, b, 1e-5, 0.5, None, "silu", True)
    assert repr(n_layer).startswith("Norm.layer(")

    meta_norm = Norm.layer(
        torch.empty(32, device="meta", dtype=torch.bfloat16),
        torch.empty(32, device="meta", dtype=torch.bfloat16),
    )
    assert "device='meta'" in repr(meta_norm)

    with pytest.raises(AttributeError, match="immutable"):
        n_rms.name = "layer"  # type: ignore[misc]
    with pytest.raises(AttributeError, match="immutable"):
        del n_rms._eps


def test_norm_factory_and_rms_norm_validation() -> None:
    """Verify Norm.rms, Norm.layer, and standalone rms_norm scalar/flag validation."""
    w = torch.ones(64, dtype=torch.bfloat16)
    g = torch.ones(2, 64, dtype=torch.bfloat16)

    with pytest.raises(TypeError, match="weight must be a Tensor or None"):
        Norm.rms([1.0])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="gate must be a Tensor or None"):
        Norm.rms(gate=1.0)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="weight must be a Tensor or None"):
        Norm.layer(1.0)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="bias must be a Tensor or None"):
        Norm.layer(bias=1.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="gate_type"):
        Norm.rms(gate_type="tanh")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="norm_before_gate must be a bool"):
        Norm.rms(gate=g, norm_before_gate=0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="norm_before_gate=False requires gate"):
        Norm.rms(w, norm_before_gate=False)
    for bad_eps in (-1e-6, math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match="eps"):
            Norm.rms(w, eps=bad_eps)
        with pytest.raises(ValueError, match="eps"):
            Norm.layer(w, eps=bad_eps)
    for bad_off in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match="weight_offset"):
            Norm.rms(w, weight_offset=bad_off)
        with pytest.raises(ValueError, match="weight_offset"):
            Norm.layer(w, weight_offset=bad_off)
    with pytest.raises(ValueError, match="weight_offset requires weight"):
        Norm.rms(weight_offset=1.0)
    with pytest.raises(ValueError, match="weight_offset requires weight"):
        Norm.layer(weight_offset=1.0)
    with pytest.raises(TypeError, match="eps"):
        Norm.rms(eps=True)
    with pytest.raises(TypeError, match="weight_offset"):
        Norm.rms(w, weight_offset=False)

    x_cpu = torch.randn(2, 64, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="norm_before_gate=False requires gate"):
        rms_norm(x_cpu, w, norm_before_gate=False)
    with pytest.raises(TypeError, match="norm_before_gate must be a bool"):
        rms_norm(x_cpu, w, gate=g, norm_before_gate=0)  # type: ignore[arg-type]


def test_norm_op_rejections_across_all_operators() -> None:
    """Verify all 6 migrated ops reject unsupported Norm kinds, gated norms, and QuantizedWeight."""
    w = torch.ones(64, dtype=torch.bfloat16)
    b = torch.zeros(64, dtype=torch.bfloat16)
    n_layer = Norm.layer(w, b, eps=1e-5, weight_offset=0.5)
    x_cpu = torch.randn(2, 64, dtype=torch.bfloat16)
    lin_w = torch.randn(32, 64, dtype=torch.bfloat16)
    w_q = ConvRotInt8Tensor.from_hp(torch.randn(64, 64, dtype=torch.bfloat16), group_size=64)
    q = torch.randn(1, 2, 2, 16, dtype=torch.bfloat16)
    k = torch.randn(1, 2, 2, 16, dtype=torch.bfloat16)
    v = torch.randn(1, 2, 2, 16, dtype=torch.bfloat16)
    beta = torch.randn(1, 2, 2, dtype=torch.float32)
    hc_x = torch.randn(2, 4, 64, dtype=torch.bfloat16)
    hc_dw = torch.randn(8, 256, dtype=torch.bfloat16)
    hc_uw = torch.randn(4, 8, dtype=torch.bfloat16)
    idx_cache = SparseIndexerKeyCache.empty(
        1, 4, 64, block_tokens=4, device="meta", dtype=torch.bfloat16
    )
    idx_rk = torch.empty(1, 4, 64, device="meta", dtype=torch.bfloat16)
    idx_pos = torch.empty(1, device="meta", dtype=torch.int32)
    idx_w = torch.empty(64, device="meta", dtype=torch.bfloat16)
    idx_g = torch.empty(1, 4, 64, device="meta", dtype=torch.bfloat16)

    for bad_norm in ("rms", 123):
        for fn in (
            lambda n=bad_norm: prepare_input(x_cpu, lin_w, norm=n),  # type: ignore[arg-type]
            lambda n=bad_norm: linear_projections(x_cpu, [lin_w], norm=n),  # type: ignore[arg-type]
            lambda n=bad_norm: gated_delta_net(q, k, v, None, beta, norm=n),  # type: ignore[arg-type]
            lambda n=bad_norm: hc_prepare(hc_x, hc_dw, hc_uw, norm=n),  # type: ignore[arg-type]
            lambda n=bad_norm: update_sparse_indexer_keys_(
                idx_rk,
                idx_cache,
                start_pos=idx_pos,
                norm=n,  # type: ignore[arg-type]
            ),
            lambda n=bad_norm: all_reduce_reference([x_cpu], norm=n),  # type: ignore[arg-type]
        ):
            with pytest.raises(TypeError, match="norm must be a Norm or None"):
                fn()

    for fn in (
        lambda: prepare_input(x_cpu, lin_w, norm=n_layer),
        lambda: linear_projections(x_cpu, [lin_w], norm=n_layer),
        lambda: gated_delta_net(q, k, v, None, beta, norm=n_layer),
        lambda: hc_prepare(hc_x, hc_dw, hc_uw, norm=n_layer),
        lambda: all_reduce_reference([x_cpu], norm=n_layer),
    ):
        with pytest.raises(ValueError, match=r"does not support Norm\.layer"):
            fn()
    # update_sparse_indexer_keys_ supports Norm.layer (meta trace succeeds).
    idx_ln_out = update_sparse_indexer_keys_(
        idx_rk, idx_cache, start_pos=idx_pos, norm=Norm.layer(idx_w)
    )
    assert idx_ln_out.shape == (1,)
    assert idx_ln_out.dtype is torch.int32

    with pytest.raises(ValueError, match="does not support gated Norm"):
        hc_prepare(hc_x, hc_dw, hc_uw, norm=Norm.rms(w, gate=hc_x))
    with pytest.raises(ValueError, match="does not support gated Norm"):
        update_sparse_indexer_keys_(
            idx_rk, idx_cache, start_pos=idx_pos, norm=Norm.rms(idx_w, gate=idx_g)
        )

    with pytest.raises(TypeError, match=r"unquantized torch\.Tensor"):
        prepare_input(x_cpu, lin_w, norm=Norm.rms(w_q))
    with pytest.raises(TypeError, match=r"unquantized torch\.Tensor"):
        linear_projections(x_cpu, [lin_w], norm=Norm.rms(w_q))
    with pytest.raises(TypeError, match=r"unquantized torch\.Tensor"):
        hc_prepare(hc_x, hc_dw, hc_uw, norm=Norm.rms(w_q))


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    ("dtype", "hidden_dim", "gate_type", "with_residual"),
    [
        pytest.param(torch.bfloat16, 128, "silu", False, id="bf16-d128-silu-nores"),
        pytest.param(torch.bfloat16, 2048, "sigmoid", True, id="bf16-d2048-sig-res"),
        pytest.param(torch.bfloat16, 9216, "silu", True, id="bf16-d9216-silu-res"),
        pytest.param(torch.bfloat16, 9216, "sigmoid", False, id="bf16-d9216-sig-nores"),
        pytest.param(torch.float16, 128, "sigmoid", True, id="fp16-d128-sig-res"),
        pytest.param(torch.float16, 2048, "silu", False, id="fp16-d2048-silu-nores"),
        pytest.param(torch.float16, 9216, "sigmoid", True, id="fp16-d9216-sig-res"),
        pytest.param(torch.float32, 2048, "silu", True, id="fp32-d2048-silu-res"),
        pytest.param(torch.float32, 9216, "silu", False, id="fp32-d9216-silu-nores"),
    ],
)
def test_rms_norm_norm_before_gate_false_parity_and_launch(
    device: str,
    dtype: torch.dtype,
    hidden_dim: int,
    gate_type: NormGateType,
    with_residual: bool,
) -> None:
    """Verify Mamba2-style ``RMSNorm(x * act(gate))`` across single/two-pass and residual."""
    torch.manual_seed(1401 + hidden_dim + int(gate_type == "sigmoid"))
    x = torch.randn(2, 3, hidden_dim, device=device, dtype=dtype) * 0.5
    gate = torch.randn(2, 3, hidden_dim, device=device, dtype=dtype) * 1.5
    weight = torch.randn(hidden_dim, device=device, dtype=dtype) * 0.3
    res = torch.randn_like(x) * 0.5 if with_residual else None
    res_ref = None if res is None else res.clone()
    res_before_gate = None if res is None else res.clone()

    with torch.inference_mode():
        with capture_triton_launches() as launches:
            actual = rms_norm(
                x,
                weight,
                gate=gate,
                gate_type=gate_type,
                eps=1e-5,
                weight_offset=1.0,
                residual=res,
                norm_before_gate=False,
            )
        assert "rms_norm_kernel" in launches, launches
        expected = rms_norm_reference(
            x,
            weight,
            gate=gate,
            gate_type=gate_type,
            eps=1e-5,
            weight_offset=1.0,
            residual=res_ref,
            norm_before_gate=False,
        )
        norm_first = rms_norm_reference(
            x,
            weight,
            gate=gate,
            gate_type=gate_type,
            eps=1e-5,
            weight_offset=1.0,
            residual=res_before_gate,
            norm_before_gate=True,
        )
    rtol, atol = standard_dtype_tolerance(dtype)
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
    # Gate-before-norm must materially differ from norm-before-gate.
    assert (actual.float() - norm_first.float()).abs().max().item() > 0.1
    if res is not None:
        assert res_ref is not None
        # Residual buffer always receives the UNGATED residual sum.
        torch.testing.assert_close(res, res_ref, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("device", _DEVICES)
def test_rms_norm_norm_before_gate_false_grouped_and_autograd(device: str) -> None:
    """Verify grouped weight, weightless, and autograd backward parity for gate-before-norm."""
    torch.manual_seed(1450)
    xg = torch.randn(2, 4, 256, device=device, dtype=torch.bfloat16)
    gg = torch.randn_like(xg)
    wg = torch.randn(4, 256, device=device, dtype=torch.bfloat16)
    with torch.inference_mode():
        for w_opt in (wg, None):
            y = rms_norm(xg, w_opt, gate=gg, gate_type="silu", norm_before_gate=False)
            y_ref = rms_norm_reference(xg, w_opt, gate=gg, gate_type="silu", norm_before_gate=False)
            torch.testing.assert_close(y, y_ref, rtol=1e-2, atol=1e-2)

    for gtype in ("silu", "sigmoid"):
        xa = torch.randn(2, 3, 128, device=device, dtype=torch.float32, requires_grad=True)
        wa = torch.randn(128, device=device, dtype=torch.float32, requires_grad=True)
        ga = torch.randn(2, 3, 128, device=device, dtype=torch.float32, requires_grad=True)
        xr = xa.detach().clone().requires_grad_(True)
        wr = wa.detach().clone().requires_grad_(True)
        gr = ga.detach().clone().requires_grad_(True)
        grad_out = torch.randn_like(xa)
        ya = rms_norm(xa, wa, gate=ga, gate_type=gtype, weight_offset=1.0, norm_before_gate=False)
        yr = rms_norm_reference(
            xr, wr, gate=gr, gate_type=gtype, weight_offset=1.0, norm_before_gate=False
        )
        torch.testing.assert_close(ya, yr, rtol=1e-5, atol=1e-5)
        ya.backward(grad_out)
        yr.backward(grad_out)
        assert xa.grad is not None
        assert xr.grad is not None
        assert wa.grad is not None
        assert wr.grad is not None
        assert ga.grad is not None
        assert gr.grad is not None
        torch.testing.assert_close(xa.grad, xr.grad, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(wa.grad, wr.grad, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(ga.grad, gr.grad, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("device", _DEVICES)
def test_rms_norm_norm_before_gate_false_compile_and_cudagraph(device: str) -> None:
    """Verify dynamic fullgraph compile and CUDA Graph replay for gate-before-norm."""
    torch.manual_seed(1455)
    for hidden_dim in (256, 9216):
        torch.compiler.reset()
        w_c = torch.randn(hidden_dim, device=device, dtype=torch.bfloat16)
        counter = CompileCounterWithBackend("inductor")
        compiled = torch.compile(
            lambda inp, g_, w_=w_c: rms_norm(
                inp, w_, gate=g_, gate_type="silu", weight_offset=1.0, norm_before_gate=False
            ),
            backend=counter,
            fullgraph=True,
            dynamic=True,
        )
        with torch.inference_mode():
            for rows in (2, 5):
                xc = torch.randn(rows, hidden_dim, device=device, dtype=torch.bfloat16)
                gc = torch.randn(rows, hidden_dim, device=device, dtype=torch.bfloat16)
                yc = compiled(xc, gc)
                yr = rms_norm_reference(
                    xc, w_c, gate=gc, gate_type="silu", weight_offset=1.0, norm_before_gate=False
                )
                torch.testing.assert_close(yc, yr, rtol=1e-2, atol=1e-2)
        assert counter.frame_count == 1

    w_g = torch.randn(2048, device=device, dtype=torch.bfloat16)
    with torch.inference_mode():
        sx = torch.randn(3, 2048, device=device, dtype=torch.bfloat16)
        sg = torch.randn_like(sx)
        sr = torch.randn_like(sx)
        _ = rms_norm(sx, w_g, gate=sg, residual=sr.clone(), norm_before_gate=False)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            sy = rms_norm(sx, w_g, gate=sg, residual=sr, norm_before_gate=False)
        nx = torch.randn_like(sx)
        ng = torch.randn_like(sg)
        nr = torch.randn_like(sr)
        nr_ref = nr.clone()
        sx.copy_(nx)
        sg.copy_(ng)
        sr.copy_(nr)
        graph.replay()
        torch.cuda.synchronize()
        ny_ref = rms_norm_reference(nx, w_g, gate=ng, residual=nr_ref, norm_before_gate=False)
        torch.testing.assert_close(sy, ny_ref, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(sr, nr_ref, rtol=0.0, atol=0.0)


def test_rms_norm_input_norm_validation_and_meta() -> None:
    """Verify input_norm validation, requires-residual, autograd rejection, and meta tracing."""
    x = torch.empty(2, 4, 64, device="meta", dtype=torch.bfloat16)
    res = torch.empty_like(x)
    w = torch.empty(64, device="meta", dtype=torch.bfloat16)
    w_bad_shape = torch.empty(32, device="meta", dtype=torch.bfloat16)
    w_bad_dtype = torch.empty(64, device="meta", dtype=torch.float16)
    w_cpu = torch.ones(64, dtype=torch.bfloat16)
    g = torch.empty_like(x)

    with pytest.raises(ValueError, match="input_norm requires residual"):
        rms_norm(x, w, input_norm=Norm.rms(w))
    with pytest.raises(TypeError, match="rms_norm input_norm must be a Norm"):
        rms_norm(x, w, residual=res, input_norm=w)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="does not support Norm\\.layer"):
        rms_norm(x, w, residual=res, input_norm=Norm.layer(w))
    with pytest.raises(ValueError, match="does not support gated Norm"):
        rms_norm(x, w, residual=res, input_norm=Norm.rms(w, gate=g))
    with pytest.raises(ValueError, match="input_norm\\.weight must have shape"):
        rms_norm(x, w, residual=res, input_norm=Norm.rms(w_bad_shape))
    with pytest.raises(ValueError, match="input_norm\\.weight dtype"):
        rms_norm(x, w, residual=res, input_norm=Norm.rms(w_bad_dtype))
    with pytest.raises(ValueError, match="input_norm\\.weight must be on"):
        rms_norm(x, w, residual=res, input_norm=Norm.rms(w_cpu))

    w_grad = torch.empty(64, device="meta", dtype=torch.bfloat16, requires_grad=True)
    with pytest.raises(RuntimeError, match="autograd"):
        rms_norm(x, w, residual=res, input_norm=Norm.rms(w_grad))

    # CPU rejection and residual overlap rejection without mutating residual.
    x_cpu = torch.randn(2, 64, dtype=torch.bfloat16)
    res_cpu = torch.full_like(x_cpu, 3.0)
    with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
        rms_norm(x_cpu, w_cpu, residual=res_cpu, input_norm=Norm.rms(w_cpu))
    assert torch.equal(res_cpu, torch.full_like(res_cpu, 3.0))
    with pytest.raises(ValueError, match="residual must be disjoint from input_norm\\.weight"):
        rms_norm(x_cpu, w_cpu, residual=res_cpu, input_norm=Norm.rms(res_cpu[0]))
    with pytest.raises(ValueError, match="residual must be disjoint from weight"):
        rms_norm(x_cpu, res_cpu[0], residual=res_cpu)
    with pytest.raises(ValueError, match="residual must be disjoint from gate"):
        rms_norm(x_cpu, w_cpu, gate=res_cpu, residual=res_cpu)
    assert torch.equal(res_cpu, torch.full_like(res_cpu, 3.0))

    # 2-D grouped input_norm weight is rejected; meta tracing succeeds for 1-D / weightless.
    w_2d = torch.empty(4, 64, device="meta", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="input_norm\\.weight must have shape \\[64\\]"):
        rms_norm(x, w_2d, residual=res, input_norm=Norm.rms(w_2d))
    in_meta = Norm.rms(w, eps=1e-5, weight_offset=1.0)
    assert rms_norm(x, w, residual=res, input_norm=in_meta).shape == x.shape
    assert rms_norm(x, None, residual=res, input_norm=Norm.rms()).shape == x.shape
    assert rms_norm(x, w_2d, residual=res, input_norm=in_meta).shape == x.shape


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    ("dtype", "hidden_dim", "in_weighted", "in_offset", "out_weighted", "out_offset", "gate_mode"),
    [
        pytest.param(torch.bfloat16, 128, True, 0.0, True, 0.0, None, id="bf16-d128-plain"),
        pytest.param(torch.bfloat16, 6656, True, 1.0, True, 1.0, None, id="bf16-d6656-gemma"),
        pytest.param(torch.bfloat16, 9216, False, 0.0, False, 0.0, None, id="bf16-d9216-wless"),
        pytest.param(torch.bfloat16, 9216, True, 0.5, True, 1.0, "silu", id="bf16-d9216-silu"),
        pytest.param(torch.float16, 128, False, 0.0, False, 0.0, None, id="fp16-d128-wless"),
        pytest.param(torch.float16, 6656, True, 0.5, True, 1.0, "silu", id="fp16-d6656-silu"),
        pytest.param(torch.float16, 9216, True, 1.0, True, 1.0, None, id="fp16-d9216-gemma"),
        pytest.param(torch.float32, 6656, True, 0.0, True, 0.0, None, id="fp32-d6656-plain"),
        pytest.param(torch.float32, 9216, True, 0.5, True, 1.0, "silu", id="fp32-d9216-silu"),
    ],
)
def test_rms_norm_input_norm_matches_reference(
    device: str,
    dtype: torch.dtype,
    hidden_dim: int,
    in_weighted: bool,
    in_offset: float,
    out_weighted: bool,
    out_offset: float,
    gate_mode: NormGateType | None,
) -> None:
    torch.manual_seed(1500 + hidden_dim)
    x = torch.randn(2, 3, hidden_dim, device=device, dtype=dtype)
    x_orig = x.clone()
    res = torch.randn_like(x)
    res_ref = res.clone()
    in_w = torch.randn(hidden_dim, device=device, dtype=dtype) if in_weighted else None
    out_w = torch.randn(hidden_dim, device=device, dtype=dtype) if out_weighted else None
    gate = torch.randn_like(x) if gate_mode is not None else None
    gate_type: NormGateType = gate_mode if gate_mode is not None else "silu"
    in_norm = Norm.rms(in_w, eps=1e-5, weight_offset=in_offset)

    with torch.inference_mode():
        with capture_triton_launches() as launches:
            actual = rms_norm(
                x,
                out_w,
                gate=gate,
                gate_type=gate_type,
                eps=1e-6,
                weight_offset=out_offset,
                residual=res,
                input_norm=in_norm,
            )
        assert launches == ["rms_norm_kernel"], launches
        expected = rms_norm_reference(
            x,
            out_w,
            gate=gate,
            gate_type=gate_type,
            eps=1e-6,
            weight_offset=out_offset,
            residual=res_ref,
            input_norm=in_norm,
        )
    rtol, atol = standard_dtype_tolerance(dtype)
    torch.testing.assert_close(x, x_orig, rtol=0.0, atol=0.0)
    torch.testing.assert_close(res, res_ref, rtol=rtol, atol=atol)
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)


@pytest.mark.parametrize("device", _DEVICES)
def test_rms_norm_input_norm_grouped_alias_and_strided(device: str) -> None:
    """Verify grouped weights, residual-is-x alias, and strided/neg fallbacks for input_norm."""
    torch.manual_seed(1555)
    with torch.inference_mode():
        xg = torch.randn(2, 4, 256, device=device, dtype=torch.bfloat16)
        w1_in = torch.randn(256, device=device, dtype=torch.bfloat16)
        w2_out = torch.randn(4, 256, device=device, dtype=torch.bfloat16)
        rg = torch.randn_like(xg)
        rg_ref = rg.clone()
        in_cfg = Norm.rms(w1_in, eps=1e-5, weight_offset=1.0)
        y = rms_norm(xg, w2_out, residual=rg, input_norm=in_cfg)
        yr = rms_norm_reference(xg, w2_out, residual=rg_ref, input_norm=in_cfg)
        torch.testing.assert_close(rg, rg_ref, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(y, yr, rtol=1e-2, atol=1e-2)

        for dim in (128, 9216):
            buf = torch.randn(2, dim, device=device, dtype=torch.bfloat16)
            buf_ref = buf.clone()
            wi = torch.randn(dim, device=device, dtype=torch.bfloat16)
            wo = torch.randn(dim, device=device, dtype=torch.bfloat16)
            in_cfg = Norm.rms(wi, eps=1e-5, weight_offset=1.0)
            y = rms_norm(buf, wo, residual=buf, input_norm=in_cfg)
            yr = rms_norm_reference(buf_ref, wo, residual=buf_ref, input_norm=in_cfg)
            torch.testing.assert_close(buf, buf_ref, rtol=1e-2, atol=1e-2)
            torch.testing.assert_close(y, yr, rtol=1e-2, atol=1e-2)

        # Non-unit-stride input_norm.weight + norm_before_gate=False on fused Triton (1- & 2-pass).
        for dim in (256, 9216):
            xd = torch.randn(2, dim, device=device, dtype=torch.bfloat16)
            gd = torch.randn_like(xd)
            rd = torch.randn_like(xd)
            rd_ref = rd.clone()
            wi_strided = torch.randn(dim * 2, device=device, dtype=torch.bfloat16)[::2]
            wo_d = torch.randn(dim, device=device, dtype=torch.bfloat16)
            in_d = Norm.rms(wi_strided, eps=1e-5, weight_offset=1.0)
            with capture_triton_launches() as d_launches:
                yd = rms_norm(
                    xd,
                    wo_d,
                    gate=gd,
                    gate_type="sigmoid",
                    norm_before_gate=False,
                    eps=1e-6,
                    weight_offset=1.0,
                    residual=rd,
                    input_norm=in_d,
                )
            assert d_launches == ["rms_norm_kernel"], d_launches
            yd_ref = rms_norm_reference(
                xd,
                wo_d,
                gate=gd,
                gate_type="sigmoid",
                norm_before_gate=False,
                eps=1e-6,
                weight_offset=1.0,
                residual=rd_ref,
                input_norm=in_d,
            )
            torch.testing.assert_close(rd, rd_ref, rtol=1e-2, atol=1e-2)
            torch.testing.assert_close(yd, yd_ref, rtol=1e-2, atol=1e-2)

        xs = torch.randn(2, 3, 256, device=device, dtype=torch.bfloat16)[..., ::2]
        rs = torch.randn(2, 3, 256, device=device, dtype=torch.bfloat16)[..., ::2]
        rs_ref = rs.clone()
        wi_s = torch.randn(128, device=device, dtype=torch.float32)
        wo_s = torch.randn(128, device=device, dtype=torch.float32)
        in_neg = Norm.rms(torch._neg_view(wi_s), eps=1e-5)
        ys = rms_norm(xs, wo_s, residual=rs, input_norm=in_neg)
        ys_ref = rms_norm_reference(xs, wo_s, residual=rs_ref, input_norm=in_neg)
        torch.testing.assert_close(rs, rs_ref, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(ys, ys_ref, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("device", _DEVICES)
def test_rms_norm_input_norm_compile_and_cudagraph(device: str) -> None:
    """Verify dynamic fullgraph compile and CUDA/HIP Graph replay for input_norm."""
    torch.manual_seed(1556)
    for hidden_dim in (256, 9216):
        torch.compiler.reset()
        wi_c = torch.randn(hidden_dim, device=device, dtype=torch.bfloat16)
        wo_c = torch.randn(hidden_dim, device=device, dtype=torch.bfloat16)
        in_cfg_c = Norm.rms(wi_c, eps=1e-5, weight_offset=1.0)
        counter = CompileCounterWithBackend("inductor")
        compiled = torch.compile(
            lambda inp, r_, w_=wo_c, in_=in_cfg_c: rms_norm(
                inp, w_, eps=1e-5, weight_offset=1.0, residual=r_, input_norm=in_
            ),
            backend=counter,
            fullgraph=True,
            dynamic=True,
        )
        with torch.inference_mode():
            for rows in (2, 5):
                xc = torch.randn(rows, hidden_dim, device=device, dtype=torch.bfloat16)
                rc = torch.randn_like(xc)
                rc_ref = rc.clone()
                yc = compiled(xc, rc)
                yr = rms_norm_reference(
                    xc, wo_c, eps=1e-5, weight_offset=1.0, residual=rc_ref, input_norm=in_cfg_c
                )
                torch.testing.assert_close(rc, rc_ref, rtol=1e-2, atol=1e-2)
                torch.testing.assert_close(yc, yr, rtol=1e-2, atol=1e-2)
        assert counter.frame_count == 1

    wi_g = torch.randn(2048, device=device, dtype=torch.bfloat16)
    wo_g = torch.randn(2048, device=device, dtype=torch.bfloat16)
    in_cfg_g = Norm.rms(wi_g, eps=1e-5, weight_offset=1.0)
    with torch.inference_mode():
        sx = torch.randn(3, 2048, device=device, dtype=torch.bfloat16)
        sr = torch.randn_like(sx)
        _ = rms_norm(sx, wo_g, residual=sr.clone(), input_norm=in_cfg_g)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            sy = rms_norm(sx, wo_g, residual=sr, input_norm=in_cfg_g)
        nx = torch.randn_like(sx)
        nr = torch.randn_like(sr)
        nr_ref = nr.clone()
        sx.copy_(nx)
        sr.copy_(nr)
        graph.replay()
        torch.cuda.synchronize()
        ny_ref = rms_norm_reference(nx, wo_g, residual=nr_ref, input_norm=in_cfg_g)
        torch.testing.assert_close(sr, nr_ref, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(sy, ny_ref, rtol=1e-2, atol=1e-2)
