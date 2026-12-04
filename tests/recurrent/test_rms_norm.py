"""Contract, numerical, strided, compiler, and zero-spill tests for generalized rms_norm."""

from __future__ import annotations

import re
import sys

import pytest
import torch
import triton
from _nvidia_resources import compile_with_spill_stores
from torch._dynamo.testing import CompileCounterWithBackend
from torch._subclasses.fake_tensor import FakeTensorMode
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from piper_kernels import rms_norm
from piper_kernels.ops import NormGateType, ResidualScaleMode, hc_gate_mix
from piper_kernels.ops._recurrent import reference as recurrent_ref
from piper_kernels.ops._recurrent import triton_norm

rms_norm_reference = recurrent_ref.rms_norm_reference
hc_gate_mix_reference = recurrent_ref.hc_gate_mix_reference
rms_norm_kernel = triton_norm.rms_norm_kernel
hc_gate_mix_kernel = triton_norm.hc_gate_mix_kernel

_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm")
_HIP = pytest.mark.skipif(sys.platform != "linux", reason="HIP compiler is Linux-only")

_DEVICES = [
    pytest.param("cuda", marks=[pytest.mark.gpu, _gpu]),
]


def _tolerance(dtype: torch.dtype) -> tuple[float, float]:
    if dtype is torch.bfloat16:
        return 1e-2, 1e-2
    if dtype is torch.float16:
        return 2e-3, 2e-3
    return 1e-5, 1e-5


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("hidden_dim", [64, 128, 160, 2048, 5120])
@pytest.mark.parametrize(
    ("has_weight", "weight_offset", "gate_mode"),
    [
        pytest.param(False, 0.0, None, id="weightless"),
        pytest.param(True, 0.0, None, id="plain"),
        pytest.param(True, 1.0, None, id="zero-centered"),
        pytest.param(True, 0.0, "silu", id="gated-silu"),
        pytest.param(True, 0.0, "sigmoid", id="gated-sigmoid"),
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
    rtol, atol = _tolerance(dtype)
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
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("hidden_dim", [64, 160, 2048, 5120, 9216])
@pytest.mark.parametrize(
    ("has_weight", "weight_offset", "gate_mode"),
    [
        pytest.param(False, 0.0, None, id="weightless"),
        pytest.param(True, 0.0, None, id="plain"),
        pytest.param(True, 1.0, None, id="zero-centered"),
        pytest.param(True, 0.0, "silu", id="gated-silu"),
        pytest.param(True, 0.0, "sigmoid", id="gated-sigmoid"),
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
    rtol, atol = _tolerance(dtype)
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


@pytest.mark.parametrize(
    ("single_pass", "block_d", "num_warps", "is_grouped", "has_hc"),
    [
        pytest.param(True, 128, 2, False, False, id="single-pass-d128"),
        pytest.param(True, 8192, 16, False, False, id="single-pass-d8192"),
        pytest.param(True, 8192, 16, True, True, id="grouped-hc-d8192"),
        pytest.param(False, 1024, 4, False, False, id="two-pass-wide"),
        pytest.param(False, 1024, 4, True, True, id="two-pass-grouped-hc"),
    ],
)
@pytest.mark.parametrize(
    "target",
    [
        *[GPUTarget("cuda", arch, 32) for arch in (75, 80, 120)],
        pytest.param(GPUTarget("hip", "gfx942", 64), marks=_HIP),
        pytest.param(GPUTarget("hip", "gfx1201", 32), marks=_HIP),
    ],
    ids=lambda t: f"{t.backend}-{t.arch}",
)
def test_rms_norm_kernel_compiles_zero_spills(
    target: GPUTarget,
    single_pass: bool,
    block_d: int,
    num_warps: int,
    is_grouped: bool,
    has_hc: bool,
) -> None:
    ptr_ty = "*fp16" if (target.backend == "cuda" and target.arch == 75) else "*bf16"
    sig = {
        "x_ptr": ptr_ty,
        "res_ptr": ptr_ty,
        "res_scale_ptr": ptr_ty,
        "aux_ptr": ptr_ty,
        "aux_gate_ptr": ptr_ty,
        "w_ptr": ptr_ty,
        "gate_ptr": ptr_ty,
        "y_ptr": ptr_ty,
        "hidden_dim": "i32",
        "num_groups": "i32",
        "n1": "i64",
        "n2": "i64",
        "sx0": "i64",
        "sx1": "i64",
        "sx2": "i64",
        "sr0": "i64",
        "sr1": "i64",
        "sr2": "i64",
        "srs_row": "i64",
        "saux_row": "i64",
        "sag_row": "i64",
        "sw_group": "i64",
        "sw": "i64",
        "sg0": "i64",
        "sg1": "i64",
        "sg2": "i64",
        "sy_row": "i64",
        "eps": "fp32",
        "weight_offset": "fp32",
    }
    constexprs: dict[str, object] = {
        "is_2d_strided": has_hc,
        "has_residual": True,
        "has_residual_scale": has_hc,
        "res_scale_hc_sigmoid": has_hc,
        "has_residual_aux": has_hc,
        "has_residual_aux_gate": has_hc,
        "has_weight": True,
        "is_grouped_weight": is_grouped,
        "has_weight_offset": True,
        "has_gate": not has_hc,
        "gate_is_sigmoid": True,
        "single_pass": single_pass,
        "block_d": block_d,
    }
    source = ASTSource(rms_norm_kernel, sig, constexprs=constexprs)
    if target.backend == "hip":
        compiled = triton.compile(source, target=target, options={"num_warps": num_warps})
        assert compiled.asm["hsaco"]
        amdgcn = compiled.asm["amdgcn"]
        vgpr_spills = re.search(r"\.vgpr_spill_count:\s*(\d+)", amdgcn)
        priv_size = re.search(r"\.private_segment_fixed_size:\s*(\d+)", amdgcn)
        assert vgpr_spills is not None
        assert int(vgpr_spills.group(1)) == 0
        assert priv_size is not None
        assert int(priv_size.group(1)) == 0
        return
    compiled, spills = compile_with_spill_stores(
        source, target=target, options={"num_warps": num_warps}
    )
    assert compiled.asm["ptx"]
    assert spills == 0


@pytest.mark.parametrize(
    ("static_groups", "block_h", "num_warps"),
    [
        pytest.param(4, 128, 2, id="static-g4-h128"),
        pytest.param(4, 512, 4, id="static-g4-h512"),
        pytest.param(0, 512, 4, id="dynamic-g-h512"),
    ],
)
@pytest.mark.parametrize(
    "target",
    [
        *[GPUTarget("cuda", arch, 32) for arch in (75, 80, 120)],
        pytest.param(GPUTarget("hip", "gfx942", 64), marks=_HIP),
        pytest.param(GPUTarget("hip", "gfx1201", 32), marks=_HIP),
    ],
    ids=lambda t: f"{t.backend}-{t.arch}",
)
def test_hc_gate_mix_kernel_compiles_zero_spills(
    target: GPUTarget,
    static_groups: int,
    block_h: int,
    num_warps: int,
) -> None:
    ptr_ty = "*fp16" if (target.backend == "cuda" and target.arch == 75) else "*bf16"
    sig = {
        "gate_ptr": ptr_ty,
        "x_ptr": ptr_ty,
        "out_ptr": ptr_ty,
        "total_rows": "i64",
        "num_groups": "i32",
        "hidden_dim": "i32",
        "sg_row": "i64",
        "sg_group": "i64",
        "sx_row": "i64",
        "sx_group": "i64",
        "so_row": "i64",
    }
    source = ASTSource(
        hc_gate_mix_kernel,
        sig,
        constexprs={"static_groups": static_groups, "block_h": block_h},
    )
    if target.backend == "hip":
        compiled = triton.compile(source, target=target, options={"num_warps": num_warps})
        assert compiled.asm["hsaco"]
        amdgcn = compiled.asm["amdgcn"]
        vgpr_spills = re.search(r"\.vgpr_spill_count:\s*(\d+)", amdgcn)
        priv_size = re.search(r"\.private_segment_fixed_size:\s*(\d+)", amdgcn)
        assert vgpr_spills is not None
        assert int(vgpr_spills.group(1)) == 0
        assert priv_size is not None
        assert int(priv_size.group(1)) == 0
        return
    compiled, spills = compile_with_spill_stores(
        source, target=target, options={"num_warps": num_warps}
    )
    assert compiled.asm["ptx"]
    assert spills == 0


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize(
    ("num_groups", "hidden_dim"),
    [
        pytest.param(2, 2048, id="g2-h2048"),
        pytest.param(4, 2560, id="g4-h2560"),
        pytest.param(4, 5120, id="g4-h5120"),
        pytest.param(2, 9216, id="g2-h9216-twopass"),
    ],
)
@pytest.mark.parametrize(
    ("weight_offset", "gate_mode", "with_residual"),
    [
        pytest.param(0.0, None, False, id="plain"),
        pytest.param(1.0, None, True, id="zero-centered-res"),
        pytest.param(1.0, "silu", True, id="gated-silu-res"),
        pytest.param(0.0, "sigmoid", False, id="gated-sigmoid"),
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
    rtol, atol = _tolerance(dtype)
    torch.testing.assert_close(y, y_ref, rtol=rtol, atol=atol)
    if res is not None and res_ref is not None:
        torch.testing.assert_close(res, res_ref, rtol=rtol, atol=atol)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("scale_mode", ["identity", "hc_sigmoid"])
@pytest.mark.parametrize("with_aux", [False, True], ids=["no-aux", "with-aux-gate"])
@pytest.mark.parametrize(
    ("num_groups", "hidden_dim"),
    [
        pytest.param(1, 256, id="g1-h256"),
        pytest.param(4, 2048, id="g4-h2048"),
        pytest.param(4, 5120, id="g4-h5120"),
        pytest.param(2, 9216, id="g2-h9216"),
    ],
)
def test_rms_norm_hc_combine_matches_reference(
    device: str,
    dtype: torch.dtype,
    scale_mode: ResidualScaleMode,
    with_aux: bool,
    num_groups: int,
    hidden_dim: int,
) -> None:
    torch.manual_seed(701 + num_groups * 50 + hidden_dim)
    x = torch.randn(2, 3, hidden_dim, device=device, dtype=dtype)
    res = torch.randn(2, 3, num_groups, hidden_dim, device=device, dtype=dtype)
    res_ref = res.clone()
    rs = torch.randn(2, 3, num_groups, device=device, dtype=dtype)
    aux = torch.randn(2, 3, hidden_dim, device=device, dtype=dtype) if with_aux else None
    ag = torch.randn(2, 3, 1, device=device, dtype=dtype) if with_aux else None
    w = torch.randn(num_groups, hidden_dim, device=device, dtype=dtype)

    with torch.inference_mode():
        y = rms_norm(
            x,
            w,
            eps=1e-6,
            weight_offset=1.0,
            residual=res,
            residual_scale=rs,
            residual_scale_mode=scale_mode,
            residual_aux=aux,
            residual_aux_gate=ag,
        )
        y_ref = rms_norm_reference(
            x,
            w,
            eps=1e-6,
            weight_offset=1.0,
            residual=res_ref,
            residual_scale=rs,
            residual_scale_mode=scale_mode,
            residual_aux=aux,
            residual_aux_gate=ag,
        )
    rtol, atol = _tolerance(dtype)
    torch.testing.assert_close(y, y_ref, rtol=rtol, atol=atol)
    torch.testing.assert_close(res, res_ref, rtol=rtol, atol=atol)


@pytest.mark.parametrize("device", _DEVICES)
def test_rms_norm_grouped_and_hc_strided_and_autograd(device: str) -> None:
    torch.manual_seed(750)
    # Strided 2-D weight + strided input/residual views + autograd on grouped weight.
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

    # Strided HC combine inputs (non-contiguous x, res, rs, aux, ag) + 1-D shared weight.
    x_hc = torch.randn(2, 6, 256, device=device, dtype=torch.bfloat16)[:, ::2]
    res_hc = torch.randn(2, 6, 4, 256, device=device, dtype=torch.bfloat16)[:, ::2]
    res_hc_ref = res_hc.clone()
    rs_hc = torch.randn(2, 6, 8, device=device, dtype=torch.bfloat16)[:, ::2, ::2]
    aux_hc = torch.randn(2, 6, 256, device=device, dtype=torch.bfloat16)[:, ::2]
    ag_hc = torch.randn(2, 6, 2, device=device, dtype=torch.bfloat16)[:, ::2, :1]
    w_1d = torch.randn(256, device=device, dtype=torch.bfloat16)
    with torch.inference_mode():
        y_hc = rms_norm(
            x_hc,
            w_1d,
            weight_offset=1.0,
            residual=res_hc,
            residual_scale=rs_hc,
            residual_scale_mode="hc_sigmoid",
            residual_aux=aux_hc,
            residual_aux_gate=ag_hc,
        )
        y_hc_ref = rms_norm_reference(
            x_hc,
            w_1d,
            weight_offset=1.0,
            residual=res_hc_ref,
            residual_scale=rs_hc,
            residual_scale_mode="hc_sigmoid",
            residual_aux=aux_hc,
            residual_aux_gate=ag_hc,
        )
    torch.testing.assert_close(y_hc, y_hc_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(res_hc, res_hc_ref, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("device", _DEVICES)
def test_rms_norm_grouped_and_hc_compile_graph_and_device(device: str) -> None:
    torch.manual_seed(755)
    # Full-graph dynamic torch.compile + CUDA/HIP Graph capture and replay.
    torch.compiler.reset()
    counter = CompileCounterWithBackend("inductor")
    w_q4 = torch.randn(4, 2048, device=device, dtype=torch.bfloat16)

    def _hc_norm(
        blk: torch.Tensor,
        res: torch.Tensor,
        rs: torch.Tensor,
        aux: torch.Tensor,
        ag: torch.Tensor,
    ) -> torch.Tensor:
        return rms_norm(
            blk,
            w_q4,
            weight_offset=1.0,
            residual=res,
            residual_scale=rs,
            residual_scale_mode="hc_sigmoid",
            residual_aux=aux,
            residual_aux_gate=ag,
        )

    compiled = torch.compile(_hc_norm, backend=counter, fullgraph=True, dynamic=True)
    with torch.inference_mode():
        for m in (2, 5):
            bx = torch.randn(m, 2048, device=device, dtype=torch.bfloat16)
            br = torch.randn(m, 4, 2048, device=device, dtype=torch.bfloat16)
            br_ref = br.clone()
            brs = torch.randn(m, 4, device=device, dtype=torch.bfloat16)
            baux = torch.randn(m, 2048, device=device, dtype=torch.bfloat16)
            bag = torch.randn(m, 1, device=device, dtype=torch.bfloat16)
            yc = compiled(bx, br, brs, baux, bag)
            ye = _hc_norm(bx, br_ref, brs, baux, bag)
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
def test_rms_norm_grouped_and_hc_cudagraph_replay(device: str) -> None:
    torch.manual_seed(756)
    w_q4 = torch.randn(4, 2048, device=device, dtype=torch.bfloat16)

    def _hc_norm(
        blk: torch.Tensor,
        res: torch.Tensor,
        rs: torch.Tensor,
        aux: torch.Tensor,
        ag: torch.Tensor,
    ) -> torch.Tensor:
        return rms_norm(
            blk,
            w_q4,
            weight_offset=1.0,
            residual=res,
            residual_scale=rs,
            residual_scale_mode="hc_sigmoid",
            residual_aux=aux,
            residual_aux_gate=ag,
        )

    with torch.inference_mode():
        gx = torch.randn(4, 2048, device=device, dtype=torch.bfloat16)
        gr = torch.randn(4, 4, 2048, device=device, dtype=torch.bfloat16)
        grs = torch.randn(4, 4, device=device, dtype=torch.bfloat16)
        gaux = torch.randn(4, 2048, device=device, dtype=torch.bfloat16)
        gag = torch.randn(4, 1, device=device, dtype=torch.bfloat16)
        _ = _hc_norm(gx, gr.clone(), grs, gaux, gag)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            gy = _hc_norm(gx, gr, grs, gaux, gag)
        nx = torch.randn_like(gx)
        nr = torch.randn_like(gr)
        nr_ref = nr.clone()
        nrs = torch.randn_like(grs)
        naux = torch.randn_like(gaux)
        nag = torch.randn_like(gag)
        gx.copy_(nx)
        gr.copy_(nr)
        grs.copy_(nrs)
        gaux.copy_(naux)
        gag.copy_(nag)
        graph.replay()
        torch.cuda.synchronize()
        ny_ref = _hc_norm(nx, nr_ref, nrs, naux, nag)
        torch.testing.assert_close(gy, ny_ref, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(gr, nr_ref, rtol=1e-2, atol=1e-2)


def test_rms_norm_grouped_and_hc_validation_meta_and_fake() -> None:
    x = torch.randn(2, 3, 64, dtype=torch.bfloat16)
    res = torch.randn(2, 3, 4, 64, dtype=torch.bfloat16)
    res_orig = res.clone()
    rs = torch.randn(2, 3, 4, dtype=torch.bfloat16)
    aux = torch.randn(2, 3, 64, dtype=torch.bfloat16)
    ag = torch.randn(2, 3, 1, dtype=torch.bfloat16)
    w_2d = torch.randn(4, 64, dtype=torch.bfloat16)

    # Meta and FakeTensorMode propagation.
    meta_y = rms_norm(
        torch.empty((2, 3, 64), device="meta", dtype=torch.bfloat16),
        torch.empty((4, 64), device="meta", dtype=torch.bfloat16),
        weight_offset=1.0,
        residual=torch.empty((2, 3, 4, 64), device="meta", dtype=torch.bfloat16),
        residual_scale=torch.empty((2, 3, 4), device="meta", dtype=torch.bfloat16),
        residual_scale_mode="hc_sigmoid",
        residual_aux=torch.empty((2, 3, 64), device="meta", dtype=torch.bfloat16),
        residual_aux_gate=torch.empty((2, 3, 1), device="meta", dtype=torch.bfloat16),
    )
    assert meta_y.device.type == "meta"
    assert meta_y.shape == (2, 3, 4, 64)

    with FakeTensorMode():
        fake_y = rms_norm(
            torch.empty((2, 3, 64), device="cuda", dtype=torch.bfloat16),
            torch.empty((4, 64), device="cuda", dtype=torch.bfloat16),
            residual=torch.empty((2, 3, 4, 64), device="cuda", dtype=torch.bfloat16),
            residual_scale=torch.empty((2, 3, 4), device="cuda", dtype=torch.bfloat16),
            residual_scale_mode="hc_sigmoid",
        )
        assert fake_y.shape == (2, 3, 4, 64)

    # Validation errors must not mutate residual.
    with pytest.raises(ValueError, match="at least 2 dimensions"):
        rms_norm(torch.randn(64, dtype=torch.bfloat16), w_2d)
    with pytest.raises(ValueError, match="weight must have shape"):
        rms_norm(
            torch.randn(2, 3, 4, 64, dtype=torch.bfloat16), torch.randn(2, 64, dtype=torch.bfloat16)
        )
    with pytest.raises(ValueError, match="residual_scale_mode"):
        rms_norm(x, w_2d, residual=res, residual_scale=rs, residual_scale_mode="softmax")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="residual_scale_mode requires residual_scale"):
        rms_norm(res, w_2d, residual=res.clone(), residual_scale_mode="hc_sigmoid")
    with pytest.raises(ValueError, match="residual_scale requires residual"):
        rms_norm(x, w_2d, residual_scale=rs)
    with pytest.raises(ValueError, match="residual_scale shape"):
        rms_norm(x, w_2d, residual=res, residual_scale=torch.randn(2, 3, 2, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="residual_aux requires residual"):
        rms_norm(x, residual_aux=aux)
    with pytest.raises(ValueError, match="residual_aux shape"):
        rms_norm(
            x,
            w_2d,
            residual=res,
            residual_scale=rs,
            residual_aux=torch.randn(2, 3, 32, dtype=torch.bfloat16),
        )
    with pytest.raises(ValueError, match="residual_aux_gate requires residual_aux"):
        rms_norm(x, w_2d, residual=res, residual_scale=rs, residual_aux_gate=ag)
    with pytest.raises(ValueError, match="residual_aux_gate shape"):
        rms_norm(
            x,
            w_2d,
            residual=res,
            residual_scale=rs,
            residual_aux=aux,
            residual_aux_gate=torch.randn(2, 3, 4, dtype=torch.bfloat16),
        )
    with pytest.raises(RuntimeError, match="autograd"):
        rms_norm(x, w_2d, residual=res, residual_scale=rs.clone().requires_grad_(True))
    torch.testing.assert_close(res, res_orig, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("flat_gate", [False, True], ids=["unflat-gate", "flat-gate"])
@pytest.mark.parametrize(
    ("num_groups", "hidden_dim"),
    [
        pytest.param(1, 256, id="g1-h256"),
        pytest.param(4, 2048, id="g4-h2048"),
        pytest.param(4, 5120, id="g4-h5120"),
        pytest.param(12, 512, id="g12-h512-dynloop"),
    ],
)
def test_hc_gate_mix_matches_reference(
    device: str,
    dtype: torch.dtype,
    flat_gate: bool,
    num_groups: int,
    hidden_dim: int,
) -> None:
    torch.manual_seed(801 + num_groups * 10 + hidden_dim)
    x = torch.randn(3, 5, num_groups, hidden_dim, device=device, dtype=dtype)
    gate = torch.randn_like(x)
    if flat_gate:
        gate = gate.flatten(-2)
    with torch.inference_mode():
        y = hc_gate_mix(gate, x)
        y_ref = hc_gate_mix_reference(gate, x)
    rtol, atol = _tolerance(dtype)
    torch.testing.assert_close(y, y_ref, rtol=rtol, atol=atol)


@pytest.mark.parametrize("device", _DEVICES)
def test_hc_gate_mix_strided_autograd_graph_compile(device: str) -> None:
    torch.manual_seed(850)
    x_s = torch.randn(2, 6, 4, 256, device=device, dtype=torch.bfloat16)[:, ::2]
    g_s = torch.randn(2, 6, 4 * 256, device=device, dtype=torch.bfloat16)[:, ::2]
    with torch.inference_mode():
        ys = hc_gate_mix(g_s, x_s)
        ys_ref = hc_gate_mix_reference(g_s, x_s)
    torch.testing.assert_close(ys, ys_ref, rtol=1e-2, atol=1e-2)

    # Autograd path falls back cleanly on GPU and computes exact grads.
    xg = torch.randn(2, 4, 128, device=device, dtype=torch.float32, requires_grad=True)
    gg = torch.randn(2, 4 * 128, device=device, dtype=torch.float32, requires_grad=True)
    yg = hc_gate_mix(gg, xg)
    yg.sum().backward()
    assert xg.grad is not None
    assert gg.grad is not None

    # Full-graph dynamic torch.compile + CUDA/HIP Graph replay.
    torch.compiler.reset()
    counter = CompileCounterWithBackend("inductor")
    compiled = torch.compile(hc_gate_mix, backend=counter, fullgraph=True, dynamic=True)
    with torch.inference_mode():
        for m in (2, 9):
            xc = torch.randn(m, 4, 2048, device=device, dtype=torch.bfloat16)
            gc = torch.randn(m, 4 * 2048, device=device, dtype=torch.bfloat16)
            torch.testing.assert_close(
                compiled(gc, xc), hc_gate_mix_reference(gc, xc), rtol=1e-2, atol=1e-2
            )
    assert counter.frame_count == 1

    with torch.inference_mode():
        gx = torch.randn(4, 4, 2048, device=device, dtype=torch.bfloat16)
        gg_cap = torch.randn(4, 4 * 2048, device=device, dtype=torch.bfloat16)
        _ = hc_gate_mix(gg_cap, gx)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            gy = hc_gate_mix(gg_cap, gx)
        nx = torch.randn_like(gx)
        ng = torch.randn_like(gg_cap)
        gx.copy_(nx)
        gg_cap.copy_(ng)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(gy, hc_gate_mix_reference(ng, nx), rtol=1e-2, atol=1e-2)


def test_hc_gate_mix_validation_meta_fake_and_cpu_rejection() -> None:
    meta_x = torch.empty((2, 3, 4, 128), device="meta", dtype=torch.bfloat16)
    meta_g = torch.empty((2, 3, 4 * 128), device="meta", dtype=torch.bfloat16)
    meta_y = hc_gate_mix(meta_g, meta_x)
    assert meta_y.device.type == "meta"
    assert meta_y.shape == (2, 3, 128)

    with FakeTensorMode():
        fx = torch.empty((2, 4, 128), device="cuda", dtype=torch.bfloat16)
        fg = torch.empty((2, 4, 128), device="cuda", dtype=torch.bfloat16)
        fy = hc_gate_mix(fg, fx)
        assert fy.shape == (2, 128)

    # Empty autograd connectivity on CPU reference.
    xe = torch.empty((0, 4, 64), dtype=torch.float32, requires_grad=True)
    ge = torch.empty((0, 4 * 64), dtype=torch.float32, requires_grad=True)
    hc_gate_mix_reference(ge, xe).sum().backward()
    assert xe.grad is not None
    assert ge.grad is not None

    with pytest.raises(ValueError, match="ndim >= 2"):
        hc_gate_mix(torch.randn(64), torch.randn(64))
    with pytest.raises(ValueError, match="num_groups >= 1"):
        hc_gate_mix(torch.empty(2, 0), torch.empty(2, 0, 64))
    with pytest.raises(ValueError, match="gate shape"):
        hc_gate_mix(torch.randn(2, 3, 64), torch.randn(2, 4, 64))
    with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
        hc_gate_mix(torch.randn(2, 4, 64), torch.randn(2, 4, 64))
