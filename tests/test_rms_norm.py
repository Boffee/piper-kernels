"""Contract, numerical, strided, and compiler tests for generalized rms_norm."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, nullcontext
from typing import Any

import pytest
import torch
from _accelerators import mock_cuda_target, mock_triton_driver
from _oracles import standard_dtype_tolerance
from _triton_inspection import capture_triton_launches
from torch._dynamo.testing import CompileCounterWithBackend
from torch._higher_order_ops.triton_kernel_wrap import identify_accessed_tensors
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

_BF16, _FP16, _FP32 = torch.bfloat16, torch.float16, torch.float32
_p = pytest.param
_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm")
_DEVICES = [_p("cuda", marks=[pytest.mark.gpu, _gpu])]


# ---------------------------------------------------------------------------
# Local test helpers
# ---------------------------------------------------------------------------


def _expect_err(
    match: str, fn: Callable[[], object], exc: type[BaseException] = ValueError
) -> None:
    with pytest.raises(exc, match=match):
        fn()


@contextmanager
def _single_frame_compile[F: Callable[..., Any]](fn: F, *, dynamic: bool = True) -> Iterator[F]:
    torch.compiler.reset()
    counter = CompileCounterWithBackend("inductor")
    try:
        yield torch.compile(fn, backend=counter, fullgraph=True, dynamic=dynamic)  # type: ignore[misc]
        assert counter.frame_count == 1
    finally:
        torch.compiler.reset()


def _graph_replay[T](
    fn: Callable[[], T],
    reloads: Sequence[tuple[torch.Tensor, torch.Tensor]],
    *,
    warmup: Callable[[], object] | None = None,
) -> T:
    (warmup or fn)()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fn()
    for dst, src in reloads:
        dst.copy_(src)
    graph.replay()
    torch.cuda.synchronize()
    return out


def _check_rms_norm_parity(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    *,
    residual: torch.Tensor | None = None,
    expected_launch: str | None = None,
    exact_residual: bool = True,
    check_x_unchanged: bool = False,
    **norm_kw: Any,
) -> torch.Tensor:
    x_ref = x.clone()
    res_ref = None if residual is None else (x_ref if residual is x else residual.clone())
    with torch.inference_mode():
        cm: Any = capture_triton_launches() if expected_launch is not None else nullcontext()
        with cm as launches:
            actual = rms_norm(x, weight, residual=residual, **norm_kw)
        if expected_launch == "exact":
            assert launches == ["rms_norm_kernel"], launches
        elif expected_launch == "present":
            assert "rms_norm_kernel" in launches, launches
        expected = rms_norm_reference(x_ref, weight, residual=res_ref, **norm_kw)
    rtol, atol = standard_dtype_tolerance(x.dtype)
    assert (actual.dtype, actual.device) == (x.dtype, x.device)
    if check_x_unchanged:
        torch.testing.assert_close(x, x_ref, rtol=0.0, atol=0.0)
    if residual is not None and res_ref is not None:
        r_rtol, r_atol = (0.0, 0.0) if exact_residual else (rtol, atol)
        torch.testing.assert_close(residual, res_ref, rtol=r_rtol, atol=r_atol)
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
    return actual


# ---------------------------------------------------------------------------
# GPU numerical parity tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    ("dtype", "shape", "w_mode", "weight_offset", "gate_mode", "norm_before_gate", "with_res"),
    [
        # Plain (no residual)
        _p(_BF16, (2, 3, 64), "none", 0.0, None, True, False, id="bf16-h64-weightless"),
        _p(_BF16, (2, 3, 128), "1d", 0.0, None, True, False, id="bf16-h128-plain"),
        _p(_BF16, (2, 3, 160), "1d", 1.0, None, True, False, id="bf16-h160-zero-centered"),
        _p(_BF16, (2, 3, 2048), "1d", 0.0, "silu", True, False, id="bf16-h2048-gated-silu"),
        _p(_BF16, (2, 3, 5120), "1d", 0.0, "sigmoid", True, False, id="bf16-h5120-gated-sigmoid"),
        _p(_FP16, (2, 3, 64), "1d", 1.0, None, True, False, id="fp16-h64-zero-centered"),
        _p(_FP16, (2, 3, 160), "1d", 0.0, "silu", True, False, id="fp16-h160-gated-silu"),
        _p(_FP16, (2, 3, 2048), "none", 0.0, None, True, False, id="fp16-h2048-weightless"),
        _p(_FP16, (2, 3, 5120), "1d", 0.0, None, True, False, id="fp16-h5120-plain"),
        _p(_FP32, (2, 3, 128), "1d", 0.0, "sigmoid", True, False, id="fp32-h128-gated-sigmoid"),
        _p(_FP32, (2, 3, 2048), "1d", 1.0, None, True, False, id="fp32-h2048-zero-centered"),
        _p(_FP32, (2, 3, 5120), "1d", 0.0, "silu", True, False, id="fp32-h5120-gated-silu"),
        # Residual (single-pass + two-pass h=9216)
        _p(_BF16, (2, 3, 64), "none", 0.0, None, True, True, id="res-bf16-h64-weightless"),
        _p(_BF16, (2, 3, 160), "1d", 0.0, None, True, True, id="res-bf16-h160-plain"),
        _p(_BF16, (2, 3, 2048), "1d", 1.0, None, True, True, id="res-bf16-h2048-zero-centered"),
        _p(_BF16, (2, 3, 5120), "1d", 0.0, "silu", True, True, id="res-bf16-h5120-gated-silu"),
        _p(_BF16, (2, 3, 9216), "1d", 0.0, "sigmoid", True, True, id="res-bf16-h9216-gated-sig"),
        _p(_BF16, (2, 3, 9216), "none", 0.0, None, True, True, id="res-bf16-h9216-weightless"),
        _p(_FP16, (2, 3, 160), "1d", 1.0, None, True, True, id="res-fp16-h160-zero-centered"),
        _p(_FP16, (2, 3, 2048), "1d", 0.0, "sigmoid", True, True, id="res-fp16-h2048-gated-sig"),
        _p(_FP16, (2, 3, 9216), "1d", 0.0, "silu", True, True, id="res-fp16-h9216-gated-silu"),
        _p(_FP32, (2, 3, 64), "1d", 0.0, "silu", True, True, id="res-fp32-h64-gated-silu"),
        _p(_FP32, (2, 3, 5120), "1d", 1.0, None, True, True, id="res-fp32-h5120-zero-centered"),
        _p(_FP32, (2, 3, 9216), "1d", 0.0, None, True, True, id="res-fp32-h9216-plain"),
        # Grouped 2-D weight
        _p(_BF16, (2, 3, 2, 2048), "2d", 0.0, None, True, False, id="grp-bf16-g2-h2048-plain"),
        _p(_BF16, (2, 3, 4, 2560), "2d", 1.0, None, True, True, id="grp-bf16-g4-h2560-zero-res"),
        _p(_BF16, (2, 3, 4, 5120), "2d", 1.0, "silu", True, True, id="grp-bf16-g4-h5120-silu-res"),
        _p(_BF16, (2, 3, 2, 9216), "2d", 0.0, "sigmoid", True, False, id="grp-bf16-g2-h9216-sig"),
        _p(_BF16, (2, 3, 2, 9216), "2d", 1.0, "silu", True, True, id="grp-bf16-g2-h9216-silu-res"),
        _p(_FP16, (2, 3, 2, 2048), "2d", 1.0, "silu", True, True, id="grp-fp16-g2-h2048-silu-res"),
        _p(_FP16, (2, 3, 4, 5120), "2d", 0.0, "sigmoid", True, False, id="grp-fp16-g4-h5120-sig"),
        _p(_FP16, (2, 3, 2, 9216), "2d", 0.0, None, True, False, id="grp-fp16-g2-h9216-plain"),
        _p(_FP32, (2, 3, 4, 2560), "2d", 0.0, "sigmoid", True, False, id="grp-fp32-g4-h2560-sig"),
        _p(_FP32, (2, 3, 2, 9216), "2d", 1.0, None, True, True, id="grp-fp32-g2-h9216-zero-res"),
        # Mamba2-style gate-before-norm (norm_before_gate=False)
        _p(_BF16, (2, 3, 128), "1d", 1.0, "silu", False, False, id="gbn-bf16-d128-silu-nores"),
        _p(_BF16, (2, 3, 2048), "1d", 1.0, "sigmoid", False, True, id="gbn-bf16-d2048-sig-res"),
        _p(_BF16, (2, 3, 9216), "1d", 1.0, "silu", False, True, id="gbn-bf16-d9216-silu-res"),
        _p(_BF16, (2, 3, 9216), "1d", 1.0, "sigmoid", False, False, id="gbn-bf16-d9216-sig-nores"),
        _p(_FP16, (2, 3, 128), "1d", 1.0, "sigmoid", False, True, id="gbn-fp16-d128-sig-res"),
        _p(_FP16, (2, 3, 2048), "1d", 1.0, "silu", False, False, id="gbn-fp16-d2048-silu-nores"),
        _p(_FP16, (2, 3, 9216), "1d", 1.0, "sigmoid", False, True, id="gbn-fp16-d9216-sig-res"),
        _p(_FP32, (2, 3, 2048), "1d", 1.0, "silu", False, True, id="gbn-fp32-d2048-silu-res"),
        _p(_FP32, (2, 3, 9216), "1d", 1.0, "silu", False, False, id="gbn-fp32-d9216-silu-nores"),
    ],
)
def test_rms_norm_matches_reference(
    device: str,
    dtype: torch.dtype,
    shape: tuple[int, ...],
    w_mode: str,
    weight_offset: float,
    gate_mode: NormGateType | None,
    norm_before_gate: bool,
    with_res: bool,
) -> None:
    h = shape[-1]
    torch.manual_seed(401 + h + int(with_res) * 100 + int(not norm_before_gate) * 1000)
    x = torch.randn(shape, device=device, dtype=dtype)
    w_shape = (shape[-2], h) if w_mode == "2d" else (h,)
    weight = None if w_mode == "none" else torch.randn(w_shape, device=device, dtype=dtype)
    gate = torch.randn_like(x) if gate_mode is not None else None
    res = torch.randn_like(x) if with_res else None
    kw: dict[str, Any] = {
        "gate": gate,
        "gate_type": "silu" if gate_mode is None else gate_mode,
        "eps": 1e-6 if norm_before_gate else 1e-5,
        "weight_offset": weight_offset,
        "norm_before_gate": norm_before_gate,
    }
    if not norm_before_gate:
        assert gate is not None
        assert weight is not None
        x, kw["gate"], weight = x * 0.5, gate * 1.5, weight * 0.3
        res = None if res is None else res * 0.5
        res_cmp = None if res is None else res.clone()
        actual = _check_rms_norm_parity(x, weight, residual=res, expected_launch="present", **kw)
        with torch.inference_mode():
            norm_first = rms_norm_reference(
                x, weight, residual=res_cmp, **{**kw, "norm_before_gate": True}
            )
        assert (actual.float() - norm_first.float()).abs().max().item() > 0.1
        return
    _check_rms_norm_parity(
        x,
        weight,
        residual=res,
        exact_residual=w_mode != "2d",
        check_x_unchanged=with_res and w_mode != "2d",
        **kw,
    )


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    ("dtype", "hidden_dim", "in_w", "in_off", "out_w", "out_off", "gate_mode"),
    [
        _p(_BF16, 128, True, 0.0, True, 0.0, None, id="bf16-d128-plain"),
        _p(_BF16, 6656, True, 1.0, True, 1.0, None, id="bf16-d6656-gemma"),
        _p(_BF16, 9216, False, 0.0, False, 0.0, None, id="bf16-d9216-wless"),
        _p(_BF16, 9216, True, 0.5, True, 1.0, "silu", id="bf16-d9216-silu"),
        _p(_FP16, 128, False, 0.0, False, 0.0, None, id="fp16-d128-wless"),
        _p(_FP16, 6656, True, 0.5, True, 1.0, "silu", id="fp16-d6656-silu"),
        _p(_FP16, 9216, True, 1.0, True, 1.0, None, id="fp16-d9216-gemma"),
        _p(_FP32, 6656, True, 0.0, True, 0.0, None, id="fp32-d6656-plain"),
        _p(_FP32, 9216, True, 0.5, True, 1.0, "silu", id="fp32-d9216-silu"),
    ],
)
def test_rms_norm_input_norm_matches_reference(
    device: str,
    dtype: torch.dtype,
    hidden_dim: int,
    in_w: bool,
    in_off: float,
    out_w: bool,
    out_off: float,
    gate_mode: NormGateType | None,
) -> None:
    torch.manual_seed(1500 + hidden_dim)
    x = torch.randn(2, 3, hidden_dim, device=device, dtype=dtype)
    iw = torch.randn(hidden_dim, device=device, dtype=dtype) if in_w else None
    ow = torch.randn(hidden_dim, device=device, dtype=dtype) if out_w else None
    _check_rms_norm_parity(
        x,
        ow,
        gate=torch.randn_like(x) if gate_mode is not None else None,
        gate_type="silu" if gate_mode is None else gate_mode,
        eps=1e-6,
        weight_offset=out_off,
        residual=torch.randn_like(x),
        input_norm=Norm.rms(iw, eps=1e-5, weight_offset=in_off),
        expected_launch="exact",
        exact_residual=False,
        check_x_unchanged=True,
    )


# ---------------------------------------------------------------------------
# Strided views, aliasing, fallbacks, autograd, and empty edges
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _DEVICES)
def test_rms_norm_strided_alias_and_fallbacks(device: str) -> None:
    def _r(*shape: int, dtype: torch.dtype = _BF16) -> torch.Tensor:
        return torch.randn(shape, device=device, dtype=dtype)

    torch.manual_seed(411)
    packed = _r(2, 7, 48 * 128)
    x_4d = packed[..., : 16 * 128].view(2, 7, 16, 128)
    g_4d = packed[..., 16 * 128 : 32 * 128].view(2, 7, 16, 128)
    res_4d = _r(2, 7, 32 * 128)[..., : 16 * 128].view(2, 7, 16, 128)
    assert (x_4d.is_contiguous(), res_4d.is_contiguous()) == (False, False)
    w = _r(128, dtype=_FP32)

    views = (
        (x_4d, res_4d, g_4d),
        (_r(128), _r(128), None),
        (_r(2, 3, 2, 4, 128).transpose(1, 3), _r(2, 3, 2, 4, 128).transpose(1, 3), None),
        (_r(2, 5, 256)[..., ::2], _r(2, 5, 256)[..., ::2], None),
        (torch._neg_view(x_4d), _r(2, 7, 16, 128), torch._neg_view(g_4d)),
    )
    for inp, res, gate in views:
        _check_rms_norm_parity(inp, w, gate=gate, gate_type="sigmoid")
        _check_rms_norm_parity(inp, w, gate=gate, gate_type="sigmoid", residual=res)

    for dim in (128, 9216):
        ax, buf = _r(2, 3, dim), _r(2, dim)
        _check_rms_norm_parity(ax, _r(dim), weight_offset=1.0, residual=ax)
        _check_rms_norm_parity(
            buf,
            _r(dim),
            residual=buf,
            input_norm=Norm.rms(_r(dim), eps=1e-5, weight_offset=1.0),
            exact_residual=False,
        )

    inter_buf = _r(64)
    for shape, strides in (((3, 2), (2, 3)), ((3, 2, 4), (8, 12, 1)), ((2, 2, 2), (2, 3, 6))):
        _check_rms_norm_parity(
            _r(*shape), _r(shape[-1]), residual=torch.as_strided(inter_buf, shape, strides)
        )

    _check_rms_norm_parity(_r(2, 6, 4, 256)[:, ::2], _r(8, 512)[::2, ::2], weight_offset=1.0)
    xg, wg = _r(2, 4, 256), _r(4, 256)
    gg = torch.randn_like(xg)
    for w_opt in (wg, None):
        _check_rms_norm_parity(xg, w_opt, gate=gg, gate_type="silu", norm_before_gate=False)
    _check_rms_norm_parity(
        xg,
        wg,
        residual=torch.randn_like(xg),
        input_norm=Norm.rms(_r(256), eps=1e-5, weight_offset=1.0),
        exact_residual=False,
    )
    for dim in (256, 9216):
        xd = _r(2, dim)
        _check_rms_norm_parity(
            xd,
            _r(dim),
            gate=torch.randn_like(xd),
            gate_type="sigmoid",
            norm_before_gate=False,
            eps=1e-6,
            weight_offset=1.0,
            residual=torch.randn_like(xd),
            input_norm=Norm.rms(_r(dim * 2)[::2], eps=1e-5, weight_offset=1.0),
            expected_launch="exact",
            exact_residual=False,
        )
    _check_rms_norm_parity(
        _r(2, 3, 256)[..., ::2],
        _r(128, dtype=_FP32),
        residual=_r(2, 3, 256)[..., ::2],
        input_norm=Norm.rms(torch._neg_view(_r(128, dtype=_FP32)), eps=1e-5),
        exact_residual=False,
    )


@pytest.mark.gpu
@_gpu
def test_rms_norm_autograd_and_empty_edges() -> None:
    def _rg(*shape: int) -> torch.Tensor:
        return torch.randn(shape, device="cuda", dtype=_FP32, requires_grad=True)

    for gtype, nbg, shape, grad_tol in (
        ("sigmoid", True, (2, 4, 64), 1e-5),
        ("silu", False, (2, 3, 128), 1e-4),
        ("sigmoid", False, (2, 3, 128), 1e-4),
    ):
        x, w, g = _rg(*shape), _rg(shape[-1]), _rg(*shape)
        xr, wr, gr = (t.detach().clone().requires_grad_(True) for t in (x, w, g))
        grad_out = torch.ones_like(x) if nbg else torch.randn_like(x)
        kw: dict[str, Any] = {"gate_type": gtype, "weight_offset": 1.0, "norm_before_gate": nbg}
        ya, yr = rms_norm(x, w, gate=g, **kw), rms_norm_reference(xr, wr, gate=gr, **kw)
        torch.testing.assert_close(ya, yr, rtol=1e-5, atol=1e-5)
        ya.backward(grad_out)
        yr.backward(grad_out)
        for got, ref in ((x.grad, xr.grad), (w.grad, wr.grad), (g.grad, gr.grad)):
            assert got is not None
            assert ref is not None
            torch.testing.assert_close(got, ref, rtol=grad_tol, atol=grad_tol)

    xg, wg = _rg(2, 4, 128), _rg(4, 128)
    rms_norm(xg, wg, weight_offset=1.0).sum().backward()
    assert (xg.grad is not None, wg.grad is not None) == (True, True)

    empty_y = rms_norm(torch.empty((2, 0, 128), device="cuda", dtype=_BF16))
    assert (empty_y.shape, empty_y.requires_grad) == ((2, 0, 128), False)
    assert rms_norm(
        torch.empty((2, 0, 64), device="cuda", dtype=_BF16),
        torch.randn(64, device="cuda", dtype=_BF16),
        residual=torch.empty((2, 0, 64), device="cuda", dtype=_BF16),
    ).shape == (2, 0, 64)

    for x_shape, x_dt, x_grad, with_g in (
        ((0, 64), _BF16, True, True),
        ((0, 64), _FP32, False, False),
        ((2, 0), _FP32, True, False),
    ):
        xe = torch.empty(x_shape, device="cuda", dtype=x_dt, requires_grad=x_grad)
        we = _rg(x_shape[-1])
        ge = torch.empty(x_shape, device="cuda", dtype=x_dt, requires_grad=True) if with_g else None
        ye = rms_norm(xe, we, gate=ge, gate_type="sigmoid")
        assert (ye.requires_grad, ye.grad_fn is not None) == (True, True)
        ye.sum().backward()
        assert we.grad is not None
        torch.testing.assert_close(we.grad, torch.zeros_like(we))
        if x_grad:
            assert xe.grad is not None
            assert xe.grad.shape == x_shape
        if ge is not None:
            assert ge.grad is not None
            assert ge.grad.shape == x_shape


# ---------------------------------------------------------------------------
# torch.compile(fullgraph=True, dynamic=True), CUDA Graphs, multi-GPU, & TTIR
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _DEVICES)
def test_rms_norm_compile_fullgraph_dynamic(device: str) -> None:
    torch.manual_seed(1455)

    def _r(*shape: int) -> torch.Tensor:
        return torch.randn(shape, device=device, dtype=_BF16)

    def _check(
        shapes: Sequence[tuple[int, ...]],
        fn: Callable[..., torch.Tensor],
        ref_fn: Callable[..., torch.Tensor],
        *,
        kind: str = "x",
        dynamic: bool = True,
        res_tol: float = 0.0,
    ) -> None:
        with _single_frame_compile(fn, dynamic=dynamic) as compiled, torch.no_grad():
            for shape in shapes:
                x = _r(*shape)
                x_orig = x.clone()
                if kind == "x_gate":
                    g = _r(*shape)
                    torch.testing.assert_close(compiled(x, g), ref_fn(x, g), rtol=1e-2, atol=1e-2)
                elif kind == "x_res":
                    r = _r(*shape)
                    r_ref = r.clone()
                    got, exp = compiled(x, r), ref_fn(x, r_ref)
                    torch.testing.assert_close(x, x_orig, rtol=0.0, atol=0.0)
                    torch.testing.assert_close(r, r_ref, rtol=res_tol, atol=res_tol)
                    torch.testing.assert_close(got, exp, rtol=1e-2, atol=1e-2)
                else:
                    torch.testing.assert_close(compiled(x), ref_fn(x), rtol=1e-2, atol=1e-2)
                    torch.testing.assert_close(x, x_orig, rtol=0.0, atol=0.0)

    w128 = _r(128)
    _check(
        ((2, 5, 32, 128), (3, 7, 32, 128)),
        lambda x, g: rms_norm(x, w128, gate=g, gate_type="sigmoid"),
        lambda x, g: rms_norm_reference(x, w128, gate=g, gate_type="sigmoid"),
        kind="x_gate",
    )
    _check(
        ((2, 4, 16, 128),),
        lambda x, g: rms_norm(
            torch._neg_view(x), w128, gate=torch._neg_view(g), gate_type="sigmoid"
        ),
        lambda x, g: rms_norm_reference(-x, w128, gate=-g, gate_type="sigmoid"),
        kind="x_gate",
        dynamic=False,
    )
    for dim in (128, 5120, 9216):
        wd = _r(dim)
        _check(
            ((2, 3, dim), (3, 5, dim)),
            lambda x, r, _w=wd: rms_norm(x, _w, weight_offset=1.0, residual=r),
            lambda x, r, _w=wd: rms_norm_reference(x, _w, weight_offset=1.0, residual=r),
            kind="x_res",
        )
    _check(
        ((2, 4, 128),),
        lambda x: rms_norm(x, w128, weight_offset=1.0),
        lambda x: rms_norm_reference(x, w128, weight_offset=1.0),
    )
    wg = _r(4, 2048)
    _check(
        ((2, 4, 2048), (5, 4, 2048)),
        lambda x, r: rms_norm(x, wg, weight_offset=1.0, residual=r),
        lambda x, r: rms_norm_reference(x, wg, weight_offset=1.0, residual=r),
        kind="x_res",
        res_tol=1e-2,
    )
    for dim in (256, 9216):
        wc, in_cfg = _r(dim), Norm.rms(_r(dim), eps=1e-5, weight_offset=1.0)
        _check(
            ((2, dim), (5, dim)),
            lambda x, g, _w=wc: rms_norm(
                x, _w, gate=g, gate_type="silu", weight_offset=1.0, norm_before_gate=False
            ),
            lambda x, g, _w=wc: rms_norm_reference(
                x, _w, gate=g, gate_type="silu", weight_offset=1.0, norm_before_gate=False
            ),
            kind="x_gate",
        )
        _check(
            ((2, dim), (5, dim)),
            lambda x, r, _w=wc, _in=in_cfg: rms_norm(
                x, _w, eps=1e-5, weight_offset=1.0, residual=r, input_norm=_in
            ),
            lambda x, r, _w=wc, _in=in_cfg: rms_norm_reference(
                x, _w, eps=1e-5, weight_offset=1.0, residual=r, input_norm=_in
            ),
            kind="x_res",
            res_tol=1e-2,
        )


@pytest.mark.gpu
@_gpu
def test_rms_norm_cudagraph_and_noncurrent_device() -> None:
    torch.manual_seed(756)

    def _r(*shape: int, dev: str | torch.device = "cuda") -> torch.Tensor:
        return torch.randn(shape, device=dev, dtype=_BF16)

    def _check_graph(
        shape: tuple[int, ...],
        w: torch.Tensor,
        *,
        with_gate: bool = False,
        with_res: bool = True,
        res_tol: float = 0.0,
        **kw: Any,
    ) -> None:
        sx, nx = _r(*shape), _r(*shape)
        sg, sr = (torch.randn_like(sx) if f else None for f in (with_gate, with_res))
        ng, nr = (torch.randn_like(sx) if f else None for f in (with_gate, with_res))
        nr_ref = None if nr is None else nr.clone()
        reloads = [
            (a, b) for a, b in ((sx, nx), (sg, ng), (sr, nr)) if a is not None and b is not None
        ]
        out = _graph_replay(
            lambda: rms_norm(sx, w, gate=sg, residual=sr, **kw),
            reloads,
            warmup=lambda: rms_norm(
                sx, w, gate=sg, residual=None if sr is None else sr.clone(), **kw
            ),
        )
        torch.testing.assert_close(
            out, rms_norm_reference(nx, w, gate=ng, residual=nr_ref, **kw), rtol=1e-2, atol=1e-2
        )
        if sr is not None and nr_ref is not None:
            torch.testing.assert_close(sr, nr_ref, rtol=res_tol, atol=res_tol)

    w128, w2k = _r(128), _r(2048)
    with torch.inference_mode():
        _check_graph((2, 4, 48, 128), w128, with_gate=True, with_res=False, gate_type="sigmoid")
        _check_graph((2, 4, 48, 128), w128, with_gate=True, with_res=True, gate_type="sigmoid")
        _check_graph((4, 4, 2048), _r(4, 2048), res_tol=1e-2, weight_offset=1.0)
        _check_graph((3, 2048), w2k, with_gate=True, norm_before_gate=False)
        _check_graph(
            (3, 2048), w2k, res_tol=1e-2, input_norm=Norm.rms(_r(2048), eps=1e-5, weight_offset=1.0)
        )

    if torch.cuda.device_count() >= 2:
        with torch.cuda.device(0):
            dev1 = torch.device("cuda", 1)
            x1 = _r(2, 4, 48, 128, dev=dev1)
            g1, h1, w1 = torch.randn_like(x1), torch.randn_like(x1), _r(128, dev=dev1)
            h1_ref = h1.clone()
            with torch.inference_mode():
                y1 = rms_norm(x1, w1, gate=g1, gate_type="silu", residual=h1)
                y1_ref = rms_norm_reference(x1, w1, gate=g1, gate_type="silu", residual=h1_ref)
                y1_g = rms_norm(_r(2, 4, 256, dev=dev1), _r(4, 256, dev=dev1), weight_offset=1.0)
            assert (torch.cuda.current_device(), y1.device, y1_g.device) == (0, dev1, dev1)
            torch.testing.assert_close(h1, h1_ref, rtol=0.0, atol=0.0)
            torch.testing.assert_close(y1, y1_ref, rtol=1e-2, atol=1e-2)


def _fill(value: object, names: str) -> dict[str, object]:
    return dict.fromkeys(names.split(), value)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("hidden_dim", [2048, 9216], ids=["single-pass", "two-pass"])
def test_rms_norm_kernel_ttir_writes(device: str, hidden_dim: int) -> None:
    """Verify single/two-pass rms_norm_kernel reports exact TTIR write targets."""
    x = torch.randn(2, hidden_dim, device=device, dtype=_BF16)
    res, y = torch.randn_like(x), torch.empty_like(x)
    in_w = torch.randn(hidden_dim, device=device, dtype=_BF16)
    sp = hidden_dim <= 8192
    base: dict[str, object] = {
        **_fill(0, "sx0 sx1 sr0 sr1 sw_group sw sg0 sg1"),
        **_fill(hidden_dim, "sx2 sr2 sg2 sy_row hidden_dim"),
        **_fill(1, "n1 n2 num_groups in_sw"),
        **_fill(False, "has_weight is_grouped_weight has_weight_offset has_gate gate_is_sigmoid"),
        **_fill(1e-6, "eps in_eps"),
        **_fill(0.0, "weight_offset in_weight_offset"),
        **_fill(x, "x_ptr w_ptr gate_ptr"),
        "norm_before_gate": True,
        "is_2d_strided": True,
        "single_pass": sp,
        "block_d": 2048 if sp else 1024,
    }
    for has_res, has_in, has_rms, store_out in (
        (False, False, True, True),
        (True, False, True, True),
        (True, True, True, True),
        (True, True, False, True),
        (True, True, False, False),
    ):
        kw = {
            **base,
            "res_ptr": res if has_res else y,
            "y_ptr": y if store_out else res,
            "in_w_ptr": in_w if has_in else x,
            "has_residual": has_res,
            "has_input_norm": has_in,
            "has_input_norm_weight": has_in,
            "has_rms_norm": has_rms,
            "store_out": store_out,
        }
        acc = identify_accessed_tensors(rms_norm_kernel, kw, {})
        expected = sorted((["res_ptr"] if has_res else []) + (["y_ptr"] if store_out else []))
        assert sorted(d.name for d in acc.read_writes.writes) == expected


# ---------------------------------------------------------------------------
# Portable validation, meta/FakeTensor tracing, CPU rejection, and Norm API
# ---------------------------------------------------------------------------


def test_rms_norm_meta_fake_and_cpu_reference() -> None:
    def _m(*shape: int, dtype: torch.dtype = _BF16, **kw: Any) -> torch.Tensor:
        return torch.empty(shape, device="meta", dtype=dtype, **kw)

    meta_y = rms_norm(_m(2, 3, 128))
    assert (meta_y.device.type, meta_y.shape, meta_y.requires_grad) == ("meta", (2, 3, 128), False)
    for meta_shape in ((2, 3, 64), (0, 64)):
        my = rms_norm(
            _m(*meta_shape, dtype=_FP32, requires_grad=True),
            _m(64, dtype=_FP32, requires_grad=True),
        )
        assert (my.device.type, my.shape, my.requires_grad, my.grad_fn is not None) == (
            "meta",
            meta_shape,
            True,
            True,
        )

    meta_res_y = rms_norm(_m(2, 3, 128), residual=_m(2, 3, 128))
    assert (meta_res_y.device.type, meta_res_y.shape) == ("meta", (2, 3, 128))
    mx_g, mw_g = _m(2, 3, 4, 64), _m(4, 64)
    assert rms_norm(mx_g, mw_g, weight_offset=1.0, residual=_m(2, 3, 4, 64)).shape == mx_g.shape

    mx_in, mres_in, mw_in = _m(2, 4, 64), _m(2, 4, 64), _m(64)
    in_meta = Norm.rms(mw_in, eps=1e-5, weight_offset=1.0)
    for w_out, in_n in ((mw_in, in_meta), (None, Norm.rms()), (mw_g, in_meta)):
        assert rms_norm(mx_in, w_out, residual=mres_in, input_norm=in_n).shape == mx_in.shape

    with FakeTensorMode():
        fake_y = rms_norm(
            torch.empty((2, 3, 4, 64), device="cuda", dtype=_BF16),
            torch.empty((4, 64), device="cuda", dtype=_BF16),
            residual=torch.empty((2, 3, 4, 64), device="cuda", dtype=_BF16),
        )
        assert fake_y.shape == (2, 3, 4, 64)

    w_e = torch.randn(64, dtype=_FP32, requires_grad=True)
    rms_norm_reference(
        torch.empty((0, 64), dtype=_BF16, requires_grad=True),
        w_e,
        gate=torch.empty((0, 64), dtype=_BF16, requires_grad=True),
        gate_type="sigmoid",
    ).sum().backward()
    assert w_e.grad is not None
    torch.testing.assert_close(w_e.grad, torch.zeros_like(w_e))


def test_rms_norm_validation_and_cpu_rejection() -> None:
    def _m(*shape: int, dtype: torch.dtype = _BF16, **kw: Any) -> torch.Tensor:
        return torch.empty(shape, device="meta", dtype=dtype, **kw)

    x, h, w = (
        torch.randn(4, 64, dtype=_BF16),
        torch.full((4, 64), 3.0, dtype=_BF16),
        torch.randn(64, dtype=_BF16),
    )
    h_orig, h_ver = h.clone(), h._version
    xg, w_2d = torch.randn(2, 3, 4, 64, dtype=_BF16), torch.randn(4, 64, dtype=_BF16)
    res_g, res_g_orig = (t := torch.randn_like(xg)), t.clone()
    mx, mres, mw, mw_g = _m(2, 4, 64), _m(2, 4, 64), _m(64), _m(4, 64)

    for exc, match, fn in (
        (TypeError, r"torch\.Tensor", lambda: rms_norm([1.0])),  # type: ignore[arg-type]
        (
            TypeError,
            "norm_before_gate must be a bool",
            lambda: rms_norm(x, w, gate=x, norm_before_gate=0),
        ),  # type: ignore[arg-type]
        (TypeError, r"torch\.Tensor", lambda: rms_norm(x, w, residual=[1.0])),  # type: ignore[arg-type]
        (
            TypeError,
            "residual_scale",
            lambda: rms_norm(xg, w_2d, residual=res_g, residual_scale=torch.ones(2, 3, 4)),
        ),  # type: ignore[call-arg]
        (
            TypeError,
            "rms_norm input_norm must be a Norm",
            lambda: rms_norm(mx, mw, residual=mres, input_norm=mw),
        ),  # type: ignore[arg-type]
        (RuntimeError, "autograd", lambda: rms_norm(x.clone().requires_grad_(True), w, residual=h)),
        (RuntimeError, "autograd", lambda: rms_norm(x, w, residual=h.clone().requires_grad_(True))),
        (RuntimeError, "autograd", lambda: rms_norm(x, w.clone().requires_grad_(True), residual=h)),
        (
            RuntimeError,
            "autograd",
            lambda: rms_norm(
                mx, mw, residual=mres, input_norm=Norm.rms(_m(64, requires_grad=True))
            ),
        ),
    ):
        _expect_err(match, fn, exc)
    gpu_msg = "requires a supported CUDA or ROCm GPU"
    for match, kw in (
        ("weight_offset", {"weight": None, "weight_offset": 1.0}),
        ("gate_type", {"gate": x, "gate_type": "relu"}),
        ("non-negative", {"eps": -1e-6}),
        ("gate shape", {"gate": torch.randn(4, 32, dtype=_BF16)}),
        ("norm_before_gate=False requires gate", {"weight": w, "norm_before_gate": False}),
        ("residual shape", {"weight": w, "residual": torch.randn(2, 64, dtype=_BF16)}),
        ("residual dtype", {"weight": w, "residual": torch.randn(4, 64, dtype=_FP32)}),
        ("negated or conjugated", {"weight": w, "residual": torch._neg_view(h)}),
        ("broadcast or negative strides", {"weight": w, "residual": h[:1].expand(4, 64)}),
        (
            r"residual must be disjoint from input_norm\.weight",
            {"weight": w, "residual": h, "input_norm": Norm.rms(h[0])},
        ),
        ("residual must be disjoint from weight", {"weight": h[0], "residual": h}),
        ("residual must be disjoint from gate", {"weight": w, "gate": h, "residual": h}),
        (gpu_msg, {"weight": w}),
        (gpu_msg, {"weight": w, "weight_offset": 1.0, "residual": h}),
        (gpu_msg, {"weight": w, "residual": h, "input_norm": Norm.rms(w)}),
    ):
        _expect_err(match, lambda _kw=kw: rms_norm(x, **_kw))
    _expect_err("at least 2 dimensions", lambda: rms_norm(torch.randn(64, dtype=_BF16), w_2d))
    _expect_err("weight must have shape", lambda: rms_norm(xg, torch.randn(2, 64, dtype=_BF16)))
    _expect_err("input_norm requires residual", lambda: rms_norm(mx, mw, input_norm=Norm.rms(mw)))
    for match, w_out, in_n in (
        (r"does not support Norm\.layer", mw, Norm.layer(mw)),
        ("does not support gated Norm", mw, Norm.rms(mw, gate=mx)),
        (r"input_norm\.weight must have shape", mw, Norm.rms(_m(32))),
        (r"input_norm\.weight dtype", mw, Norm.rms(_m(64, dtype=_FP16))),
        (r"input_norm\.weight must be on", mw, Norm.rms(w)),
        (r"input_norm\.weight must have shape \[64\]", mw_g, Norm.rms(mw_g)),
    ):
        _expect_err(
            match, lambda _wo=w_out, _in=in_n: rms_norm(mx, _wo, residual=mres, input_norm=_in)
        )
    torch.testing.assert_close(h, h_orig, rtol=0.0, atol=0.0)
    assert h._version == h_ver
    torch.testing.assert_close(res_g, res_g_orig, rtol=0.0, atol=0.0)

    with torch.inference_mode():
        inf_h = torch.randn(4, 64, dtype=_BF16)
    inf_h_orig = inf_h.clone()
    _expect_err("InferenceMode", lambda: rms_norm(x, w, residual=inf_h), RuntimeError)
    torch.testing.assert_close(inf_h, inf_h_orig, rtol=0.0, atol=0.0)


def test_norm_value_object_and_factory_validation() -> None:
    """Verify frozen Norm API, defaults, equality/hashing, immutability, repr, and validation."""

    def _fields(n: Norm) -> tuple[object, ...]:
        return (
            n.name,
            n.is_gated,
            n._weight,
            n._bias,
            n._gate,
            n._eps_value,
            n._weight_offset_value,
            n._gate_type,
            n._norm_before_gate,
        )

    _expect_err(r"Construct Norm via Norm\.rms", Norm, TypeError)
    w, b, g = (
        torch.ones(64, dtype=_BF16),
        torch.zeros(64, dtype=_BF16),
        torch.ones(2, 64, dtype=_BF16),
    )

    n_default = Norm.rms()
    assert _fields(n_default) == ("rms", False, None, None, None, 1e-6, 0.0, "silu", True)
    assert repr(n_default) == "Norm.rms()"

    n_rms = Norm.rms(w)
    n_rms_e, n_rms_n = (
        Norm.rms(w, eps=1e-6, weight_offset=0.0),
        Norm.rms(w, eps=None, weight_offset=None),
    )
    assert n_rms == n_rms_e == n_rms_n
    assert hash(n_rms) == hash(n_rms_e) == hash(n_rms_n)
    assert {n_rms: 1}[n_rms_e] == 1
    assert n_rms != Norm.rms(w.clone())
    assert n_rms != Norm.layer(w)
    assert n_rms != "not a norm"

    n_gated = Norm.rms(
        w, eps=1e-5, weight_offset=1.0, gate=g, gate_type="sigmoid", norm_before_gate=False
    )
    n_gated_i = Norm.rms(
        w, eps=1e-5, weight_offset=1, gate=g, gate_type="sigmoid", norm_before_gate=False
    )
    assert _fields(n_gated) == ("rms", True, w, None, g, 1e-5, 1.0, "sigmoid", False)
    assert (n_gated, hash(n_gated)) == (n_gated_i, hash(n_gated_i))
    r_gated = repr(n_gated)
    assert r_gated.startswith("Norm.rms(")
    for tok in ("eps=1e-05", "weight_offset=1.0", "gate_type='sigmoid'", "norm_before_gate=False"):
        assert tok in r_gated

    n_layer = Norm.layer(w, b, eps=1e-5, weight_offset=0.5)
    assert _fields(n_layer) == ("layer", False, w, b, None, 1e-5, 0.5, "silu", True)
    assert repr(n_layer).startswith("Norm.layer(")
    assert "device='meta'" in repr(
        Norm.layer(
            torch.empty(32, device="meta", dtype=_BF16), torch.empty(32, device="meta", dtype=_BF16)
        )
    )

    with pytest.raises(AttributeError, match="immutable"):
        n_rms.name = "layer"  # type: ignore[misc]
    with pytest.raises(AttributeError, match="immutable"):
        del n_rms._eps

    for exc, match, fn in (
        (TypeError, "weight must be a Tensor or None", lambda: Norm.rms([1.0])),  # type: ignore[arg-type]
        (TypeError, "gate must be a Tensor or None", lambda: Norm.rms(gate=1.0)),  # type: ignore[arg-type]
        (TypeError, "weight must be a Tensor or None", lambda: Norm.layer(1.0)),  # type: ignore[arg-type]
        (TypeError, "bias must be a Tensor or None", lambda: Norm.layer(bias=1.0)),  # type: ignore[arg-type]
        (ValueError, "gate_type", lambda: Norm.rms(gate_type="tanh")),  # type: ignore[arg-type]
        (
            TypeError,
            "norm_before_gate must be a bool",
            lambda: Norm.rms(gate=g, norm_before_gate=0),
        ),  # type: ignore[arg-type]
        (
            ValueError,
            "norm_before_gate=False requires gate",
            lambda: Norm.rms(w, norm_before_gate=False),
        ),
        (ValueError, "weight_offset requires weight", lambda: Norm.rms(weight_offset=1.0)),
        (ValueError, "weight_offset requires weight", lambda: Norm.layer(weight_offset=1.0)),
        (TypeError, "eps", lambda: Norm.rms(eps=True)),
        (TypeError, "weight_offset", lambda: Norm.rms(w, weight_offset=False)),
    ):
        _expect_err(match, fn, exc)
    for bad_eps in (-1e-6, math.nan, math.inf, -math.inf):
        for ctor in (Norm.rms, Norm.layer):
            _expect_err("eps", lambda _c=ctor, _e=bad_eps: _c(w, eps=_e))
    for bad_off in (math.nan, math.inf, -math.inf):
        for ctor in (Norm.rms, Norm.layer):
            _expect_err("weight_offset", lambda _c=ctor, _o=bad_off: _c(w, weight_offset=_o))


def test_norm_op_rejections_across_all_operators() -> None:
    """Verify all 6 migrated ops reject unsupported Norm kinds, gated norms, and QuantizedWeight."""

    def _r(*shape: int, dtype: torch.dtype = _BF16) -> torch.Tensor:
        return torch.randn(shape, dtype=dtype)

    def _m(*shape: int, dtype: torch.dtype = _BF16) -> torch.Tensor:
        return torch.empty(shape, device="meta", dtype=dtype)

    w, b = torch.ones(64, dtype=_BF16), torch.zeros(64, dtype=_BF16)
    x_cpu, lin_w, w_q = _r(2, 64), _r(32, 64), ConvRotInt8Tensor.from_hp(_r(64, 64), group_size=64)
    q, k, v, beta = _r(1, 2, 2, 16), _r(1, 2, 2, 16), _r(1, 2, 2, 16), _r(1, 2, 2, dtype=_FP32)
    hc_x, hc_dw, hc_uw = _r(2, 4, 64), _r(8, 256), _r(4, 8)
    idx_cache = SparseIndexerKeyCache.empty(1, 4, 64, block_tokens=4, device="meta", dtype=_BF16)
    idx_rk, idx_g, idx_pos, idx_w = _m(1, 4, 64), _m(1, 4, 64), _m(1, dtype=torch.int32), _m(64)

    def _call_ops(norm: Any) -> tuple[Callable[[], object], ...]:
        return (
            lambda: prepare_input(x_cpu, lin_w, norm=norm),
            lambda: linear_projections(x_cpu, [lin_w], norm=norm),
            lambda: gated_delta_net(q, k, v, None, beta, norm=norm),
            lambda: hc_prepare(hc_x, hc_dw, hc_uw, norm=norm),
            lambda: all_reduce_reference([x_cpu], norm=norm),
        )

    for bad_norm in ("rms", 123):
        for fn in (
            *_call_ops(bad_norm),
            lambda _n=bad_norm: update_sparse_indexer_keys_(
                idx_rk, idx_cache, start_pos=idx_pos, norm=_n
            ),
        ):
            _expect_err("norm must be a Norm or None", fn, TypeError)
    for fn in _call_ops(Norm.layer(w, b, eps=1e-5, weight_offset=0.5)):
        _expect_err(r"does not support Norm\.layer", fn)
    idx_out = update_sparse_indexer_keys_(
        idx_rk, idx_cache, start_pos=idx_pos, norm=Norm.layer(idx_w)
    )
    assert (idx_out.shape, idx_out.dtype) == ((1,), torch.int32)
    for fn in (
        lambda: hc_prepare(hc_x, hc_dw, hc_uw, norm=Norm.rms(w, gate=hc_x)),
        lambda: update_sparse_indexer_keys_(
            idx_rk, idx_cache, start_pos=idx_pos, norm=Norm.rms(idx_w, gate=idx_g)
        ),
    ):
        _expect_err("does not support gated Norm", fn)
    for fn in (
        lambda: prepare_input(x_cpu, lin_w, norm=Norm.rms(w_q)),
        lambda: linear_projections(x_cpu, [lin_w], norm=Norm.rms(w_q)),
        lambda: hc_prepare(hc_x, hc_dw, hc_uw, norm=Norm.rms(w_q)),
    ):
        _expect_err(r"unquantized torch\.Tensor", fn, TypeError)


@pytest.mark.gpu
@_gpu
def test_rms_norm_empty_tensor_rejects_unsupported_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    weight = torch.randn(64, device="cuda", dtype=_BF16)
    x_empty = torch.empty((0, 64), device="cuda", dtype=_BF16)
    res_empty = torch.zeros((0, 64), device="cuda", dtype=_BF16)
    res_ver = res_empty._version

    mock_cuda_target(monkeypatch, (7, 5))
    mock_triton_driver(monkeypatch, backend="cuda", arch=75, device_index=x_empty.device.index or 0)
    _expect_err("requires a supported CUDA or ROCm GPU", lambda: rms_norm(x_empty, weight))
    _expect_err(
        "requires a supported CUDA or ROCm GPU",
        lambda: rms_norm(x_empty, weight, residual=res_empty),
    )
    assert res_empty._version == res_ver
