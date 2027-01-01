"""Contract tests for the unified ``piper_kernels.ops._ffn.ffn`` operator."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
from typing import Any
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
from _accelerators import (
    convrot_int8_w8a8_available,
    exact_gfx1201_available,
    forbid_device_probes,
    forbid_triton_driver,
    mock_cuda_target,
    mock_triton_driver,
    rdna4_available,
    sm8x_available,
    sm12x_available,
    sm80_plus_available,
)
from _compile_capture import AotTargetCapture, FunctionalTargetCapturePass, TargetCapturePass
from _oracles import InputCastCounter
from _trellis_fixtures import make_trellis_2d
from _triton_inspection import capture_triton_launches
from torch._dynamo.testing import CompileCounterWithBackend
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Replicate
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch.nn import functional as F  # noqa: N812
from torch.testing._internal.distributed.fake_pg import FakeStore
from torch.utils._python_dispatch import TorchDispatchMode

from piper_kernels._norm.validation import validate_norm
from piper_kernels._validation import balance_chunk_size
from piper_kernels.ops import (
    Activation,
    Norm,
    PreparedActivation,
    ffn,
    linear,
    linear_projections,
    moe_ffn,
    prepare_input,
)
from piper_kernels.ops._ffn.reference import apply_ffn_norm_reference, apply_residual, ffn_slice
from piper_kernels.ops._ffn.validation import (
    resolve_convrot_int8_chunk_rows,
    resolve_generic_chunk_rows,
)
from piper_kernels.ops._linear.convrot.int8 import reference as int8_reference
from piper_kernels.ops._linear.validation import resolve_grouped_norm_layout
from piper_kernels.weights import ConvRotInt8Tensor, QuantizedWeight
from piper_kernels.weights.trellis import TrellisLayout

_BF16 = torch.bfloat16
_SWIGLU = Activation.swiglu()
_gpu_skip = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm")
_trellis_skip = pytest.mark.skipif(
    not (sm80_plus_available() or rdna4_available()),
    reason="requires NVIDIA SM80+ or AMD RDNA4 for Trellis W8A8",
)
_int8_skip = pytest.mark.skipif(
    not convrot_int8_w8a8_available(),
    reason="requires an optimized ConvRot INT8 GPU backend",
)


def _gpu[T](fn: T) -> T:
    return pytest.mark.gpu(_gpu_skip(fn))


def _trellis_w8a8[T](fn: T) -> T:
    return pytest.mark.gpu(_trellis_skip(fn))


def _int8_gpu[T](fn: T) -> T:
    return pytest.mark.gpu(_int8_skip(fn))


def _raises(
    exc: type[BaseException], match: str | None, fn: Callable[..., Any], *args: Any, **kw: Any
) -> None:
    with pytest.raises(exc, match=match):
        fn(*args, **kw)


def _reference_ffn(  # noqa: PLR0913 - mirrors public ffn signature
    x: torch.Tensor,
    gu: torch.Tensor,
    down: torch.Tensor,
    *,
    gate_up_bias: torch.Tensor | None = None,
    down_bias: torch.Tensor | None = None,
    activation: Activation = _SWIGLU,
    norm: Norm | None = None,
    residual: torch.Tensor | None = None,
    residual_gate: torch.Tensor | None = None,
    residual_gate_indices: torch.Tensor | None = None,
    python_indexing: bool = True,
) -> torch.Tensor:
    """Reference FFN delegating to canonical ``ops._ffn.reference`` and ``linear``."""
    grouped_in_row = False
    flatten_groups = False
    if norm is not None and norm._affine_ref is not None and norm._affine_ref.ndim == 2:
        _, grouped_in_row, flatten_groups = resolve_grouped_norm_layout(
            x, norm._affine_ref, gu.shape[1], caller="FFN"
        )
    effective_x = apply_ffn_norm_reference(
        x,
        norm,
        grouped_in_row=grouped_in_row,
        flatten_groups=flatten_groups,
    )
    if isinstance(gu, QuantizedWeight) or isinstance(down, QuantizedWeight):
        proj = linear(prepare_input(effective_x, gu), gu, gate_up_bias)
        output = linear(prepare_input(proj, down, activation=activation), down, down_bias)
    else:
        output = ffn_slice(effective_x, gu, down, gate_up_bias, down_bias, activation)
    return apply_residual(
        output,
        residual=residual,
        residual_gate=residual_gate,
        residual_gate_indices=residual_gate_indices,
        python_indexing=python_indexing,
        out=None,
    )


def _make_weight(
    kind: str,
    out_f: int,
    in_f: int,
    *,
    dtype: torch.dtype,
    device: str | torch.device,
    seed: int,
    gs: int = 64,
    static_scale: float | None = None,
) -> torch.Tensor:
    torch.manual_seed(seed)
    src = torch.randn(out_f, in_f, dtype=dtype, device="cpu") * 0.05
    if kind == "dense":
        return src.to(device)
    act_s = None if static_scale is None else torch.tensor(static_scale, dtype=torch.float32)
    if kind == "convrot_int8":
        return ConvRotInt8Tensor.from_hp(src, group_size=gs, act_per_tensor_scale=act_s).to(device)
    if kind in ("convrot_trellis", "convrot_trellis_var"):
        widths: tuple[int, ...] | None = None
        if kind == "convrot_trellis_var":
            lo = TrellisLayout.from_code_bits(64, 3.0).bytes_per_block
            hi = TrellisLayout.from_code_bits(64, 5.5).bytes_per_block
            widths = (lo, (((lo + hi) // 2) // 4) * 4, hi)
        return make_trellis_2d(
            out_f,
            in_f,
            block_size=64,
            group_size=gs,
            dtype=dtype,
            device=device,
            widths=widths,
            act_per_tensor_scale=act_s,
            block_scale_range=(1, 200),
            seed=seed,
        )
    raise AssertionError(f"unknown weight kind {kind!r}")


def _make_pair(
    gu_kind: str,
    dn_kind: str,
    dims: tuple[int, int, int],
    *,
    act: Activation = _SWIGLU,
    dtype: torch.dtype = _BF16,
    device: str | torch.device = "cuda",
    seed: int = 1,
    gs: int = 64,
    scales: tuple[float | None, float | None] = (None, None),
) -> tuple[torch.Tensor, torch.Tensor]:
    h, inter, out_f = dims
    gu_rows = 2 * inter if act.is_gated else inter
    kw: dict[str, Any] = {"dtype": dtype, "device": device, "gs": gs}
    return (
        _make_weight(gu_kind, gu_rows, h, seed=seed, static_scale=scales[0], **kw),
        _make_weight(dn_kind, out_f, inter, seed=seed + 1, static_scale=scales[1], **kw),
    )


def _rel_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return ((actual.float() - expected.float()).norm() / expected.float().norm()).item()


def _fused_swiglu_kernel() -> str | None:
    if exact_gfx1201_available():
        return "int8_paired_gemm_amd_kernel"
    if sm12x_available():
        return "int8_tma_swiglu_gemm_nvidia_kernel"
    if sm8x_available():
        return "int8_async_copy_swiglu_gemm_nvidia_kernel"
    return None


def _prep_launches(launched: list[str]) -> list[str]:
    return [n for n in launched if "rotate" in n.lower() or "quantize" in n.lower()]


def _build_gate_and_out(
    res: torch.Tensor | None,
    shape: tuple[int, int, int],
    gate_mode: str,
    out_mode: str,
    *,
    sentinel: float,
    scale: float = 1.0,
) -> tuple[
    torch.Tensor | None, torch.Tensor | None, bool, torch.Tensor | None, torch.Tensor | None
]:
    b, s, out_f = shape
    dev = "cpu" if res is None else res.device
    dt = torch.float32 if res is None else res.dtype
    gate: torch.Tensor | None = None
    idx: torch.Tensor | None = None
    py_idx = True
    if gate_mode in ("direct_gate", "channel"):
        gate = torch.randn(out_f, device=dev, dtype=dt) * scale
    elif gate_mode == "per_row":
        gate = torch.randn(b, s, out_f, device=dev, dtype=dt) * scale
    elif gate_mode in ("broadcast_gate", "broadcast"):
        gate = torch.randn(1, s, out_f, device=dev, dtype=dt) * scale
    elif gate_mode == "indexed":
        gate = torch.randn(3, out_f, device=dev, dtype=dt) * scale
        idx = torch.tensor([-1, 0, 2, -2, 1, 0, -3, 2], device=dev, dtype=torch.int64)
    elif gate_mode == "indexed_python":
        gate = torch.randn(4, out_f, device=dev, dtype=dt) * scale
        idx = torch.randint(-4, 4, (b * s,), device=dev, dtype=torch.int64)
    elif gate_mode == "indexed_raw":
        gate = torch.randn(4, out_f, device=dev, dtype=dt) * scale
        idx = torch.randint(0, 4, (b * s,), device=dev, dtype=torch.int32)
        py_idx = False

    backing: torch.Tensor | None = None
    out: torch.Tensor | None = None
    if out_mode == "residual":
        out = res
    elif out_mode in ("contiguous_dst", "dst"):
        out = torch.empty(b, s, out_f, device=dev, dtype=dt)
    elif out_mode == "strided_dst":
        backing = torch.full((b, s, 2 * out_f), sentinel, device=dev, dtype=dt)
        out = backing[..., ::2]
    return gate, idx, py_idx, backing, out


def _assert_ffn_cudagraph(
    s_in: torch.Tensor,
    s_res: torch.Tensor,
    gu: torch.Tensor,
    down: torch.Tensor,
    *,
    act: Activation = _SWIGLU,
    gate: torch.Tensor | None = None,
    idx: torch.Tensor | None = None,
    fresh_scale: float = 0.2,
) -> None:
    kw: dict[str, Any] = {"activation": act, "residual_gate": gate, "residual_gate_indices": idx}
    ffn(s_in, gu, down, residual=s_res.clone(), out=s_res.clone(), **kw)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        s_out = ffn(s_in, gu, down, residual=s_res, out=s_res, **kw)
    fi, fr = torch.randn_like(s_in) * fresh_scale, torch.randn_like(s_res) * 0.25
    exp = ffn(fi, gu, down, residual=fr.clone(), **kw)
    s_in.copy_(fi)
    s_res.copy_(fr)
    g.replay()
    torch.cuda.synchronize()
    assert s_out.data_ptr() == s_res.data_ptr()
    torch.testing.assert_close(s_out, exp, rtol=0, atol=0)


def _run_residual_out_contract(
    x: torch.Tensor,
    gu: torch.Tensor,
    down: torch.Tensor,
    res: torch.Tensor | None,
    gate_mode: str,
    out_mode: str,
    *,
    sentinel: float,
    scale: float = 1.0,
    workspace_bytes: int | None = None,
    rel_tol: float | None = None,
) -> None:
    shape = (x.shape[0], x.shape[1], down.shape[0])
    res_orig = None if res is None else res.clone()
    gate, idx, py_idx, backing, out = _build_gate_and_out(
        res, shape, gate_mode, out_mode, sentinel=sentinel, scale=scale
    )
    exp = _reference_ffn(
        x,
        gu,
        down,
        residual=res_orig,
        residual_gate=gate,
        residual_gate_indices=idx,
        python_indexing=py_idx,
    )
    actual = ffn(
        x,
        gu,
        down,
        residual=res,
        residual_gate=gate,
        residual_gate_indices=idx,
        python_indexing=py_idx,
        out=out,
        workspace_bytes=workspace_bytes,
    )
    if rel_tol is None:
        torch.testing.assert_close(actual, exp, rtol=1e-5, atol=1e-5)
        if out is not None:
            assert actual is out
    else:
        assert _rel_l2(actual, exp) < rel_tol
        if out is not None:
            assert actual.data_ptr() == out.data_ptr()
    if res is not None and out is not res and res_orig is not None:
        torch.testing.assert_close(res, res_orig, rtol=0, atol=0)
    if backing is not None:
        assert torch.all(backing[..., 1::2] == sentinel)


def _int8_pair_op_args(gu: ConvRotInt8Tensor, down: ConvRotInt8Tensor) -> tuple[object, ...]:
    return (gu.qdata, gu.scale, None, gu.group_size, down.qdata, down.scale, None, down.group_size)


def _opcheck_int8_ffn(
    inp: torch.Tensor,
    gu: ConvRotInt8Tensor,
    down: ConvRotInt8Tensor,
    *,
    act_name: str = "swiglu",
    up_first: bool = False,
    prep_scale: torch.Tensor | None = None,
    params: list[float] | None = None,
    dtype: torch.dtype | None = None,
) -> None:
    args: tuple[object, ...] = (
        inp,
        *_int8_pair_op_args(gu, down),
        act_name,
        None,
        None,
        None,
        up_first,
    )
    if prep_scale is not None or params is not None or dtype is not None:
        args = (*args, prep_scale, params, dtype)
    torch.library.opcheck(torch.ops.piper_kernels.convrot_int8_ffn.default, args)


def _ref_int8_down(
    proj: torch.Tensor, dn: ConvRotInt8Tensor, bias: torch.Tensor, act: Activation
) -> torch.Tensor:
    return int8_reference.linear(
        proj,
        dn.qdata,
        dn.scale,
        dn.group_size,
        bias,
        activation_fn=act.name,
        up_first=act._up_first,
        gate_bound=act._gate_bound_opt,
        up_bound=act._up_bound_opt,
        gate_alpha=act._gate_alpha_opt,
        up_bias=act._up_bias_opt,
        input_softcap=act._input_softcap_opt,
    )


def _assert_compile_1frame_ffn(
    gu: torch.Tensor,
    dn: torch.Tensor,
    act: Activation,
    rows_list: tuple[int, ...],
    *,
    backend: str,
    dtype: torch.dtype = _BF16,
    scale: float = 2.5,
) -> None:
    ctr = CompileCounterWithBackend(backend)
    cfn = torch.compile(
        lambda inp: ffn(inp, gu, dn, activation=act), backend=ctr, fullgraph=True, dynamic=True
    )
    for rows in rows_list:
        xi = torch.randn(rows, gu.shape[1], device="cuda", dtype=dtype) * scale
        torch.testing.assert_close(cfn(xi), ffn(xi, gu, dn, activation=act), rtol=0, atol=0)
    assert ctr.frame_count == 1


def _assert_dense_autograd(
    ts: tuple[torch.Tensor, ...],
    *,
    act: Activation = _SWIGLU,
    with_res: bool = False,
    workspace_bytes: int | None = None,
    tol: float = 1e-5,
) -> torch.Tensor:
    res, gate = (ts[5], ts[6]) if with_res else (None, None)
    actual = ffn(
        ts[0],
        ts[1],
        ts[2],
        gate_up_bias=ts[3],
        down_bias=ts[4],
        activation=act,
        residual=res,
        residual_gate=gate,
        workspace_bytes=workspace_bytes,
    )
    refs = [t.detach().clone().requires_grad_(True) for t in ts]
    exp = _reference_ffn(
        refs[0],
        refs[1],
        refs[2],
        gate_up_bias=refs[3],
        down_bias=refs[4],
        activation=act,
        residual=refs[5] if with_res else None,
        residual_gate=refs[6] if with_res else None,
    )
    torch.testing.assert_close(actual, exp, rtol=tol, atol=tol)
    go = torch.randn_like(actual)
    actual.backward(go)
    exp.backward(go)
    for ta, tr in zip(ts, refs, strict=True):
        assert ta.grad is not None
        assert tr.grad is not None
        torch.testing.assert_close(ta.grad, tr.grad, rtol=tol, atol=tol)
    return actual


# ---------------------------------------------------------------------------
# CPU Dense FFN, autograd, aliasing, empty & validation contracts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dtype", "act", "with_bias", "workspace_bytes"),
    [
        (_BF16, _SWIGLU, False, None),
        (_BF16, Activation.swiglu(up_first=True), True, 576),
        (_BF16, Activation.gelu(), True, None),
        (_BF16, Activation.gelu_tanh(), True, None),
        (_BF16, Activation.relu2(input_softcap=16.0), False, 288),
        (torch.float16, _SWIGLU, True, 576),
        (torch.float16, Activation.gelu(input_softcap=16.0), False, 576),
        (torch.float16, Activation.gelu_tanh(input_softcap=16.0), False, None),
        (torch.float16, Activation.relu2(), True, 288),
        (torch.float32, Activation.swiglu(up_first=True), False, None),
        (torch.float32, Activation.gelu(input_softcap=16.0), True, 576),
        (torch.float32, Activation.gelu_tanh(input_softcap=16.0), True, 576),
        (torch.float32, Activation.relu2(input_softcap=16.0), True, None),
        (torch.float64, _SWIGLU, True, None),
        (torch.float64, Activation.gelu(), False, 1152),
        (torch.float64, Activation.relu2(), False, 1152),
    ],
)
def test_cpu_dense_ffn_matches_reference(
    dtype: torch.dtype, act: Activation, with_bias: bool, workspace_bytes: int | None
) -> None:
    torch.manual_seed(201)
    gu_rows = 96 if act.is_gated else 48
    x = torch.randn(2, 5, 32, dtype=dtype)
    gu, down = torch.randn(gu_rows, 32, dtype=dtype) * 0.1, torch.randn(24, 48, dtype=dtype) * 0.1
    gu_b = torch.randn(gu_rows, dtype=dtype) * 0.05 if with_bias else None
    dn_b = torch.randn(24, dtype=dtype) * 0.05 if with_bias else None
    actual = ffn(
        x,
        gu,
        down,
        gate_up_bias=gu_b,
        down_bias=dn_b,
        activation=act,
        workspace_bytes=workspace_bytes,
    )
    exp = _reference_ffn(x, gu, down, gate_up_bias=gu_b, down_bias=dn_b, activation=act)
    tol = 1e-2 if dtype in (torch.float16, _BF16) else 1e-5
    torch.testing.assert_close(actual, exp, rtol=tol, atol=tol)


@pytest.mark.parametrize(
    ("workspace_bytes", "mode", "out_mode"),
    [
        (None, "none", "none"),
        (768, "none", "contiguous_dst"),
        (None, "none", "strided_dst"),
        (None, "ungated", "residual"),
        (768, "ungated", "none"),
        (None, "direct_gate", "contiguous_dst"),
        (768, "direct_gate", "residual"),
        (None, "broadcast_gate", "strided_dst"),
        (768, "indexed", "residual"),
        (None, "indexed", "strided_dst"),
    ],
)
def test_cpu_dense_ffn_residual_and_out_contracts(
    workspace_bytes: int | None, mode: str, out_mode: str
) -> None:
    torch.manual_seed(202)
    x, gu, down = torch.randn(2, 4, 32), torch.randn(64, 32) * 0.1, torch.randn(24, 32) * 0.1
    res = None if mode == "none" else torch.randn(2, 4, 24)
    _run_residual_out_contract(
        x, gu, down, res, mode, out_mode, sentinel=-77.0, workspace_bytes=workspace_bytes
    )


@pytest.mark.parametrize("workspace_bytes", [None, 768])
@pytest.mark.parametrize("with_res", [False, True])
def test_cpu_dense_ffn_autograd(workspace_bytes: int | None, with_res: bool) -> None:
    torch.manual_seed(203)
    ts: list[torch.Tensor] = [
        torch.randn(2, 4, 16, dtype=torch.float64, requires_grad=True),
        (torch.randn(32, 16, dtype=torch.float64) * 0.1).requires_grad_(True),
        (torch.randn(12, 16, dtype=torch.float64) * 0.1).requires_grad_(True),
        torch.randn(32, dtype=torch.float64, requires_grad=True),
        torch.randn(12, dtype=torch.float64, requires_grad=True),
    ]
    if with_res:
        ts += [
            torch.randn(2, 4, 12, dtype=torch.float64, requires_grad=True),
            torch.randn(12, dtype=torch.float64, requires_grad=True),
        ]
    _assert_dense_autograd(tuple(ts), with_res=with_res, workspace_bytes=workspace_bytes, tol=1e-6)


@pytest.mark.parametrize(
    ("kind", "params"),
    [
        ("swiglu", (7.0, 7.0, 1.702, 1.0)),
        ("swiglu", (8.0, 5.0, 1.5, 0.5)),
        ("swiglu", (7.0, None, None, None)),
        ("swiglu", (None, None, 1.702, 1.0)),
        ("relu2", None),
        ("relu2", 16.0),
        ("gelu", None),
        ("gelu", 16.0),
        ("gelu_tanh", 16.0),
    ],
)
def test_cpu_dense_ffn_parameterized_and_softcap_autograd(kind: str, params: Any) -> None:
    if kind == "swiglu":
        gb, ub, al, b = params
        runs = [
            (
                Activation.swiglu(
                    up_first=uf, gate_bound=gb, up_bound=ub, gate_alpha=al, up_bias=b
                ),
                3.0,
                1.0,
                Activation.swiglu(up_first=uf),
            )
            for uf in (False, True)
        ]
    else:
        fac = {
            "relu2": Activation.relu2,
            "gelu": Activation.gelu,
            "gelu_tanh": Activation.gelu_tanh,
        }[kind]
        runs = [(fac(input_softcap=params), 8.0, 10.0, None if params is None else fac())]

    for act, x_scale, min_delta, plain_act in runs:
        torch.manual_seed(1702 if act.is_gated else 1730)
        gu_rows = 64 if act.is_gated else 32
        ts = (
            (torch.randn(2, 5, 24) * x_scale).requires_grad_(True),
            (torch.randn(gu_rows, 24) * 0.8).requires_grad_(True),
            (torch.randn(20, 32) * 0.5).requires_grad_(True),
            (torch.randn(gu_rows) * 0.25).requires_grad_(True),
            (torch.randn(20) * 0.25).requires_grad_(True),
        )
        actual = _assert_dense_autograd(ts, act=act)
        if plain_act is not None:
            d = [t.detach() for t in ts]
            plain = _reference_ffn(
                d[0], d[1], d[2], gate_up_bias=d[3], down_bias=d[4], activation=plain_act
            )
            assert float((actual.detach() - plain).abs().max().item()) > min_delta


def test_cpu_dense_empty_ffn_shapes_out_and_autograd() -> None:
    for shape in ((0, 64), (2, 0, 64), (4, 64)):
        out_f = 0 if shape == (4, 64) else 32
        x, gu, dn = (
            torch.empty(shape, dtype=_BF16),
            torch.empty(128, 64, dtype=_BF16),
            torch.empty(out_f, 64, dtype=_BF16),
        )
        out = ffn(x, gu, dn)
        assert (out.shape, out.dtype) == ((*shape[:-1], out_f), _BF16)
        dst = torch.empty((*shape[:-1], out_f), dtype=_BF16)
        assert ffn(x, gu, dn, out=dst) is dst

    for rows, out_f in ((0, 12), (3, 0)):
        ts = (
            torch.randn(rows, 16, dtype=torch.float64, requires_grad=True),
            torch.randn(32, 16, dtype=torch.float64, requires_grad=True),
            torch.randn(out_f, 16, dtype=torch.float64, requires_grad=True),
            torch.randn(32, dtype=torch.float64, requires_grad=True),
            torch.randn(out_f, dtype=torch.float64, requires_grad=True),
            torch.randn(rows, out_f, dtype=torch.float64, requires_grad=True),
            torch.randn(out_f, dtype=torch.float64, requires_grad=True),
        )
        out = ffn(
            ts[0],
            ts[1],
            ts[2],
            gate_up_bias=ts[3],
            down_bias=ts[4],
            residual=ts[5],
            residual_gate=ts[6],
        )
        assert (out.shape, out.requires_grad) == ((rows, out_f), True)
        for t, g in zip(ts, torch.autograd.grad(out.sum(), ts), strict=True):
            assert g.shape == t.shape
            assert torch.all(g == 0)


@pytest.mark.parametrize("workspace_bytes", [None, 1])
def test_aliased_out_protects_input_and_operands_cpu(workspace_bytes: int | None) -> None:
    torch.manual_seed(980)
    gu, down = torch.randn(32, 16) * 0.2, torch.randn(16, 16) * 0.2
    x, res = torch.randn(4, 16), torch.zeros(4, 16)
    xb = x.clone()
    o1 = ffn(xb, gu, down, residual=res, out=xb, workspace_bytes=workspace_bytes)
    assert o1 is xb
    torch.testing.assert_close(o1, _reference_ffn(x, gu, down, residual=res), rtol=1e-5, atol=1e-5)

    buf = torch.randn(6, 16)
    es = _reference_ffn(buf[:-1].clone(), gu, down)
    os_ = ffn(buf[:-1], gu, down, out=buf[1:], workspace_bytes=workspace_bytes)
    assert os_.data_ptr() == buf[1:].data_ptr()
    torch.testing.assert_close(os_, es, rtol=1e-5, atol=1e-5)

    x3, r3, g3 = torch.randn(4, 16), torch.randn(4, 16), torch.randn(4, 16)
    g3b = g3.clone()
    og = ffn(x3, gu, down, residual=r3, residual_gate=g3b, out=g3b, workspace_bytes=workspace_bytes)
    assert og is g3b
    torch.testing.assert_close(
        og, _reference_ffn(x3, gu, down, residual=r3, residual_gate=g3), rtol=1e-5, atol=1e-5
    )


def test_chunked_noncontiguous_ffn_flattens_input_once_cpu() -> None:
    """Chunked generic FFN flattens noncontiguous 3-D inputs once before slicing chunks."""
    torch.manual_seed(1801)
    base = torch.randn(5, 3, 16)
    gu, down = torch.randn(32, 16, requires_grad=True), torch.randn(16, 16, requires_grad=True)
    seen: list[torch.UntypedStorage] = []

    class _RecMM(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if (
                func is torch.ops.aten.mm.default
                and len(args) >= 2
                and isinstance(args[0], torch.Tensor)
                and isinstance(args[1], torch.Tensor)
                and tuple(args[1].shape) == (16, 32)
            ):
                seen.append(args[0].untyped_storage())
            return func(*args, **(kwargs or {}))

    bg = base.detach().clone().requires_grad_(True)
    saved: list[torch.UntypedStorage] = []
    nbytes = base.numel() * base.element_size()

    def _pack(t: torch.Tensor) -> torch.Tensor:
        if t.untyped_storage().nbytes() == nbytes:
            saved.append(t.untyped_storage())
        return t

    # (32 gate_up + 16 swiglu intermediate) * 4 B = 192 B/row -> 768 B yields 4-row chunks.
    with _RecMM(), torch.autograd.graph.saved_tensors_hooks(_pack, lambda t: t):
        oc = ffn(bg.transpose(0, 1), gu, down, workspace_bytes=768)
    assert (len(seen), len({s.data_ptr() for s in seen})) == (4, 1)
    assert len(saved) >= 4
    assert len({s.data_ptr() for s in saved}) == 1
    oc.sum().backward()

    refs = [t.detach().clone().requires_grad_(True) for t in (base, gu, down)]
    or_ = ffn(refs[0].transpose(0, 1), refs[1], refs[2])
    or_.sum().backward()
    torch.testing.assert_close(oc, or_, rtol=1e-5, atol=1e-5)
    for ta, tr in zip((bg, gu, down), refs, strict=True):
        assert ta.grad is not None
        assert tr.grad is not None
        torch.testing.assert_close(ta.grad, tr.grad, rtol=1e-5, atol=1e-5)

    seen.clear()
    with torch.no_grad():
        x_nc = base.transpose(0, 1)
        with _RecMM():
            op = ffn(
                prepare_input(x_nc, gu.detach()), gu.detach(), down.detach(), workspace_bytes=768
            )
        opr = ffn(x_nc, gu.detach(), down.detach())
    assert (len(seen), len({s.data_ptr() for s in seen})) == (4, 1)
    torch.testing.assert_close(op, opr, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    ("device", "gu_kind", "dn_kind"),
    [
        ("meta", "dense", "dense"),
        ("meta", "convrot_int8", "convrot_int8"),
        ("meta", "convrot_trellis", "convrot_trellis"),
        ("meta", "convrot_trellis", "convrot_int8"),
        ("cpu", "dense", "dense"),
        ("cuda", "dense", "dense"),
        ("cuda", "convrot_int8", "convrot_int8"),
        ("cuda", "convrot_trellis", "convrot_trellis"),
        ("cuda", "convrot_trellis", "convrot_int8"),
    ],
)
def test_meta_and_fake_tensor_are_probe_free(
    monkeypatch: pytest.MonkeyPatch, device: str, gu_kind: str, dn_kind: str
) -> None:
    gu_c, dn_c = _make_pair(gu_kind, dn_kind, (64, 64, 32), device="cpu", seed=401)
    guard = forbid_device_probes(monkeypatch, "meta/FakeTensor ffn probed device")
    with forbid_triton_driver():
        if device == "meta":
            x = torch.empty(
                2, 5, 64, dtype=_BF16, device="meta", requires_grad=(gu_kind == "dense")
            )
            out = ffn(x, gu_c.to("meta"), dn_c.to("meta"))
            assert (out.device.type, out.shape, out.dtype, out.requires_grad) == (
                "meta",
                (2, 5, 32),
                _BF16,
                gu_kind == "dense",
            )
        else:
            with FakeTensorMode() as fm:
                x = torch.empty(2, 5, 64, dtype=_BF16, device=device)
                gu, dn = fm.from_tensor(gu_c).to(device), fm.from_tensor(dn_c).to(device)
                dst = torch.empty(2, 5, 32, dtype=_BF16, device=device)
                out = ffn(x, gu, dn)
                assert (out.shape, out.device.type) == ((2, 5, 32), device)
                assert ffn(x, gu, dn, out=dst) is dst
    assert guard.call_count == 0


def test_validation_errors_no_mutation_and_no_backend_alloc_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(11)
    x = torch.randn(2, 4, 64, dtype=_BF16)
    gu, dn = _make_pair("convrot_int8", "convrot_int8", (64, 64, 32), device="cpu", seed=501)
    gu_t, dn_t = _make_pair(
        "convrot_trellis", "convrot_trellis", (64, 64, 32), device="cpu", seed=12
    )
    assert ffn(
        x, torch.randn(128, 64, dtype=_BF16) * 0.05, torch.randn(32, 64, dtype=_BF16) * 0.05
    ).shape == (2, 4, 32)

    for gw, dw in ((gu, dn), (gu_t, dn_t), (gu_t, dn)):
        ob, rb = torch.full((2, 4, 32), -7.0, dtype=_BF16), torch.full((2, 4, 32), 3.0, dtype=_BF16)
        _raises(
            ValueError, "requires a supported CUDA or ROCm GPU", ffn, x, gw, dw, residual=rb, out=ob
        )
        assert torch.all(ob == -7.0)
        assert torch.all(rb == 3.0)

    class _BadWeight(QuantizedWeight):
        def __new__(cls):
            return torch.Tensor._make_wrapper_subclass(
                cls, (128, 64), dtype=_BF16, requires_grad=False
            )

    zres = torch.zeros(2, 4, 32, dtype=_BF16)
    g1, g_bad = torch.ones(32, dtype=_BF16), torch.ones(5, 32, dtype=_BF16)
    bad_ffn: tuple[tuple[type[BaseException], str, tuple[Any, ...], dict[str, Any]], ...] = (
        (TypeError, "unquantized tensor or PreparedActivation", (gu, gu, dn), {}),
        (ValueError, "non-scalar floating-point", (torch.tensor(1.0, dtype=_BF16), gu, dn), {}),
        (
            ValueError,
            "non-scalar floating-point",
            (torch.ones(2, 64, dtype=torch.int32), gu, dn),
            {},
        ),
        (TypeError, "activation must be an Activation", (x, gu, dn), {"activation": "relu"}),
        (TypeError, "activation must be an Activation", (x, gu, dn), {"activation": None}),
        (ValueError, "workspace_bytes", (x, gu, dn), {"workspace_bytes": 0}),
        (TypeError, "workspace_bytes", (x, gu, dn), {"workspace_bytes": True}),
        (ValueError, "2-D", (x, torch.randn(2, 128, 64, dtype=_BF16), dn), {}),
        (NotImplementedError, "transposed", (x, gu.t(), dn), {}),
        (ValueError, "features", (torch.randn(2, 32, dtype=_BF16), gu, dn), {}),
        (ValueError, "gate_up_weight", (x, gu, dn), {"activation": Activation.gelu()}),
        (ValueError, "gate_up_weight", (x, gu, dn), {"activation": Activation.gelu_tanh()}),
        (ValueError, "gate_up_weight", (x, gu, dn), {"activation": Activation.relu2()}),
        (ValueError, "logical dtype", (x.float(), gu, dn), {}),
        (ValueError, "gate_up bias", (x, gu, dn), {"gate_up_bias": torch.zeros(64, dtype=_BF16)}),
        (ValueError, "residual_gate requires residual", (x, gu, dn), {"residual_gate": g1}),
        (
            ValueError,
            "requires residual_gate",
            (x, gu, dn),
            {"residual": zres, "residual_gate_indices": torch.zeros(8, dtype=torch.int64)},
        ),
        (ValueError, "broadcastable", (x, gu, dn), {"residual": zres, "residual_gate": g_bad}),
        (TypeError, "does not support quantized", (x, _BadWeight(), dn), {}),
    )
    for exc, match, args, kw in bad_ffn:
        _raises(exc, match, ffn, *args, **kw)
    _raises(TypeError, "up_first", Activation.swiglu, up_first=1)

    out, res = torch.full((2, 4, 32), -9.0, dtype=_BF16), torch.full((2, 4, 32), 5.0, dtype=_BF16)
    dgu = torch.randn(128, 64, dtype=_BF16, requires_grad=True)
    ddn = torch.randn(32, 64, dtype=_BF16, requires_grad=True)
    _raises(RuntimeError, "inference-only", ffn, x.clone().requires_grad_(True), gu, dn, out=out)
    _raises(RuntimeError, "out=", ffn, x, dgu, ddn, out=out)
    assert torch.all(out == -9.0)

    xf = torch.randn(2, 4, 64)
    for match, kw in (
        ("gate_up bias", {"gate_up_bias": torch.zeros(7, dtype=_BF16)}),
        ("requires a supported CUDA or ROCm GPU", {"residual": res, "out": out}),
    ):
        with torch.autocast("cpu", dtype=_BF16), InputCastCounter(xf) as ctr:
            _raises(ValueError, match, ffn, xf, gu, dn, **kw)
        assert ctr.count == 0
    assert torch.all(out == -9.0)
    assert torch.all(res == 5.0)

    q_gu = (torch.arange(64 * 16).reshape(64, 16) % 7 - 3).to(torch.int8)
    q_dn = (torch.arange(20 * 32).reshape(20, 32) % 7 - 3).to(torch.int8)
    gu_t3 = (q_gu, torch.full((64, 1), 0.03), torch.linspace(-0.1, 0.1, 64))
    dn_t3 = (q_dn, torch.full((20, 1), 0.03), torch.linspace(-0.1, 0.1, 20))
    forbid_device_probes(monkeypatch, "CPU FFN probed GPU hardware")
    alloc = Mock(side_effect=AssertionError("workspace allocated without a backend"))
    monkeypatch.setattr(torch, "empty", alloc)
    op = torch.ops.piper_kernels.convrot_int8_ffn
    _raises(
        ValueError,
        "optimized linear is unavailable",
        op,
        torch.ones(5, 16),
        *gu_t3,
        16,
        *dn_t3,
        16,
        "swiglu",
        4,
    )
    alloc.assert_not_called()


def test_ffn_rejects_dtensor_operands() -> None:
    if not dist.is_available():
        pytest.skip("requires torch.distributed")
    created = not dist.is_initialized()
    if created:
        dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=1)
    try:
        dx = DTensor.from_local(
            torch.randn(2, 16), DeviceMesh("cpu", [0]), [Replicate()], run_check=False
        )
        _raises(TypeError, "plain local tensors", ffn, dx, torch.randn(32, 16), torch.randn(16, 16))
    finally:
        if created and dist.is_initialized():
            dist.destroy_process_group()


# ---------------------------------------------------------------------------
# PreparedActivation input contracts (CPU & GPU)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "act", [_SWIGLU, Activation.gelu(), Activation.gelu_tanh(), Activation.relu2()]
)
def test_ffn_prepared_input_dense_cpu_matches_direct(act: Activation) -> None:
    torch.manual_seed(985)
    gu, dn = _make_pair("dense", "dense", (64, 64, 64), act=act, device="cpu", seed=1)
    x, res = torch.randn(3, 2, 64, dtype=_BF16) * 0.25, torch.randn(3, 2, 64, dtype=_BF16) * 0.25
    prep = prepare_input(x, gu)
    assert torch.equal(ffn(prep, gu, dn, activation=act), ffn(x, gu, dn, activation=act))
    assert torch.equal(
        ffn(prep, gu, dn, activation=act, residual=res, workspace_bytes=512),
        ffn(x, gu, dn, activation=act, residual=res, workspace_bytes=512),
    )


def test_ffn_prepared_input_dense_autograd_aliasing_meta_and_validation() -> None:
    torch.manual_seed(986)
    gu = torch.randn(128, 64, dtype=torch.float64, requires_grad=True)
    dn = torch.randn(64, 64, dtype=torch.float64, requires_grad=True)
    x = torch.randn(5, 64, dtype=torch.float64, requires_grad=True)
    od = ffn(x, gu, dn, workspace_bytes=2048)
    op = ffn(prepare_input(x, gu), gu, dn, workspace_bytes=2048)
    torch.testing.assert_close(op, od)
    for ga, gb in zip(
        torch.autograd.grad(op.sum(), (x, gu, dn)),
        torch.autograd.grad(od.sum(), (x, gu, dn)),
        strict=True,
    ):
        torch.testing.assert_close(ga, gb)

    buf = torch.randn(5, 64, dtype=_BF16)
    gu_bf, dn_bf = gu.detach().to(_BF16), dn.detach().to(_BF16)
    out_shift = buf[1:]
    es = ffn(buf[:-1].clone(), gu_bf, dn_bf, workspace_bytes=512)
    as_ = ffn(prepare_input(buf[:-1], gu_bf), gu_bf, dn_bf, out=out_shift, workspace_bytes=512)
    assert as_ is out_shift
    assert torch.equal(as_, es)

    wi, wi_dn = _make_pair("convrot_int8", "convrot_int8", (64, 64, 64), device="cpu", seed=3)
    wi16 = _make_weight("convrot_int8", 128, 64, dtype=_BF16, device="cpu", seed=5, gs=16)
    x_bf = torch.randn(3, 64, dtype=_BF16)
    pi8 = PreparedActivation(
        "convrot_int8", torch.zeros(3, 64, dtype=torch.int8), _BF16, (3,), 64, torch.ones(3), 64
    )
    bad = PreparedActivation(
        "convrot_int8", torch.zeros(3, 80, dtype=torch.int8), _BF16, (3,), 80, torch.ones(3), 64
    )
    _raises(TypeError, None, ffn, x_bf, wi, wi_dn, prepared_input=pi8)
    _raises(ValueError, "features", ffn, bad, wi, wi_dn)
    _raises(
        ValueError,
        "logical dtype",
        ffn,
        prepare_input(x_bf, gu_bf),
        gu.detach().float(),
        dn.detach().float(),
    )
    _raises(ValueError, "incompatible", ffn, pi8, wi16, wi_dn)

    for dev in ("meta", "cpu"):
        with nullcontext() if dev == "meta" else FakeTensorMode():
            xm = torch.empty((2, 64), device=dev, dtype=_BF16)
            gum, dnm = (
                torch.empty((128, 64), device=dev, dtype=_BF16),
                torch.empty((64, 64), device=dev, dtype=_BF16),
            )
            assert ffn(prepare_input(xm, gum), gum, dnm).shape == (2, 64)


# ---------------------------------------------------------------------------
# GPU Quantized, Trellis & Mixed-Format FFN contracts
# ---------------------------------------------------------------------------


@_trellis_w8a8
@pytest.mark.parametrize(
    ("gu_kind", "dn_kind", "act", "indexed", "workspace_bytes"),
    [
        ("convrot_int8", "convrot_int8", _SWIGLU, True, None),
        ("convrot_int8", "convrot_int8", Activation.relu2(), True, None),
        ("convrot_trellis", "convrot_trellis", _SWIGLU, True, None),
        ("convrot_trellis", "convrot_trellis", Activation.gelu_tanh(), True, None),
        (
            "convrot_trellis_var",
            "convrot_trellis_var",
            Activation.swiglu(up_first=True),
            True,
            None,
        ),
        ("convrot_trellis_var", "convrot_trellis_var", Activation.relu2(), True, None),
        ("convrot_trellis", "convrot_int8", Activation.swiglu(up_first=True), True, None),
        ("convrot_int8", "dense", Activation.gelu_tanh(), True, None),
        ("dense", "convrot_trellis", _SWIGLU, True, None),
        ("convrot_trellis", "convrot_trellis", _SWIGLU, False, 32 * 1024),
        ("convrot_trellis_var", "convrot_trellis_var", _SWIGLU, False, 32 * 1024),
        (
            "convrot_trellis_var",
            "convrot_trellis_var",
            Activation.swiglu(up_first=True),
            False,
            32 * 1024,
        ),
        ("convrot_trellis", "convrot_trellis", Activation.gelu_tanh(), False, 16 * 1024),
        ("convrot_trellis_var", "convrot_trellis_var", Activation.relu2(), False, 16 * 1024),
        ("convrot_trellis", "convrot_int8", _SWIGLU, False, 16 * 1024),
        ("convrot_int8", "convrot_trellis", _SWIGLU, False, 16 * 1024),
        ("convrot_trellis", "dense", _SWIGLU, False, 16 * 1024),
        ("dense", "convrot_int8", _SWIGLU, False, 16 * 1024),
    ],
)
def test_gpu_quantized_trellis_and_mixed_ffn_matches_reference(
    gu_kind: str, dn_kind: str, act: Activation, indexed: bool, workspace_bytes: int | None
) -> None:
    torch.manual_seed(301 if indexed else 801)
    dims = (64, 64, 32) if indexed else (256, 256, 128)
    is_trellis_pair = gu_kind.startswith("convrot_trellis") and dn_kind.startswith(
        "convrot_trellis"
    )
    seq = 3 if indexed else (40 if is_trellis_pair else 24)
    gu, dn = _make_pair(gu_kind, dn_kind, dims, act=act, seed=302 if indexed else 802)
    x = torch.randn(2, seq, dims[0], device="cuda", dtype=_BF16) * 0.2
    with_extra = indexed or is_trellis_pair
    gu_b = torch.randn(gu.shape[0], device="cuda", dtype=_BF16) * 0.02 if with_extra else None
    dn_b = torch.randn(dims[2], device="cuda", dtype=_BF16) * 0.02 if with_extra else None
    res = (
        torch.randn(2, seq, dims[2], device="cuda", dtype=_BF16) * (0.1 if indexed else 0.3)
        if with_extra
        else None
    )
    gate = torch.randn(2, dims[2], device="cuda", dtype=_BF16) * 0.5 if indexed else None
    idx = torch.tensor([0, 1, 0, 1, 1, 0], device="cuda", dtype=torch.int64) if indexed else None
    inplace = not indexed and is_trellis_pair

    with torch.no_grad():
        exp = _reference_ffn(
            x,
            gu,
            dn,
            gate_up_bias=gu_b,
            down_bias=dn_b,
            activation=act,
            residual=None if res is None else res.clone(),
            residual_gate=gate,
            residual_gate_indices=idx,
        )
        actual = ffn(
            x,
            gu,
            dn,
            gate_up_bias=gu_b,
            down_bias=dn_b,
            activation=act,
            residual=res,
            residual_gate=gate,
            residual_gate_indices=idx,
            out=res if inplace else None,
            workspace_bytes=workspace_bytes,
        )
    if inplace and res is not None:
        assert actual.data_ptr() == res.data_ptr()
    tol = 2e-2 if indexed else 1e-2
    torch.testing.assert_close(actual, exp, rtol=tol, atol=tol)


@_int8_gpu
@pytest.mark.parametrize(
    ("dtype", "act", "static_scale", "workspace_bytes"),
    [
        (_BF16, _SWIGLU, None, None),
        (_BF16, Activation.swiglu(up_first=True), 0.05, 160 * 1024),
        (_BF16, Activation.gelu(), None, 96 * 1024),
        (_BF16, Activation.gelu_tanh(), None, 96 * 1024),
        (_BF16, Activation.relu2(), 0.05, None),
        (torch.float16, _SWIGLU, 0.05, 160 * 1024),
        (torch.float16, Activation.swiglu(up_first=True), None, None),
        (torch.float16, Activation.gelu(), 0.05, None),
        (torch.float16, Activation.gelu_tanh(), 0.05, None),
        (torch.float16, Activation.relu2(), None, 96 * 1024),
    ],
)
def test_gpu_convrot_int8_ffn_matches_reference(
    dtype: torch.dtype, act: Activation, static_scale: float | None, workspace_bytes: int | None
) -> None:
    torch.manual_seed(601)
    # Match down's static scale to SwiGLU's O(0.005..0.05) outputs so INT8 avoids {-1,0,1} collapse.
    gu, dn = _make_pair(
        "convrot_int8",
        "convrot_int8",
        (256, 512, 192),
        act=act,
        dtype=dtype,
        seed=602,
        scales=(static_scale, None if static_scale is None else 0.001),
    )
    x = torch.randn(2, 65, 256, device="cuda", dtype=dtype) * 0.2
    gu_b = torch.randn(gu.shape[0], device="cuda", dtype=torch.float32) * 0.02
    dn_b = torch.randn(192, device="cuda", dtype=dtype) * 0.02
    with torch.no_grad():
        actual = ffn(
            x,
            gu,
            dn,
            gate_up_bias=gu_b,
            down_bias=dn_b,
            activation=act,
            workspace_bytes=workspace_bytes,
        )
        exp = _reference_ffn(x, gu, dn, gate_up_bias=gu_b, down_bias=dn_b, activation=act)
    assert _rel_l2(actual, exp) < 1e-2


@_int8_gpu
@pytest.mark.parametrize(
    ("gate_mode", "out_mode"),
    [
        ("none", "none"),
        ("none", "dst"),
        ("none", "strided_dst"),
        ("channel", "residual"),
        ("per_row", "none"),
        ("broadcast", "dst"),
        ("indexed_python", "residual"),
        ("indexed_raw", "strided_dst"),
    ],
)
def test_gpu_convrot_int8_ffn_residual_and_out_contracts(gate_mode: str, out_mode: str) -> None:
    torch.manual_seed(610)
    gu, dn = _make_pair("convrot_int8", "convrot_int8", (256, 256, 128), seed=611)
    x = torch.randn(2, 65, 256, device="cuda", dtype=_BF16) * 0.2
    res = torch.randn(2, 65, 128, device="cuda", dtype=_BF16) * 0.5
    with torch.no_grad():
        _run_residual_out_contract(
            x,
            gu,
            dn,
            res,
            gate_mode,
            out_mode,
            sentinel=-33.0,
            scale=0.5,
            workspace_bytes=80 * 1024,
            rel_tol=1e-2,
        )


@_trellis_w8a8
def test_gpu_mixed_int8_trellis_noncontiguous_and_validation_gpu() -> None:
    torch.manual_seed(960)
    x = (torch.randn(2, 33, 512, device="cuda", dtype=_BF16) * 0.2)[..., ::2]
    res = (torch.randn(2, 33, 256, device="cuda", dtype=_BF16) * 0.3)[..., ::2]
    assert not x.is_contiguous()
    assert not res.is_contiguous()
    gu_i, dn_i = _make_pair("convrot_int8", "convrot_int8", (256, 256, 128), seed=961)
    dn_t = _make_weight("convrot_trellis", 128, 256, dtype=_BF16, device="cuda", seed=963)
    with torch.no_grad():
        for dn, tol in ((dn_i, 1e-2), (dn_t, 2e-2)):
            assert (
                _rel_l2(
                    ffn(x, gu_i, dn, residual=res),
                    _reference_ffn(x.contiguous(), gu_i, dn, residual=res.contiguous()),
                )
                < tol
            )

    out = torch.full((1, 32, 256), -42.0, device="cuda", dtype=_BF16)
    gu_s, dn_s = _make_pair("convrot_int8", "convrot_int8", (256, 256, 256), seed=970)
    _raises(
        ValueError,
        "residual_gate_indices",
        ffn,
        torch.randn(1, 32, 256, device="cuda", dtype=_BF16),
        gu_s,
        dn_s,
        residual=torch.ones(1, 32, 256, device="cuda", dtype=_BF16),
        residual_gate=torch.ones(2, 256, device="cuda", dtype=_BF16),
        residual_gate_indices=torch.zeros(31, device="cuda", dtype=torch.int32),
        out=out,
    )
    assert torch.all(out == -42.0)


@_gpu
def test_gpu_dense_chunked_residual_matches_unchunked() -> None:
    torch.manual_seed(984)
    x, gu, dn = (
        torch.randn(4, 32, device="cuda", dtype=_BF16),
        torch.randn(64, 32, device="cuda", dtype=_BF16) * 0.1,
        torch.randn(16, 32, device="cuda", dtype=_BF16) * 0.1,
    )
    res, gate = (
        torch.randn(4, 16, device="cuda", dtype=_BF16),
        torch.randn(16, device="cuda", dtype=_BF16),
    )
    with torch.no_grad():
        torch.testing.assert_close(
            ffn(x, gu, dn, residual=res, residual_gate=gate, workspace_bytes=1),
            ffn(x, gu, dn, residual=res, residual_gate=gate),
            rtol=1e-2,
            atol=1e-2,
        )


# ---------------------------------------------------------------------------
# GPU Autocast, SM70, compile, opcheck, CUDA Graph, aliased out & PreparedActivation
# ---------------------------------------------------------------------------


@_int8_gpu
def test_gpu_autocast_converts_input_once() -> None:
    torch.manual_seed(901)
    xf = torch.randn(16, 256, device="cuda") * 0.2
    gu, dn = _make_pair("convrot_int8", "convrot_int8", (256, 256, 128), seed=902)
    with torch.no_grad(), torch.autocast("cuda", dtype=_BF16), InputCastCounter(xf) as ctr:
        actual = ffn(xf, gu, dn)
    assert ctr.count == 1
    assert actual.dtype is _BF16
    with torch.no_grad():
        torch.testing.assert_close(actual, ffn(xf.to(_BF16), gu, dn), rtol=0, atol=0)


@_gpu
def test_sm70_rejects_convrot_int8_ffn_without_mutation(monkeypatch: pytest.MonkeyPatch) -> None:
    if torch.version.hip is not None:
        pytest.skip("SM70 capability mock runs on NVIDIA CUDA builds")
    torch.manual_seed(910)
    x = torch.randn(8, 128, device="cuda", dtype=_BF16) * 0.2
    gu, dn = _make_pair("convrot_int8", "convrot_int8", (128, 128, 64), seed=911)
    res, out = (
        torch.full((8, 64), 3.0, device="cuda", dtype=_BF16),
        torch.full((8, 64), -11.0, device="cuda", dtype=_BF16),
    )
    rv, ov = res._version, out._version
    # Ensure Dynamo indexes real get_device_capability before SM70 patching (DTensor-safe).
    torch.compile(lambda: torch.cuda.get_device_capability(0), backend="eager")()
    mock_cuda_target(monkeypatch, (7, 0))
    with torch.no_grad():
        _raises(ValueError, "unavailable", ffn, x, gu, dn, residual=res, out=out)
        assert torch.all(res == 3.0)
        assert torch.all(out == -11.0)
        assert (res._version, out._version) == (rv, ov)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device=None: (7, 0))
        torch.compiler.reset()
        compiled = torch.compile(
            lambda inp: ffn(inp, gu, dn), backend="eager", fullgraph=True, dynamic=True
        )
        with pytest.raises((ValueError, torch._dynamo.exc.Unsupported), match="unavailable"):
            compiled(x)


@_trellis_w8a8
@pytest.mark.parametrize(
    ("gu_kind", "dn_kind", "expected_op"),
    [
        ("convrot_int8", "convrot_int8", "piper_kernels.convrot_int8_ffn.default"),
        ("convrot_trellis", "convrot_trellis", "piper_kernels.convrot_trellis_linear.default"),
        ("convrot_trellis", "convrot_int8", "piper_kernels.convrot_trellis_linear.default"),
    ],
)
def test_gpu_ffn_fullgraph_dynamic_compile_reuses_single_frame(
    gu_kind: str, dn_kind: str, expected_op: str
) -> None:
    gu, dn = _make_pair(gu_kind, dn_kind, (256, 256, 128), seed=920)
    if gu_kind == dn_kind:
        cap: TargetCapturePass | AotTargetCapture = TargetCapturePass()
        compiled = torch.compile(
            lambda inp: ffn(inp, gu, dn),
            fullgraph=True,
            dynamic=True,
            options={"post_grad_custom_pre_pass": cap},
        )
    else:
        cap = AotTargetCapture()
        compiled = torch.compile(
            lambda inp: ffn(inp, gu, dn), backend=cap.backend(), fullgraph=True, dynamic=True
        )
    with torch.no_grad():
        for seq in (65, 130):
            x = torch.randn(1, seq, 256, device="cuda", dtype=_BF16) * 0.2
            torch.testing.assert_close(compiled(x), ffn(x, gu, dn), rtol=1e-2, atol=1e-2)
    assert cap.calls == 1
    assert expected_op in cap.target_names


@_int8_gpu
def test_gpu_ffn_inplace_compile_opcheck_and_cudagraph() -> None:
    gu, dn = _make_pair("convrot_int8", "convrot_int8", (256, 256, 256), seed=930)
    assert isinstance(gu, ConvRotInt8Tensor)
    assert isinstance(dn, ConvRotInt8Tensor)
    gate = torch.randn(4, 256, device="cuda", dtype=_BF16) * 0.2

    cap = FunctionalTargetCapturePass()
    compiled = torch.compile(
        lambda inp, gi: ffn(
            inp, gu, dn, residual=inp, residual_gate=gate, residual_gate_indices=gi, out=inp
        ),
        fullgraph=True,
        dynamic=True,
        options={"post_grad_custom_pre_pass": cap},
    )
    with torch.no_grad():
        for seq in (65, 130):
            x = torch.randn(1, seq, 256, device="cuda", dtype=_BF16) * 0.2
            gi = torch.randint(0, 4, (seq,), device="cuda", dtype=torch.int64)
            exp = ffn(
                x.clone(), gu, dn, residual=x.clone(), residual_gate=gate, residual_gate_indices=gi
            )
            assert compiled(x, gi).data_ptr() == x.data_ptr()
            torch.testing.assert_close(x, exp, rtol=1e-2, atol=1e-2)
    assert cap.calls == 1
    assert "piper_kernels.convrot_int8_ffn_update_.default" in cap.target_names

    x_op = torch.randn(1, 65, 256, device="cuda", dtype=_BF16) * 0.2
    idx_op = torch.randint(0, 4, (65,), device="cuda", dtype=torch.int32)
    for uf in (False, True):
        _opcheck_int8_ffn(x_op, gu, dn, up_first=uf)
    torch.library.opcheck(
        torch.ops.piper_kernels.convrot_int8_ffn_update_.default,
        (
            x_op,
            *_int8_pair_op_args(gu, dn),
            "swiglu",
            x_op.clone(),
            gate,
            idx_op,
            True,
            80 * 1024,
            None,
            None,
            None,
            None,
            False,
        ),
    )
    with torch.no_grad():
        _assert_ffn_cudagraph(
            torch.randn(1, 128, 256, device="cuda", dtype=_BF16) * 0.2,
            torch.randn(1, 128, 256, device="cuda", dtype=_BF16) * 0.2,
            gu,
            dn,
            gate=gate,
            idx=torch.randint(0, 4, (128,), device="cuda", dtype=torch.int32),
        )


@_int8_gpu
@pytest.mark.parametrize("compiled", [False, True])
def test_gpu_aliased_out_input_with_separate_residual(compiled: bool) -> None:
    torch.manual_seed(981)
    gu, dn = _make_pair("convrot_int8", "convrot_int8", (256, 256, 256), seed=982)
    x = torch.randn(1, 32, 256, device="cuda", dtype=_BF16) * 0.2
    res = torch.zeros_like(x)
    wb = None if compiled else 20 * 1024
    with torch.no_grad():
        exp = ffn(x.clone(), gu, dn, residual=res.clone(), workspace_bytes=wb)
        xb = x.clone()
        if compiled:
            fn = torch.compile(
                lambda inp, r: ffn(inp, gu, dn, residual=r, out=inp.view_as(inp)),
                fullgraph=True,
                dynamic=True,
            )
            actual = fn(xb, res)
        else:
            actual = ffn(xb, gu, dn, residual=res, out=xb, workspace_bytes=wb)
    assert actual.data_ptr() == xb.data_ptr()
    assert exp.abs().max().item() > 0.0
    torch.testing.assert_close(actual, exp, rtol=0, atol=0)


@_trellis_w8a8
@pytest.mark.parametrize(
    ("gu_kind", "dn_kind", "act"),
    [
        ("convrot_int8", "convrot_int8", _SWIGLU),
        ("convrot_int8", "convrot_int8", Activation.relu2()),
        ("convrot_trellis", "convrot_trellis", _SWIGLU),
        ("convrot_trellis", "convrot_trellis", Activation.gelu_tanh()),
        ("convrot_trellis_var", "convrot_int8", Activation.relu2()),
    ],
)
def test_ffn_prepared_input_quantized_gpu_matches_direct(
    gu_kind: str, dn_kind: str, act: Activation
) -> None:
    torch.manual_seed(985)
    gu, dn = _make_pair(gu_kind, dn_kind, (64, 64, 64), act=act, seed=1)
    x, res = (
        torch.randn(3, 2, 64, device="cuda", dtype=_BF16) * 0.25,
        torch.randn(3, 2, 64, device="cuda", dtype=_BF16) * 0.25,
    )
    with torch.no_grad():
        prep = prepare_input(x, gu)
        assert torch.equal(ffn(prep, gu, dn, activation=act), ffn(x, gu, dn, activation=act))
        assert torch.equal(
            ffn(prep, gu, dn, activation=act, residual=res, workspace_bytes=512),
            ffn(x, gu, dn, activation=act, residual=res, workspace_bytes=512),
        )


@_int8_gpu
@pytest.mark.parametrize("act", [_SWIGLU, Activation.gelu_tanh(), Activation.relu2()])
def test_gpu_convrot_int8_ffn_prepared_input_eager_compiled_and_launch_count(
    act: Activation,
) -> None:
    torch.manual_seed(987)
    gu, dn = _make_pair("convrot_int8", "convrot_int8", (256, 256, 256), act=act, seed=11, gs=256)
    x, res = (
        torch.randn(6, 256, device="cuda", dtype=_BF16) * 0.25,
        torch.randn(6, 256, device="cuda", dtype=_BF16) * 0.25,
    )
    prep = prepare_input(x, gu)
    assert torch.equal(
        ffn(prep, gu, dn, activation=act, workspace_bytes=4096),
        ffn(x, gu, dn, activation=act, workspace_bytes=4096),
    )

    rd, rp = res.clone(), res.clone()
    ffn(x, gu, dn, activation=act, residual=rd, out=rd)
    ffn(prep, gu, dn, activation=act, residual=rp, out=rp)
    assert torch.equal(rp, rd)

    with capture_triton_launches() as dl:
        ffn(x, gu, dn, activation=act)
    with capture_triton_launches() as rl:
        ffn(prep, gu, dn, activation=act)
    assert len(_prep_launches(rl)) == len(_prep_launches(dl)) - 1

    be = "inductor" if act.name == "swiglu" else "aot_eager"
    c_plain = torch.compile(
        lambda inp: ffn(prepare_input(inp, gu), gu, dn, activation=act),
        backend=be,
        fullgraph=True,
        dynamic=True,
    )
    c_res = torch.compile(
        lambda inp, b: ffn(prepare_input(inp, gu), gu, dn, activation=act, residual=b),
        backend=be,
        fullgraph=True,
        dynamic=True,
    )
    for rows in (3, 9):
        xi, bi = (
            torch.randn(rows, 256, device="cuda", dtype=_BF16) * 0.25,
            torch.randn(rows, 256, device="cuda", dtype=_BF16) * 0.25,
        )
        assert torch.equal(c_plain(xi), ffn(xi, gu, dn, activation=act))
        assert torch.equal(c_res(xi, bi), ffn(xi, gu, dn, activation=act, residual=bi))


# ---------------------------------------------------------------------------
# GPU Parameterized SwiGLU & ReLU2 / input_softcap contracts
# ---------------------------------------------------------------------------


@_int8_gpu
@pytest.mark.parametrize("dtype", [_BF16, torch.float16])
@pytest.mark.parametrize("up_first", [False, True])
def test_gpu_convrot_int8_ffn_parameterized_swiglu_unfused_and_linear_projections(
    dtype: torch.dtype, up_first: bool
) -> None:
    torch.manual_seed(1710 + int(up_first) + (0 if dtype is _BF16 else 100))
    tol = 2e-2 if dtype is _BF16 else 1e-2
    gu, dn = _make_pair("convrot_int8", "convrot_int8", (128, 192, 128), dtype=dtype, seed=1711)
    assert isinstance(dn, ConvRotInt8Tensor)
    gu_b, dn_b = (
        torch.randn(384, device="cuda", dtype=dtype) * 0.2,
        torch.randn(128, device="cuda", dtype=dtype) * 0.2,
    )
    x, res = (
        torch.randn(17, 128, device="cuda", dtype=dtype) * 3.0,
        torch.randn(17, 128, device="cuda", dtype=dtype) * 0.25,
    )

    with torch.inference_mode():
        proj = F.linear(x, gu, gu_b)
        for gb, ub, al, b in (
            (7.0, 7.0, 1.702, 1.0),
            (7.0, None, None, None),
            (None, None, 1.5, 0.5),
        ):
            act = Activation.swiglu(
                up_first=up_first, gate_bound=gb, up_bound=ub, gate_alpha=al, up_bias=b
            )
            out = ffn(x, gu, dn, gate_up_bias=gu_b, down_bias=dn_b, residual=res, activation=act)
            dref = _ref_int8_down(proj, dn, dn_b, act)
            torch.testing.assert_close(
                out, (res.float() + dref.float()).to(dtype), rtol=tol, atol=tol
            )
            lp = linear_projections(proj, [(dn, dn_b)], activation=act)[0]
            torch.testing.assert_close(lp, dref, rtol=tol, atol=tol)


@_int8_gpu
@pytest.mark.parametrize("dtype", [_BF16, torch.float16])
@pytest.mark.parametrize("up_first", [False, True])
def test_gpu_convrot_int8_ffn_parameterized_swiglu_fused_epilogue(
    dtype: torch.dtype, up_first: bool
) -> None:
    torch.manual_seed(1715 + int(up_first) + (0 if dtype is _BF16 else 100))
    # Crosses fused-SwiGLU dispatch thresholds on gfx1201, SM12x TMA, and SM8x async-copy.
    gu, dn = _make_pair("convrot_int8", "convrot_int8", (256, 2560, 256), dtype=dtype, seed=1713)
    gu_b = torch.randn(5120, device="cuda", dtype=dtype) * 0.2
    dn_b = torch.randn(256, device="cuda", dtype=dtype) * 0.2
    x = torch.randn(1029, 256, device="cuda", dtype=dtype) * 3.0
    exp_k = _fused_swiglu_kernel()
    cfgs = (
        (7.0, 7.0, 1.702, 1.0),
        (8.0, 5.0, 1.5, 0.5),
        (7.0, None, None, None),
        (None, None, 1.702, 1.0),
    )

    with torch.inference_mode():
        first_out: torch.Tensor | None = None
        for idx, (gb, ub, al, b) in enumerate(cfgs):
            act = Activation.swiglu(
                up_first=up_first, gate_bound=gb, up_bound=ub, gate_alpha=al, up_bias=b
            )
            with capture_triton_launches() as launched:
                out = ffn(x, gu, dn, gate_up_bias=gu_b, down_bias=dn_b, activation=act)
            if idx == 0:
                first_out = out
            if exp_k is not None:
                assert any(exp_k in name for name in launched), launched
            ref = _reference_ffn(x, gu, dn, gate_up_bias=gu_b, down_bias=dn_b, activation=act)
            assert _rel_l2(out, ref) < 1e-2

        plain_act = Activation.swiglu(up_first=up_first)
        out_plain = ffn(x, gu, dn, gate_up_bias=gu_b, down_bias=dn_b, activation=plain_act)
        assert first_out is not None
        assert float((first_out.float() - out_plain.float()).abs().max().item()) > 0.5


@_trellis_w8a8
def test_gpu_parameterized_swiglu_ffn_trellis_compile_opcheck_and_graph() -> None:
    torch.manual_seed(1720)
    gu_i, dn_i = _make_pair("convrot_int8", "convrot_int8", (256, 256, 256), seed=1721)
    gu_t, dn_t = _make_pair("convrot_trellis", "convrot_trellis", (256, 256, 256), seed=1723)
    assert isinstance(gu_i, ConvRotInt8Tensor)
    assert isinstance(dn_i, ConvRotInt8Tensor)
    gpt_oss = Activation.swiglu(gate_bound=7.0, up_bound=7.0, gate_alpha=1.702, up_bias=1.0)

    with torch.inference_mode():
        xt = torch.randn(32, 256, device="cuda", dtype=_BF16) * 2.5
        for gw, dw in ((gu_t, dn_t), (gu_i, dn_t), (gu_t, dn_i)):
            exp = _reference_ffn(xt, gw, dw, activation=gpt_oss)
            torch.testing.assert_close(
                ffn(xt, gw, dw, activation=gpt_oss), exp, rtol=2e-2, atol=2e-2
            )

        _assert_compile_1frame_ffn(gu_i, dn_i, _SWIGLU, (5, 19, 144), backend="aot_eager")
        _assert_compile_1frame_ffn(gu_i, dn_i, gpt_oss, (5, 19, 144), backend="inductor")

        def _dyn(inp: torch.Tensor, gb: float, ub: float, al: float, b: float) -> torch.Tensor:
            a = Activation.swiglu(gate_bound=gb, up_bound=ub, gate_alpha=al, up_bias=b)
            return ffn(inp, gu_i, dn_i, activation=a)

        c_dyn = torch.compile(_dyn, backend="eager", fullgraph=True, dynamic=True)
        for rows, gb, ub, al, b in (
            (5, 7.0, 7.0, 1.702, 1.0),
            (19, 8.0, 6.0, 1.5, 0.5),
            (144, 5.5, 9.0, 2.0, -0.25),
        ):
            xi = torch.randn(rows, 256, device="cuda", dtype=_BF16) * 2.5
            torch.testing.assert_close(
                c_dyn(xi, gb, ub, al, b), _dyn(xi, gb, ub, al, b), rtol=0, atol=0
            )

        x_op = torch.randn(8, 256, device="cuda", dtype=_BF16) * 2.0
        p_op = prepare_input(x_op, gu_i)
        assert p_op.scale is not None
        params = [7.0, 7.0, 1.702, 1.0]
        _opcheck_int8_ffn(x_op, gu_i, dn_i, params=params)
        _opcheck_int8_ffn(p_op.data, gu_i, dn_i, prep_scale=p_op.scale, params=params, dtype=_BF16)
        x_p = torch.randn(8, 512, device="cuda", dtype=_BF16) * 2.0
        torch.library.opcheck(
            torch.ops.piper_kernels.convrot_int8_prepare_input,
            (x_p, 64, "swiglu", None, False, params),
        )
        s_in = torch.randn(128, 256, device="cuda", dtype=_BF16) * 2.5
        s_res = torch.randn(128, 256, device="cuda", dtype=_BF16) * 0.25
        _assert_ffn_cudagraph(s_in, s_res, gu_i, dn_i, act=gpt_oss, fresh_scale=2.5)


@_trellis_w8a8
@pytest.mark.parametrize("dtype", [_BF16, torch.float16])
def test_gpu_relu2_and_input_softcap_ffn_linear_compile_opcheck_and_graph(
    dtype: torch.dtype,
) -> None:
    torch.manual_seed(1740 + (0 if dtype is _BF16 else 100))
    r2 = Activation.relu2()
    gu_i, dn_i = _make_pair(
        "convrot_int8", "convrot_int8", (256, 256, 128), act=r2, dtype=dtype, seed=1741
    )
    gu_t, dn_t = _make_pair(
        "convrot_trellis", "convrot_trellis", (256, 256, 128), act=r2, dtype=dtype, seed=1743
    )
    assert isinstance(gu_i, ConvRotInt8Tensor)
    assert isinstance(dn_i, ConvRotInt8Tensor)
    gu_b = torch.randn(256, device="cuda", dtype=dtype) * 0.2
    dn_b = torch.randn(128, device="cuda", dtype=dtype) * 0.2
    x = torch.randn(19, 256, device="cuda", dtype=dtype) * 8.0
    res = torch.randn(19, 128, device="cuda", dtype=dtype) * 0.25
    acts = (
        r2,
        Activation.relu2(input_softcap=16.0),
        Activation.gelu(),
        Activation.gelu(input_softcap=16.0),
        Activation.gelu_tanh(input_softcap=16.0),
    )

    with torch.inference_mode():
        proj_i = F.linear(x, gu_i, gu_b)
        for act in acts:
            kw: dict[str, Any] = {
                "gate_up_bias": gu_b,
                "down_bias": dn_b,
                "residual": res,
                "activation": act,
            }
            for gw, dw in ((gu_i, dn_i), (gu_t, dn_t), (gu_t, dn_i)):
                assert _rel_l2(ffn(x, gw, dw, **kw), _reference_ffn(x, gw, dw, **kw)) < 1e-2
            lp = linear_projections(proj_i, [(dn_i, dn_b)], activation=act)[0]
            assert _rel_l2(lp, _ref_int8_down(proj_i, dn_i, dn_b, act)) < 1e-2

        diff = (
            (
                ffn(x, gu_i, dn_i, activation=r2).float()
                - ffn(x, gu_i, dn_i, activation=acts[1]).float()
            )
            .abs()
            .max()
        )
        assert float(diff.item()) > 1.0
        xu = torch.randn(16, 256, device="cuda", dtype=dtype)
        pu = F.linear(xu, gu_i, gu_b)
        for fac in (Activation.relu2, Activation.gelu, Activation.gelu_tanh):
            a_big, a_raw = fac(input_softcap=1e8), fac()
            torch.testing.assert_close(
                ffn(xu, gu_i, dn_i, activation=a_big),
                ffn(xu, gu_i, dn_i, activation=a_raw),
                rtol=1e-2,
                atol=1e-2,
            )
            lp_big = linear_projections(pu, [(dn_i, dn_b)], activation=a_big)[0]
            lp_raw = linear_projections(pu, [(dn_i, dn_b)], activation=a_raw)[0]
            torch.testing.assert_close(lp_big, lp_raw, rtol=1e-2, atol=1e-2)

        cap16 = acts[1]
        be = "inductor" if dtype is _BF16 else "aot_eager"
        _assert_compile_1frame_ffn(
            gu_i, dn_i, cap16, (5, 19, 65), backend=be, dtype=dtype, scale=6.0
        )
        c_cap = torch.compile(
            lambda inp, c: ffn(inp, gu_i, dn_i, activation=Activation.relu2(input_softcap=c)),
            backend="eager",
            fullgraph=True,
            dynamic=True,
        )
        for rows, cap in ((5, 8.0), (19, 16.0), (65, 30.0)):
            xi = torch.randn(rows, 256, device="cuda", dtype=dtype) * 6.0
            a_c = Activation.relu2(input_softcap=cap)
            torch.testing.assert_close(
                c_cap(xi, cap), ffn(xi, gu_i, dn_i, activation=a_c), rtol=0, atol=0
            )

        if dtype is _BF16:
            x_op = torch.randn(8, 256, device="cuda", dtype=dtype) * 6.0
            _opcheck_int8_ffn(x_op, gu_i, dn_i, act_name="relu2", params=[16.0])
            torch.library.opcheck(
                torch.ops.piper_kernels.convrot_int8_prepare_input,
                (x_op, 64, "relu2", None, False, [16.0]),
            )
            s_in = torch.randn(32, 256, device="cuda", dtype=dtype) * 6.0
            s_res = torch.randn(32, 128, device="cuda", dtype=dtype) * 0.25
            _assert_ffn_cudagraph(s_in, s_res, gu_i, dn_i, act=cap16, fresh_scale=6.0)


# ---------------------------------------------------------------------------
# GPU Chunked launches & workspace peak memory contracts
# ---------------------------------------------------------------------------


@_int8_gpu
@pytest.mark.parametrize("act", [_SWIGLU, Activation.swiglu(up_first=True), Activation.gelu_tanh()])
@pytest.mark.parametrize("target_rows", [1, 4, 16])
def test_gpu_convrot_int8_ffn_chunks_launches_and_matches_reference(
    act: Activation, target_rows: int
) -> None:
    """Chunked ConvRot INT8 FFN runs 2 preps + 2 GEMMs per chunk across gated/one-source ops."""
    torch.manual_seed(2440)
    gu, dn = _make_pair("convrot_int8", "convrot_int8", (64, 64, 32), act=act, seed=2441)
    assert isinstance(gu, ConvRotInt8Tensor)
    assert isinstance(dn, ConvRotInt8Tensor)
    x = torch.randn(2, 5, 64, device="cuda", dtype=_BF16) * 0.25
    gu_b = torch.randn(gu.shape[0], device="cuda", dtype=_BF16) * 0.05
    dn_b = torch.randn(32, device="cuda", dtype=_BF16) * 0.05
    bytes_per_row = gu.shape[0] * 2 + 64 + 4
    budget = target_rows * bytes_per_row

    with torch.inference_mode():
        unchunked = ffn(x, gu, dn, gate_up_bias=gu_b, down_bias=dn_b, activation=act)
        with capture_triton_launches() as launched:
            actual = ffn(
                x, gu, dn, gate_up_bias=gu_b, down_bias=dn_b, activation=act, workspace_bytes=budget
            )
        proj = int8_reference.linear(x, gu.qdata, gu.scale, gu.group_size, gu_b)
        exp = _ref_int8_down(proj, dn, dn_b, act)

    chunks = (10 + target_rows - 1) // target_rows
    preps = _prep_launches(launched)
    assert len(preps) == 2 * chunks
    assert len(launched) - len(preps) == 2 * chunks
    assert torch.equal(actual, unchunked)
    assert _rel_l2(actual, exp) < 1e-2


@_int8_gpu
@pytest.mark.parametrize("up_first", [False, True])
def test_gpu_convrot_int8_ffn_fused_swiglu_chunks_and_bounds_workspace(up_first: bool) -> None:
    """Chunked fused SwiGLU launches once per chunk and halves the projection workspace."""
    torch.manual_seed(2490 + int(up_first))
    chunk_rows = 1024
    gu, dn = _make_pair("convrot_int8", "convrot_int8", (256, 2560, 256), seed=2491)
    x = torch.randn(2 * chunk_rows, 256, device="cuda", dtype=_BF16) * 0.25
    gu_b, dn_b = (
        torch.randn(5120, device="cuda", dtype=_BF16) * 0.05,
        torch.randn(256, device="cuda", dtype=_BF16) * 0.05,
    )
    act = Activation.swiglu(up_first=up_first)
    exp_k = _fused_swiglu_kernel()
    budget = chunk_rows * (5120 * 2 + 2560 + 4)

    with torch.inference_mode():
        _ = ffn(
            x, gu, dn, gate_up_bias=gu_b, down_bias=dn_b, activation=act, workspace_bytes=budget
        )
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        with capture_triton_launches() as launched:
            actual = ffn(
                x, gu, dn, gate_up_bias=gu_b, down_bias=dn_b, activation=act, workspace_bytes=budget
            )
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - base
        exp = _reference_ffn(x, gu, dn, gate_up_bias=gu_b, down_bias=dn_b, activation=act)

    assert _rel_l2(actual, exp) < 1e-2
    assert len(_prep_launches(launched)) == 4
    if exp_k is not None:
        assert sum(exp_k in name for name in launched) == 2
        assert peak < 11 * 1024 * 1024


def test_ffn_symint_workspace_bytes_in_fake_tensor_mode() -> None:
    """FakeTensorMode accepts symbolic workspace_bytes on generic and ConvRot INT8 ffn."""
    env = ShapeEnv()
    with FakeTensorMode(shape_env=env):
        wb = env.create_unbacked_symint()
        x = torch.empty((8, 64), device="cuda", dtype=_BF16)
        gu = torch.empty((128, 64), device="cuda", dtype=_BF16)
        dn = torch.empty((64, 64), device="cuda", dtype=_BF16)
        with torch.inference_mode():
            out_dense = ffn(x, gu, dn, workspace_bytes=wb)
        assert tuple(out_dense.shape) == (8, 64)

        gu_i8 = ConvRotInt8Tensor(
            torch.empty((128, 64), device="cuda", dtype=torch.int8),
            torch.empty((128, 1), device="cuda", dtype=torch.float32),
            group_size=64,
        )
        dn_i8 = ConvRotInt8Tensor(
            torch.empty((64, 64), device="cuda", dtype=torch.int8),
            torch.empty((64, 1), device="cuda", dtype=torch.float32),
            group_size=64,
        )
        with torch.inference_mode():
            out_i8 = ffn(x, gu_i8, dn_i8, workspace_bytes=wb)
        assert tuple(out_i8.shape) == (8, 64)


def test_ffn_balanced_workspace_chunk_sizing() -> None:
    """FFN chunk resolvers balance uneven rows, avoid needless splits, and guard edge inputs."""
    assert balance_chunk_size(2100, 1024, alignment=128) == 768
    assert balance_chunk_size(2048, 1024, alignment=128) == 1024
    assert balance_chunk_size(135, 64, alignment=64) == 64
    assert balance_chunk_size(15, 4) == 4
    assert balance_chunk_size(10, 16) == 10
    assert balance_chunk_size(0, 128) == 1
    assert balance_chunk_size(0, 128, alignment=64) == 64
    assert balance_chunk_size(10, 0) == 1
    assert balance_chunk_size(100, 32, alignment=64) == 64

    gu = torch.empty((5120, 256), dtype=torch.int8)
    dn = torch.empty((256, 2560), dtype=torch.int8)
    bpr_i8 = 5120 * 2 + 2560 + 4
    assert (
        resolve_convrot_int8_chunk_rows(
            gu,
            dn,
            _SWIGLU,
            adds_residual=False,
            logical_dtype=_BF16,
            total_rows=2100,
            workspace_bytes=1024 * bpr_i8,
        )
        == 768
    )
    # 200 rows fit in raw_rows=240 without needlessly splitting at 128.
    assert (
        resolve_convrot_int8_chunk_rows(
            gu,
            dn,
            _SWIGLU,
            adds_residual=False,
            logical_dtype=_BF16,
            total_rows=200,
            workspace_bytes=240 * bpr_i8,
        )
        == 200
    )
    # Generic SwiGLU: (64 + 32) * 2 B = 192 B/row; unary ReLU2: (64 + 64) * 2 B = 256 B/row.
    assert (
        resolve_generic_chunk_rows(_BF16, 64, _SWIGLU, total_rows=10, workspace_bytes=192 * 4) == 4
    )
    assert (
        resolve_generic_chunk_rows(
            _BF16, 64, Activation.relu2(), total_rows=10, workspace_bytes=256 * 4
        )
        == 4
    )
    assert (
        resolve_generic_chunk_rows(
            _BF16, 64, Activation.gelu(), total_rows=12, workspace_bytes=256 * 3, row_alignment=4
        )
        == 4
    )
    # Symbolic workspace_bytes must still respect row_alignment.
    env = ShapeEnv()
    with FakeTensorMode(shape_env=env):
        sym_wb = env.create_unbacked_symint()
        c_rows = resolve_convrot_int8_chunk_rows(
            gu,
            dn,
            _SWIGLU,
            adds_residual=False,
            logical_dtype=_BF16,
            total_rows=12,
            workspace_bytes=sym_wb,
            row_alignment=3,
        )
        g_rows = resolve_generic_chunk_rows(
            _BF16,
            64,
            Activation.gelu(),
            total_rows=12,
            workspace_bytes=sym_wb,
            row_alignment=3,
        )
    assert c_rows % 3 == 0
    assert c_rows >= 3
    assert g_rows % 3 == 0
    assert g_rows >= 3


# ---------------------------------------------------------------------------
# Pre-FFN norm contracts (CPU dense/autograd, validation, aliasing, GPU fused)
# ---------------------------------------------------------------------------


def _build_mod_norm_case(
    mode: str,
    shape: tuple[int, ...],
    *,
    device: str | torch.device,
    dtype: torch.dtype,
    track: Callable[[torch.Tensor], torch.Tensor],
) -> Norm:
    h, lead = shape[-1], shape[:-1]
    rows = 1
    for d in lead:
        rows *= d
    bcast_shapes: dict[str, tuple[tuple[int, ...], tuple[int, ...], bool, float | None]] = {
        "adaln_const": ((h,), (h,), True, None),
        "adaln_per_row": (shape, shape, False, 0.0),
        "adaln_prefix_bcast": ((lead[0], 1, h), (lead[0], 1, h), False, None),
        "adaln_suffix_bcast": ((1, lead[1], h), (1, lead[1], h), False, None),
        "adaln_mismatched_bcast": ((lead[0], 1, h), (1, lead[1], h), False, None),
    }
    if mode in bcast_shapes:
        s_shape, t_shape, has_weight, scale_offset = bcast_shapes[mode]
        w = track(torch.randn(h, device=device, dtype=dtype) * 0.2 + 1.0) if has_weight else None
        ms = track(torch.randn(s_shape, device=device, dtype=dtype) * 0.2)
        mt = track(torch.randn(t_shape, device=device, dtype=dtype) * 0.2)
        return Norm.layer(w).modulated(ms, mt, scale_offset=scale_offset)
    ms = track(torch.randn(4, h, device=device, dtype=dtype) * 0.2)
    mt = track(torch.randn(4, h, device=device, dtype=dtype) * 0.2)
    if mode == "adaln_indexed_py":
        idx = torch.randint(-4, 4, (rows,), device=device, dtype=torch.int64)
        return Norm.layer().modulated(ms, mt, indices=idx, python_indexing=True)
    idx = torch.randint(0, 4, lead, device=device, dtype=torch.int32)
    return Norm.rms().modulated(ms, mt, indices=idx, python_indexing=False)


def _build_norm_case(
    mode: str,
    shape: tuple[int, ...],
    *,
    device: str | torch.device,
    dtype: torch.dtype,
    requires_grad: bool = False,
) -> tuple[Norm, list[torch.Tensor]]:
    """Build a Norm variant and list of differentiable leaf parameter tensors."""
    h = shape[-1]
    params: list[torch.Tensor] = []

    def _p(t: torch.Tensor) -> torch.Tensor:
        if requires_grad:
            t = t.detach().clone().requires_grad_(True)
            params.append(t)
        return t

    if mode.startswith("adaln_"):
        spec = _build_mod_norm_case(mode, shape, device=device, dtype=dtype, track=_p)
    elif mode == "rms":
        spec = Norm.rms(
            _p(torch.randn(h, device=device, dtype=dtype) * 0.2 + 1.0), eps=1e-5, weight_offset=0.5
        )
    elif mode == "rms_noweight":
        spec = Norm.rms(eps=1e-5)
    elif mode in ("layer", "layer_fp32_params"):
        p_dt = torch.float32 if mode == "layer_fp32_params" else dtype
        w = _p(torch.randn(h, device=device, dtype=p_dt) * 0.2 + 1.0)
        b = _p(torch.randn(h, device=device, dtype=p_dt) * 0.1)
        spec = Norm.layer(w, b, eps=1e-5)
    elif mode in ("gated_silu", "gated_sigmoid_pre"):
        w = _p(torch.randn(h, device=device, dtype=dtype) * 0.2 + 1.0)
        g_t = _p(torch.randn(shape, device=device, dtype=dtype) * 0.5)
        if mode == "gated_silu":
            spec = Norm.rms(w).gated(g_t, gate_type="silu", norm_before_gate=True)
        else:
            b = _p(torch.randn(h, device=device, dtype=dtype) * 0.1)
            spec = Norm.layer(w, b).gated(g_t, gate_type="sigmoid", norm_before_gate=False)
    else:
        g, d = (4, h // 4) if mode == "grouped_in_row" else (shape[-2], shape[-1])
        w = _p(torch.randn(g, d, device=device, dtype=dtype) * 0.2 + 1.0)
        if mode == "grouped_per_group":
            spec = Norm.rms(w, eps=1e-5)
        else:
            b = _p(torch.randn(g, d, device=device, dtype=dtype) * 0.1)
            spec = Norm.layer(w, b, eps=1e-5)
    return spec, params


@pytest.mark.parametrize(
    "mode",
    [
        "rms",
        "rms_noweight",
        "layer",
        "layer_fp32_params",
        "gated_silu",
        "gated_sigmoid_pre",
        "adaln_const",
        "adaln_per_row",
        "adaln_prefix_bcast",
        "adaln_suffix_bcast",
        "adaln_mismatched_bcast",
        "adaln_indexed_py",
        "adaln_indexed_raw",
        "grouped_flatten",
        "grouped_in_row",
        "grouped_per_group",
    ],
)
@pytest.mark.parametrize("workspace_bytes", [None, 512])
def test_cpu_dense_ffn_norm_variants_chunked_and_autograd(
    mode: str, workspace_bytes: int | None
) -> None:
    torch.manual_seed(2600)
    dtype = _BF16 if mode == "layer_fp32_params" else torch.float32
    tol = 3e-2 if dtype is _BF16 else 1e-5
    if mode == "grouped_flatten":
        shape: tuple[int, ...] = (2, 5, 4, 8)
        in_f = 32
    elif mode == "grouped_per_group":
        shape = (3, 4, 16)
        in_f = 16
    else:
        shape = (2, 5, 32)
        in_f = 32

    x = (torch.randn(shape, dtype=dtype) * 0.5).requires_grad_(True)
    gu = (torch.randn(24, in_f, dtype=dtype) * 0.2).requires_grad_(True)
    dn = (torch.randn(16, 24, dtype=dtype) * 0.2).requires_grad_(True)
    gu_b = (torch.randn(24, dtype=dtype) * 0.05).requires_grad_(True)
    dn_b = (torch.randn(16, dtype=dtype) * 0.05).requires_grad_(True)
    act = Activation.gelu()
    norm_spec, norm_params = _build_norm_case(
        mode, shape, device="cpu", dtype=dtype, requires_grad=True
    )

    actual = ffn(
        x,
        gu,
        dn,
        gate_up_bias=gu_b,
        down_bias=dn_b,
        activation=act,
        norm=norm_spec,
        workspace_bytes=workspace_bytes,
    )
    x_ref = x.detach().clone().requires_grad_(True)
    gu_ref = gu.detach().clone().requires_grad_(True)
    dn_ref = dn.detach().clone().requires_grad_(True)
    gub_ref = gu_b.detach().clone().requires_grad_(True)
    dnb_ref = dn_b.detach().clone().requires_grad_(True)
    torch.manual_seed(2600)
    ref_norm, ref_norm_params = _build_norm_case(
        mode, shape, device="cpu", dtype=dtype, requires_grad=True
    )
    with torch.no_grad():
        for dst, src in zip(ref_norm_params, norm_params, strict=True):
            dst.copy_(src)
        if norm_spec._mod_indices is not None:
            ref_norm = ref_norm._with_modulated(
                ref_norm._mod_scale,
                ref_norm._mod_shift,
                indices=norm_spec._mod_indices,
            )
    exp = _reference_ffn(
        x_ref,
        gu_ref,
        dn_ref,
        gate_up_bias=gub_ref,
        down_bias=dnb_ref,
        activation=act,
        norm=ref_norm,
    )
    torch.testing.assert_close(actual, exp, rtol=tol, atol=tol)

    go = torch.randn_like(actual)
    actual.backward(go)
    exp.backward(go)
    for ta, tr in zip(
        (x, gu, dn, gu_b, dn_b, *norm_params),
        (x_ref, gu_ref, dn_ref, gub_ref, dnb_ref, *ref_norm_params),
        strict=True,
    ):
        assert ta.grad is not None
        assert tr.grad is not None
        torch.testing.assert_close(ta.grad, tr.grad, rtol=tol, atol=tol)


def test_ffn_norm_validation_and_autocast_no_cast_cpu() -> None:
    torch.manual_seed(2610)
    x = torch.randn(2, 4, 64, dtype=_BF16)
    gu, dn = _make_pair("convrot_int8", "convrot_int8", (64, 64, 64), device="cpu", seed=2611)
    dgu = torch.randn(128, 64, dtype=_BF16) * 0.1
    ddn = torch.randn(64, 64, dtype=_BF16) * 0.1
    n_layer = Norm.layer(torch.ones(64, dtype=_BF16), torch.zeros(64, dtype=_BF16))

    _raises(
        ValueError,
        "Cannot combine PreparedActivation input with norm",
        ffn,
        prepare_input(x, dgu),
        dgu,
        ddn,
        norm=n_layer,
    )
    _raises(TypeError, "must be a Norm or None", ffn, x, dgu, ddn, norm="layer")
    _raises(
        ValueError,
        "float16, bfloat16, or float32",
        ffn,
        x.double(),
        dgu.double(),
        ddn.double(),
        norm=Norm.rms(),
    )
    _raises(
        ValueError,
        r"weight must have shape \[64\]",
        ffn,
        x,
        dgu,
        ddn,
        norm=Norm.rms(torch.ones(32, dtype=_BF16)),
    )
    _raises(
        ValueError,
        "incompatible with in_features",
        ffn,
        x,
        dgu,
        ddn,
        norm=Norm.layer(torch.ones(4, 32, dtype=_BF16)),
    )
    _raises(TypeError, "must be an unquantized torch.Tensor", ffn, x, dgu, ddn, norm=Norm.rms(gu))

    out_guard = torch.full((2, 4, 64), -5.0, dtype=_BF16)
    nw_grad = torch.ones(64, dtype=_BF16, requires_grad=True)
    _raises(RuntimeError, "inference-only", ffn, x, gu, dn, norm=Norm.rms(nw_grad), out=out_guard)
    _raises(RuntimeError, "out=", ffn, x, dgu, ddn, norm=Norm.rms(nw_grad), out=out_guard)
    assert torch.all(out_guard == -5.0)

    xf = torch.randn(2, 4, 64, dtype=torch.float32)
    # Explicit dtype override on validate_norm must govern residual dtype checking too.
    validate_norm(xf, Norm.rms(), residual=xf.to(_BF16), dtype=_BF16)
    _raises(
        ValueError,
        "residual dtype",
        validate_norm,
        xf,
        Norm.rms(),
        residual=xf,
        dtype=_BF16,
    )
    with torch.autocast("cpu", dtype=_BF16), InputCastCounter(xf) as ctr:
        _raises(
            ValueError,
            r"weight must have shape \[64\]",
            ffn,
            xf,
            dgu,
            ddn,
            norm=Norm.rms(torch.ones(32, dtype=_BF16)),
        )
    assert ctr.count == 0


def test_ffn_norm_aliasing_meta_and_fake(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(2615)
    gu, dn = _make_pair("convrot_int8", "convrot_int8", (64, 64, 64), device="cpu", seed=2616)
    g_w, d_w = torch.randn(32, 16) * 0.2, torch.randn(16, 16) * 0.2
    w16, b16 = torch.randn(16) * 0.2 + 1.0, torch.randn(16) * 0.1
    n16 = Norm.layer(w16, b16)
    for wb in (None, 1):
        h = torch.randn(4, 16)
        hb = h.clone()
        oh = ffn(hb, g_w, d_w, norm=n16, residual=hb, out=hb, workspace_bytes=wb)
        assert oh is hb
        torch.testing.assert_close(oh, _reference_ffn(h, g_w, d_w, norm=n16, residual=h))

        x2, r2 = torch.randn(4, 16), torch.randn(4, 16)
        x2b = x2.clone()
        o2 = ffn(x2b, g_w, d_w, norm=n16, residual=r2, out=x2b, workspace_bytes=wb)
        assert o2 is x2b
        torch.testing.assert_close(o2, _reference_ffn(x2, g_w, d_w, norm=n16, residual=r2))

        buf = torch.randn(6, 16)
        e_shift = _reference_ffn(buf[:-1].clone(), g_w, d_w, norm=n16)
        o_shift = ffn(buf[:-1], g_w, d_w, norm=n16, out=buf[1:], workspace_bytes=wb)
        assert o_shift.data_ptr() == buf[1:].data_ptr()
        torch.testing.assert_close(o_shift, e_shift)

        x3, gate3 = torch.randn(4, 16), torch.randn(4, 16)
        g3b = gate3.clone()
        o_gate = ffn(x3, g_w, d_w, norm=Norm.rms(w16).gated(g3b), out=g3b, workspace_bytes=wb)
        assert o_gate is g3b
        torch.testing.assert_close(
            o_gate, _reference_ffn(x3, g_w, d_w, norm=Norm.rms(w16).gated(gate3))
        )

    guard = forbid_device_probes(monkeypatch, "meta/FakeTensor ffn+norm probed device")
    with forbid_triton_driver():
        xm = torch.empty((2, 5, 4, 16), device="meta", dtype=_BF16)
        wm = torch.empty((4, 16), device="meta", dtype=_BF16)
        bm = torch.empty((4, 16), device="meta", dtype=_BF16)
        om = ffn(xm, gu.to("meta"), dn.to("meta"), norm=Norm.layer(wm, bm))
        assert (om.device.type, om.shape, om.dtype) == ("meta", (2, 5, 64), _BF16)

        with FakeTensorMode() as fm:
            xf_c = torch.empty((2, 5, 4, 16), device="cuda", dtype=_BF16)
            wf_c = torch.empty((4, 16), device="cuda", dtype=_BF16)
            bf_c = torch.empty((4, 16), device="cuda", dtype=_BF16)
            of_c = ffn(
                xf_c,
                fm.from_tensor(gu).to("cuda"),
                fm.from_tensor(dn).to("cuda"),
                norm=Norm.layer(wf_c, bf_c),
            )
            assert (of_c.device.type, of_c.shape, of_c.dtype) == ("cuda", (2, 5, 64), _BF16)
    assert guard.call_count == 0


@_trellis_w8a8
def test_gpu_convrot_int8_ffn_gelu_exact_parity_compile_opcheck_and_graph() -> None:
    torch.manual_seed(2620)
    act_gelu = Activation.gelu()
    act_cap = Activation.gelu(input_softcap=16.0)
    gu_i, dn_i = _make_pair(
        "convrot_int8", "convrot_int8", (256, 256, 128), act=act_gelu, seed=2621
    )
    assert isinstance(gu_i, ConvRotInt8Tensor)
    assert isinstance(dn_i, ConvRotInt8Tensor)
    x = torch.randn(19, 256, device="cuda", dtype=_BF16) * 2.5

    with torch.inference_mode():
        # Exact gelu matches F.gelu(..., approximate="none") and differs from gelu_tanh.
        y_exact = ffn(x, gu_i, dn_i, activation=act_gelu)
        y_approx = ffn(x, gu_i, dn_i, activation=Activation.gelu_tanh())
        y_ref = _reference_ffn(x, gu_i, dn_i, activation=act_gelu)
        assert _rel_l2(y_exact, y_ref) < 1e-2
        assert _rel_l2(y_exact, y_ref) < _rel_l2(y_approx, y_ref)

        _assert_compile_1frame_ffn(gu_i, dn_i, act_gelu, (5, 19, 65), backend="inductor")
        _assert_compile_1frame_ffn(gu_i, dn_i, act_cap, (5, 19, 65), backend="aot_eager")

        x_op = torch.randn(8, 256, device="cuda", dtype=_BF16) * 2.0
        _opcheck_int8_ffn(x_op, gu_i, dn_i, act_name="gelu")
        _opcheck_int8_ffn(x_op, gu_i, dn_i, act_name="gelu", params=[16.0])
        torch.library.opcheck(
            torch.ops.piper_kernels.convrot_int8_prepare_input,
            (x_op, 64, "gelu", None, False, [16.0]),
        )

        s_in = torch.randn(32, 256, device="cuda", dtype=_BF16) * 2.0
        s_res = torch.randn(32, 128, device="cuda", dtype=_BF16) * 0.25
        _assert_ffn_cudagraph(s_in, s_res, gu_i, dn_i, act=act_gelu, fresh_scale=2.0)


@_int8_gpu
@pytest.mark.parametrize("act", [Activation.gelu(), Activation.gelu(input_softcap=16.0)])
def test_gpu_convrot_int8_gelu_wide_k_projections_and_moe_ffn(act: Activation) -> None:
    """Verify wide-K (4608) linear_projections and quantized ConvRot INT8 moe_ffn exact GELU."""
    torch.manual_seed(2625)
    # 1) Wide K=4608 exercises multi-chunk ConvRot preparation with tl.math.erf.
    x_wide = torch.randn(12, 4608, device="cuda", dtype=_BF16) * 2.5
    w_wide = _make_weight("convrot_int8", 128, 4608, dtype=_BF16, device="cuda", seed=2626)
    b_wide = torch.randn(128, device="cuda", dtype=_BF16) * 0.05
    with torch.inference_mode():
        lp_out = linear_projections(x_wide, [(w_wide, b_wide)], activation=act)[0]
        lp_ref = linear(prepare_input(act(x_wide), w_wide), w_wide, b_wide)
    assert _rel_l2(lp_out, lp_ref) < 2e-2

    # 2) Quantized ConvRot INT8 moe_ffn with exact GELU / softcapped exact GELU.
    rows, n_exp, top_k, hidden, inter = 24, 4, 2, 128, 128
    x_moe = torch.randn(rows, hidden, device="cuda", dtype=_BF16) * 2.0
    gu_hp = torch.randn(n_exp, inter, hidden, dtype=_BF16) * 0.1
    dn_hp = torch.randn(n_exp, hidden, inter, dtype=_BF16) * 0.1
    gu_q = ConvRotInt8Tensor.from_hp(gu_hp, group_size=64).to("cuda")
    dn_q = ConvRotInt8Tensor.from_hp(dn_hp, group_size=64).to("cuda")
    logits = torch.randn(rows, n_exp, device="cuda", dtype=torch.float32)
    tk_vals, tk_ids = torch.topk(logits, top_k, dim=-1)
    tk_w = torch.softmax(tk_vals, dim=-1)
    with torch.inference_mode():
        moe_out = moe_ffn(x_moe, gu_q, dn_q, tk_ids.to(torch.int32), tk_w, activation=act)
        ref = torch.zeros((rows, hidden), device="cuda", dtype=torch.float32)
        for slot in range(n_exp):
            hits = torch.nonzero(tk_ids == slot, as_tuple=False)
            if hits.shape[0] == 0:
                continue
            hr, hk = hits[:, 0], hits[:, 1]
            gu_e = ConvRotInt8Tensor.from_hp(gu_hp[slot], group_size=64).to("cuda")
            dn_e = ConvRotInt8Tensor.from_hp(dn_hp[slot], group_size=64).to("cuda")
            e_out = _reference_ffn(x_moe.index_select(0, hr), gu_e, dn_e, activation=act)
            ref.index_add_(0, hr, e_out.float() * tk_w[hr, hk, None])
    assert _rel_l2(moe_out, ref.to(_BF16)) < 2e-2


@_int8_gpu
@pytest.mark.parametrize(
    ("mode", "act", "chunked"),
    [
        ("layer", Activation.gelu(), False),
        ("layer", Activation.gelu(), True),
        ("layer_fp32_params", Activation.gelu(), True),
        ("rms", _SWIGLU, True),
        ("grouped_flatten", Activation.gelu(), False),
        ("grouped_flatten", Activation.gelu(), True),
        ("grouped_in_row", Activation.gelu(), True),
        ("grouped_per_group", Activation.gelu(), True),
        ("gated_silu", _SWIGLU, True),
        ("adaln_const", Activation.gelu(), True),
        ("adaln_prefix_bcast", Activation.gelu(), True),
        ("adaln_suffix_bcast", Activation.gelu(), True),
        ("adaln_mismatched_bcast", Activation.gelu(), True),
        ("adaln_mismatched_bcast", Activation.gelu(), False),
        ("adaln_indexed_py", Activation.gelu(), True),
    ],
)
def test_gpu_convrot_int8_ffn_norm_fused_kernels_and_parity(
    mode: str, act: Activation, chunked: bool
) -> None:
    """Verify fused norm+ConvRot+INT8 kernel runs per chunk (never standalone norm_kernel)."""
    torch.manual_seed(2630)
    if mode == "grouped_flatten":
        shape: tuple[int, ...] = (2, 17, 4, 64)
        in_f = 256
    elif mode == "grouped_per_group":
        shape = (8, 4, 64)
        in_f = 64
    else:
        shape = (2, 17, 256)
        in_f = 256

    out_f = 256 if mode == "rms" else 128
    gu, dn = _make_pair("convrot_int8", "convrot_int8", (in_f, 256, out_f), act=act, seed=2631)
    x = torch.randn(shape, device="cuda", dtype=_BF16) * 0.5
    gu_b = torch.randn(gu.shape[0], device="cuda", dtype=_BF16) * 0.02
    dn_b = torch.randn(out_f, device="cuda", dtype=_BF16) * 0.02
    norm_spec, _ = _build_norm_case(mode, shape, device="cuda", dtype=_BF16)

    # For Qwen3-VL main patch merger (grouped_flatten), also test broadcast-expanded 1-D weight.
    if mode == "grouped_flatten":
        w1d = torch.randn(64, device="cuda", dtype=_BF16) * 0.2 + 1.0
        b1d = torch.randn(64, device="cuda", dtype=_BF16) * 0.1
        norm_spec = Norm.layer(w1d.expand(4, 64), b1d.expand(4, 64), eps=1e-5)

    res = x.clone() if (mode == "rms") else None
    wb = 8 * (gu.shape[0] * 2 + 256 + 4) if chunked else None

    with torch.inference_mode():
        exp = _reference_ffn(
            x,
            gu,
            dn,
            gate_up_bias=gu_b,
            down_bias=dn_b,
            activation=act,
            norm=norm_spec,
            residual=None if res is None else res.clone(),
        )
        with capture_triton_launches() as launched:
            actual = ffn(
                res if res is not None else x,
                gu,
                dn,
                gate_up_bias=gu_b,
                down_bias=dn_b,
                activation=act,
                norm=norm_spec,
                residual=res,
                out=res,
                workspace_bytes=wb,
            )

    norm_rot_hits = [n for n in launched if "norm_rotate_quantize" in n]
    assert len(norm_rot_hits) >= (2 if chunked else 1), launched
    assert not any(n == "norm_kernel" for n in launched), launched
    if res is not None:
        assert actual.data_ptr() == res.data_ptr()
    assert _rel_l2(actual, exp) < 2e-2


@_int8_gpu
def test_gpu_convrot_int8_ffn_norm_chunked_bounds_peak_vram() -> None:
    """Chunked LayerNorm + exact GELU FFN bounds peak workspace well below unchunked spike."""
    torch.manual_seed(2640)
    rows, h, inter, out_f = 4096, 1024, 1024, 512
    act = Activation.gelu()
    gu, dn = _make_pair("convrot_int8", "convrot_int8", (h, inter, out_f), act=act, seed=2641)
    x = torch.randn(rows, h, device="cuda", dtype=_BF16) * 0.3
    nw = torch.randn(h, device="cuda", dtype=_BF16) * 0.2 + 1.0
    nb = torch.randn(h, device="cuda", dtype=_BF16) * 0.05
    n_layer = Norm.layer(nw, nb, eps=1e-5)
    budget = 2 * 1024 * 1024

    with torch.inference_mode():
        unchunked = ffn(x, gu, dn, activation=act, norm=n_layer)
        # Warm up kernels.
        _ = ffn(x, gu, dn, activation=act, norm=n_layer, workspace_bytes=budget)
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        with capture_triton_launches() as launched:
            chunked = ffn(x, gu, dn, activation=act, norm=n_layer, workspace_bytes=budget)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - base

    assert torch.equal(chunked, unchunked)
    # Output [4096, 512] BF16 = 4 MiB; budget = 2 MiB; full norm buffer alone would add 8 MiB.
    assert peak < 8 * 1024 * 1024, f"unexpected peak VRAM {peak / (1024 * 1024):.2f} MiB"
    assert sum("norm_rotate_quantize" in n for n in launched) >= 4
    assert not any(n == "norm_kernel" for n in launched)


@_int8_gpu
def test_gpu_convrot_int8_ffn_norm_unfused_fallback_and_noncontiguous() -> None:
    """Wide LayerNorm (>8192) vs two-pass RMSNorm, incompatible group_size, and neg/noncontig."""
    torch.manual_seed(2650)
    act = Activation.gelu()
    # 1) H = 8448 > FUSED_NORM_SINGLE_PASS_MAX_WIDTH (8192):
    #    LayerNorm takes chunked unfused norm_kernel; RMSNorm takes two-pass fused ConvRot norm.
    gu_w, dn_w = _make_pair("convrot_int8", "convrot_int8", (8448, 256, 128), act=act, seed=2651)
    x_w = torch.randn(10, 8448, device="cuda", dtype=_BF16) * 0.2
    nw_w = torch.randn(8448, device="cuda", dtype=_BF16) * 0.1 + 1.0
    nb_w = torch.randn(8448, device="cuda", dtype=_BF16) * 0.05
    n_wide_ln = Norm.layer(nw_w, nb_w)
    n_wide_rms = Norm.rms(nw_w)
    with torch.inference_mode():
        with capture_triton_launches() as ln_launched:
            out_w = ffn(x_w, gu_w, dn_w, activation=act, norm=n_wide_ln, workspace_bytes=64 * 1024)
        exp_w = _reference_ffn(x_w, gu_w, dn_w, activation=act, norm=n_wide_ln)
        with capture_triton_launches() as rms_launched:
            out_rms = ffn(
                x_w, gu_w, dn_w, activation=act, norm=n_wide_rms, workspace_bytes=64 * 1024
            )
        exp_rms = _reference_ffn(x_w, gu_w, dn_w, activation=act, norm=n_wide_rms)
    assert any(n == "norm_kernel" for n in ln_launched), ln_launched
    assert _rel_l2(out_w, exp_w) < 2e-2
    assert any("norm_rotate_quantize" in n for n in rms_launched), rms_launched
    assert not any(n == "norm_kernel" for n in rms_launched), rms_launched
    assert _rel_l2(out_rms, exp_rms) < 2e-2

    # 2) grouped_in_row where group_dim=192 does not divide group_size=256 (4*192=768 % 256 == 0).
    gu_g, dn_g = _make_pair(
        "convrot_int8", "convrot_int8", (768, 256, 128), act=act, seed=2653, gs=256
    )
    x_g = torch.randn(12, 4, 192, device="cuda", dtype=_BF16) * 0.3
    nw_g = torch.randn(4, 192, device="cuda", dtype=_BF16) * 0.1 + 1.0
    nb_g = torch.randn(4, 192, device="cuda", dtype=_BF16) * 0.05
    n_grp = Norm.layer(nw_g, nb_g)
    with torch.inference_mode():
        out_g = ffn(x_g, gu_g, dn_g, activation=act, norm=n_grp, workspace_bytes=16 * 1024)
        exp_g = _reference_ffn(x_g, gu_g, dn_g, activation=act, norm=n_grp)
    assert _rel_l2(out_g, exp_g) < 2e-2

    # 3) Contiguous negated views keep is_neg() after .contiguous() -> must take unfused fallback.
    gu_s, dn_s = _make_pair("convrot_int8", "convrot_int8", (256, 256, 128), act=act, seed=2655)
    x_c = torch.randn(8, 256, device="cuda", dtype=_BF16) * 0.3
    x_neg = torch._neg_view(x_c)
    w_neg = torch._neg_view(torch.randn(256, device="cuda", dtype=_BF16) * 0.1 + 1.0)
    assert x_neg.is_contiguous()
    assert x_neg.is_neg()
    assert w_neg.is_neg()
    n_neg = Norm.layer(w_neg)
    with torch.inference_mode():
        with capture_triton_launches() as neg_launched:
            out_neg = ffn(x_neg, gu_s, dn_s, activation=act, norm=n_neg, workspace_bytes=16 * 1024)
        exp_neg = _reference_ffn(x_neg, gu_s, dn_s, activation=act, norm=n_neg)
        # Non-contiguous strided slice also preserves parity.
        x_nc = torch.randn(8, 512, device="cuda", dtype=_BF16)[:, ::2] * 0.3
        out_nc = ffn(x_nc, gu_s, dn_s, activation=act, norm=Norm.layer(w_neg.clone()))
        exp_nc = _reference_ffn(x_nc, gu_s, dn_s, activation=act, norm=Norm.layer(w_neg.clone()))
    assert not any("norm_rotate_quantize" in n for n in neg_launched), neg_launched
    assert _rel_l2(out_neg, exp_neg) < 2e-2
    assert _rel_l2(out_nc, exp_nc) < 2e-2


@_int8_gpu
def test_gpu_convrot_int8_ffn_norm_static_scale_gated_and_aliasing() -> None:
    """Verify static activation scales + grouped gated norm and GPU out aliasing with norm."""
    torch.manual_seed(2658)
    act = Activation.gelu()
    gu, dn = _make_pair(
        "convrot_int8",
        "convrot_int8",
        (256, 256, 256),
        act=act,
        seed=2659,
        scales=(0.02, 0.005),
    )
    x = torch.randn(16, 4, 64, device="cuda", dtype=_BF16) * 0.3
    gw = torch.randn(4, 64, device="cuda", dtype=_BF16) * 0.1 + 1.0
    gate = torch.randn(16, 4, 64, device="cuda", dtype=_BF16) * 0.5
    n_gg = Norm.rms(gw).gated(gate, gate_type="silu", norm_before_gate=True)
    wb = 8 * (256 * 2 + 256 + 4)

    with torch.inference_mode():
        with capture_triton_launches() as launched:
            actual = ffn(x, gu, dn, activation=act, norm=n_gg, workspace_bytes=wb)
        ref_fused = linear(
            prepare_input(linear(prepare_input(x, gu, norm=n_gg), gu), dn, activation=act), dn
        )
        exp = _reference_ffn(x, gu, dn, activation=act, norm=n_gg)
    assert any("norm_rotate_quantize" in n for n in launched), launched
    assert not any(n == "norm_kernel" for n in launched), launched
    torch.testing.assert_close(actual, ref_fused, rtol=0, atol=0)
    assert _rel_l2(actual, exp) < 2e-2

    # GPU aliasing: out overlapping norm._gate, and separate residual with out == input.
    x2 = torch.randn(16, 256, device="cuda", dtype=_BF16) * 0.3
    w2 = torch.randn(256, device="cuda", dtype=_BF16) * 0.1 + 1.0
    g2 = torch.randn(16, 256, device="cuda", dtype=_BF16) * 0.5
    r2 = torch.randn(16, 256, device="cuda", dtype=_BF16) * 0.3
    with torch.inference_mode():
        g2_buf = g2.clone()
        exp_g = ffn(x2, gu, dn, activation=act, norm=Norm.rms(w2).gated(g2), workspace_bytes=wb)
        out_g = ffn(
            x2,
            gu,
            dn,
            activation=act,
            norm=Norm.rms(w2).gated(g2_buf),
            out=g2_buf,
            workspace_bytes=wb,
        )
        assert out_g.data_ptr() == g2_buf.data_ptr()
        torch.testing.assert_close(out_g, exp_g, rtol=0, atol=0)

        x2_buf = x2.clone()
        exp_r = ffn(x2, gu, dn, activation=act, norm=Norm.rms(w2), residual=r2, workspace_bytes=wb)
        out_r = ffn(
            x2_buf,
            gu,
            dn,
            activation=act,
            norm=Norm.rms(w2),
            residual=r2,
            out=x2_buf,
            workspace_bytes=wb,
        )
        assert out_r.data_ptr() == x2_buf.data_ptr()
        torch.testing.assert_close(out_r, exp_r, rtol=0, atol=0)


@_trellis_w8a8
@pytest.mark.parametrize(
    ("gu_kind", "dn_kind"),
    [
        ("convrot_trellis", "convrot_trellis"),
        ("convrot_trellis", "convrot_int8"),
        ("dense", "convrot_int8"),
        ("convrot_int8", "dense"),
        ("dense", "dense"),
    ],
)
def test_gpu_trellis_mixed_dense_and_autocast_ffn_norm(gu_kind: str, dn_kind: str) -> None:
    torch.manual_seed(2660)
    act = Activation.gelu()
    gu, dn = _make_pair(gu_kind, dn_kind, (256, 256, 128), act=act, seed=2661)
    x = torch.randn(2, 17, 256, device="cuda", dtype=_BF16) * 0.3
    nw = torch.randn(256, device="cuda", dtype=_BF16) * 0.2 + 1.0
    nb = torch.randn(256, device="cuda", dtype=_BF16) * 0.05
    n_layer = Norm.layer(nw, nb, eps=1e-5)

    with torch.inference_mode():
        exp = _reference_ffn(x, gu, dn, activation=act, norm=n_layer)
        with capture_triton_launches() as launched:
            actual = ffn(x, gu, dn, activation=act, norm=n_layer, workspace_bytes=16 * 1024)
    assert _rel_l2(actual, exp) < 2e-2
    if gu_kind != "dense":
        assert any("norm_rotate_quantize" in n for n in launched), launched
    else:
        assert any(n == "norm_kernel" for n in launched), launched

    if gu_kind == "convrot_trellis" and dn_kind == "convrot_trellis":
        xf = torch.randn(16, 256, device="cuda", dtype=torch.float32) * 0.3
        n_fp32 = Norm.layer(nw.float(), nb.float(), eps=1e-5)
        with torch.inference_mode(), torch.autocast("cuda", dtype=_BF16), InputCastCounter(xf) as c:
            out_ac = ffn(xf, gu, dn, activation=act, norm=n_fp32)
        assert c.count == 1
        assert out_ac.dtype is _BF16
        with torch.inference_mode():
            torch.testing.assert_close(
                out_ac, ffn(xf.to(_BF16), gu, dn, activation=act, norm=n_fp32), rtol=0, atol=0
            )


@_trellis_w8a8
def test_gpu_ffn_norm_fullgraph_dynamic_compile() -> None:
    torch.manual_seed(2670)
    act = Activation.gelu()
    gu_i, dn_i = _make_pair("convrot_int8", "convrot_int8", (256, 256, 256), act=act, seed=2671)
    gu_t, dn_t = _make_pair(
        "convrot_trellis", "convrot_trellis", (256, 256, 256), act=act, seed=2673
    )
    nw = torch.randn(256, device="cuda", dtype=_BF16) * 0.2 + 1.0
    nb = torch.randn(256, device="cuda", dtype=_BF16) * 0.05
    n_layer = Norm.layer(nw, nb, eps=1e-5)

    with torch.inference_mode():
        # 1) ConvRot INT8 + LayerNorm + exact GELU + in-place residual=x, out=x in 1 frame.
        ctr = CompileCounterWithBackend("inductor")
        c_inplace = torch.compile(
            lambda inp: ffn(inp, gu_i, dn_i, activation=act, norm=n_layer, residual=inp, out=inp),
            backend=ctr,
            fullgraph=True,
            dynamic=True,
        )
        for seq in (13, 65):
            xi = torch.randn(1, seq, 256, device="cuda", dtype=_BF16) * 0.3
            exp = ffn(xi.clone(), gu_i, dn_i, activation=act, norm=n_layer, residual=xi.clone())
            out = c_inplace(xi)
            assert out.data_ptr() == xi.data_ptr()
            torch.testing.assert_close(out, exp, rtol=1e-2, atol=1e-2)
        assert ctr.frame_count == 1

        # 2) Grouped flatten_groups (Qwen3-VL main patch merger) in 1 frame.
        w_grp = torch.randn(4, 64, device="cuda", dtype=_BF16) * 0.2 + 1.0
        b_grp = torch.randn(4, 64, device="cuda", dtype=_BF16) * 0.05
        n_grp = Norm.layer(w_grp, b_grp, eps=1e-5)
        ctr_g = CompileCounterWithBackend("aot_eager")
        c_grp = torch.compile(
            lambda inp: ffn(inp, gu_i, dn_i, activation=act, norm=n_grp),
            backend=ctr_g,
            fullgraph=True,
            dynamic=True,
        )
        for n_tok in (9, 37):
            xg = torch.randn(n_tok, 4, 64, device="cuda", dtype=_BF16) * 0.3
            torch.testing.assert_close(
                c_grp(xg), ffn(xg, gu_i, dn_i, activation=act, norm=n_grp), rtol=1e-2, atol=1e-2
            )
        assert ctr_g.frame_count == 1

        # 3) AdaLN modulated norm + gated residual (DiT block) in 1 frame.
        ms = torch.randn(4, 256, device="cuda", dtype=_BF16) * 0.2
        mt = torch.randn(4, 256, device="cuda", dtype=_BF16) * 0.2
        rg = torch.randn(4, 256, device="cuda", dtype=_BF16) * 0.2
        ctr_a = CompileCounterWithBackend("aot_eager")
        c_adaln = torch.compile(
            lambda inp, idx: ffn(
                inp,
                gu_i,
                dn_i,
                activation=act,
                norm=Norm.layer().modulated(ms, mt, indices=idx),
                residual=inp,
                residual_gate=rg,
                residual_gate_indices=idx,
            ),
            backend=ctr_a,
            fullgraph=True,
            dynamic=True,
        )
        for seq in (11, 29):
            xa = torch.randn(1, seq, 256, device="cuda", dtype=_BF16) * 0.3
            idx_a = torch.randint(0, 4, (seq,), device="cuda", dtype=torch.int32)
            exp_a = ffn(
                xa,
                gu_i,
                dn_i,
                activation=act,
                norm=Norm.layer().modulated(ms, mt, indices=idx_a),
                residual=xa,
                residual_gate=rg,
                residual_gate_indices=idx_a,
            )
            torch.testing.assert_close(c_adaln(xa, idx_a), exp_a, rtol=1e-2, atol=1e-2)
        assert ctr_a.frame_count == 1

        # 4) Trellis + RMSNorm in 1 frame.
        n_rms = Norm.rms(nw, eps=1e-5)
        ctr_t = CompileCounterWithBackend("aot_eager")
        c_trellis = torch.compile(
            lambda inp: ffn(inp, gu_t, dn_t, activation=act, norm=n_rms),
            backend=ctr_t,
            fullgraph=True,
            dynamic=True,
        )
        for seq in (7, 23):
            xt = torch.randn(1, seq, 256, device="cuda", dtype=_BF16) * 0.3
            torch.testing.assert_close(
                c_trellis(xt), ffn(xt, gu_t, dn_t, activation=act, norm=n_rms), rtol=1e-2, atol=1e-2
            )
        assert ctr_t.frame_count == 1

        # 5) Per-group 2-D [G=3, D] norm + workspace_bytes in 1 frame.
        gu_d = torch.randn(64, 64, device="cuda", dtype=_BF16) * 0.1
        dn_d = torch.randn(64, 64, device="cuda", dtype=_BF16) * 0.1
        gu_pg, dn_pg = _make_pair("convrot_int8", "convrot_int8", (64, 64, 64), act=act, seed=2675)
        n_pg = Norm.rms(torch.randn(3, 64, device="cuda", dtype=_BF16) * 0.2 + 1.0, eps=1e-5)
        for w_gu, w_dn in ((gu_d, dn_d), (gu_pg, dn_pg)):
            ctr_pg = CompileCounterWithBackend("aot_eager")
            c_pg = torch.compile(
                lambda inp, _gu=w_gu, _dn=w_dn: ffn(
                    inp, _gu, _dn, activation=act, norm=n_pg, workspace_bytes=4096
                ),
                backend=ctr_pg,
                fullgraph=True,
                dynamic=True,
            )
            for batch in (10, 23):
                x_pg = torch.randn(batch, 3, 64, device="cuda", dtype=_BF16) * 0.3
                torch.testing.assert_close(
                    c_pg(x_pg),
                    ffn(x_pg, w_gu, w_dn, activation=act, norm=n_pg, workspace_bytes=4096),
                    rtol=1e-2,
                    atol=1e-2,
                )
            assert ctr_pg.frame_count == 1


@_int8_gpu
def test_gpu_ffn_norm_chunked_cudagraph_replay() -> None:
    torch.manual_seed(2680)
    act = Activation.gelu()
    gu_i, dn_i = _make_pair("convrot_int8", "convrot_int8", (256, 256, 256), act=act, seed=2681)
    nw = torch.randn(256, device="cuda", dtype=_BF16) * 0.2 + 1.0
    nb = torch.randn(256, device="cuda", dtype=_BF16) * 0.05
    n_layer = Norm.layer(nw, nb, eps=1e-5)
    s_in = torch.randn(1, 128, 256, device="cuda", dtype=_BF16) * 0.3
    s_res = torch.randn(1, 128, 256, device="cuda", dtype=_BF16) * 0.3
    wb = 32 * (256 * 2 + 256 + 4)

    with torch.inference_mode():
        ffn(
            s_in,
            gu_i,
            dn_i,
            activation=act,
            norm=n_layer,
            residual=s_res.clone(),
            out=s_res.clone(),
            workspace_bytes=wb,
        )
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            s_out = ffn(
                s_in,
                gu_i,
                dn_i,
                activation=act,
                norm=n_layer,
                residual=s_res,
                out=s_res,
                workspace_bytes=wb,
            )
        fi = torch.randn_like(s_in) * 0.3
        fr = torch.randn_like(s_res) * 0.3
        exp_g = ffn(
            fi, gu_i, dn_i, activation=act, norm=n_layer, residual=fr.clone(), workspace_bytes=wb
        )
        s_in.copy_(fi)
        s_res.copy_(fr)
        g.replay()
        torch.cuda.synchronize()
        assert s_out.data_ptr() == s_res.data_ptr()
        torch.testing.assert_close(s_out, exp_g, rtol=0, atol=0)


@_int8_gpu
def test_gpu_ffn_norm_compiled_inplace_flatten_and_unsupported_gpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compiled view-aliased flatten_groups in-place + unsupported-GPU validate-before-mutate."""
    torch.manual_seed(2685)
    act = Activation.gelu()
    gu_i, dn_i = _make_pair("convrot_int8", "convrot_int8", (256, 256, 256), act=act, seed=2686)
    gu_d = torch.randn(256, 256, device="cuda", dtype=_BF16) * 0.05
    dn_d = torch.randn(256, 256, device="cuda", dtype=_BF16) * 0.05
    w_grp = torch.randn(4, 64, device="cuda", dtype=_BF16) * 0.2 + 1.0
    b_grp = torch.randn(4, 64, device="cuda", dtype=_BF16) * 0.05
    n_grp = Norm.layer(w_grp, b_grp, eps=1e-5)

    with torch.inference_mode():
        # 1) Compiled fullgraph=True, dynamic=True with view-aliased out=x.flatten(-2).
        for w_gu, w_dn in ((gu_i, dn_i), (gu_d, dn_d)):
            ctr = CompileCounterWithBackend("aot_eager")

            def _inplace_flat(
                inp: torch.Tensor, _gu: torch.Tensor = w_gu, _dn: torch.Tensor = w_dn
            ) -> torch.Tensor:
                out_view = inp.flatten(-2)
                return ffn(
                    inp,
                    _gu,
                    _dn,
                    activation=act,
                    norm=n_grp,
                    residual=out_view,
                    out=out_view,
                )

            compiled_flat = torch.compile(_inplace_flat, backend=ctr, fullgraph=True, dynamic=True)
            for batch in (5, 13):
                xf = torch.randn(batch, 4, 64, device="cuda", dtype=_BF16) * 0.3
                exp_f = ffn(
                    xf.clone(),
                    w_gu,
                    w_dn,
                    activation=act,
                    norm=n_grp,
                    residual=xf.flatten(-2).clone(),
                )
                out_f = compiled_flat(xf)
                assert out_f.data_ptr() == xf.data_ptr()
                torch.testing.assert_close(out_f, exp_f, rtol=1e-2, atol=1e-2)
            assert ctr.frame_count == 1

    # 2) Unsupported GPU rejects dense ffn+norm BEFORE mutating out (including empty rows).
    n_1d = Norm.layer(torch.ones(256, device="cuda", dtype=_BF16))
    res_u = torch.randn(8, 256, device="cuda", dtype=_BF16)
    out_guard = torch.full_like(res_u, -7.0)
    ver_before = out_guard._version
    mock_cuda_target(monkeypatch, (7, 5))
    mock_triton_driver(monkeypatch, backend="cuda", arch=75, device_index=res_u.device.index or 0)
    _raises(
        ValueError,
        "supported CUDA or ROCm GPU",
        ffn,
        res_u,
        gu_d,
        dn_d,
        activation=act,
        norm=n_1d,
        residual=res_u,
        out=out_guard,
        workspace_bytes=512,
    )
    assert out_guard._version == ver_before
    assert torch.all(out_guard == -7.0)
    _raises(
        ValueError,
        "supported CUDA or ROCm GPU",
        ffn,
        torch.empty(0, 256, device="cuda", dtype=_BF16),
        gu_d,
        dn_d,
        activation=act,
        norm=n_1d,
    )


@_int8_gpu
def test_gpu_ffn_norm_expanded_partial_adaln_shapes_and_autocast() -> None:
    """Cover stride-0 expanded/partial AdaLN, G=1 per-group, 1-D/2-D leading=(), INT8 autocast."""
    torch.manual_seed(2688)
    act = Activation.gelu()
    gu_i, dn_i = _make_pair("convrot_int8", "convrot_int8", (256, 256, 256), act=act, seed=2689)
    gu_d = torch.randn(256, 256, device="cuda", dtype=_BF16) * 0.05
    dn_d = torch.randn(256, 256, device="cuda", dtype=_BF16) * 0.05
    w_grp = torch.randn(4, 64, device="cuda", dtype=_BF16) * 0.2 + 1.0
    b_grp = torch.randn(4, 64, device="cuda", dtype=_BF16) * 0.05
    n_grp = Norm.layer(w_grp, b_grp, eps=1e-5)

    with torch.inference_mode():
        x_b = torch.randn(2, 8, 256, device="cuda", dtype=_BF16) * 0.3
        wb = 4 * (256 * 2 + 256 + 4)
        for mod_norm in (
            Norm.layer().modulated(
                (torch.randn(1, 1, 256, device="cuda", dtype=_BF16) * 0.2).expand(2, 1, 256), None
            ),
            Norm.layer().modulated(None, torch.randn(2, 1, 256, device="cuda", dtype=_BF16) * 0.2),
            Norm.layer().modulated(
                (torch.randn(1, 1, 256, device="cuda", dtype=_BF16) * 0.2).expand(2, 8, 256),
                torch.randn(1, 8, 256, device="cuda", dtype=_BF16) * 0.2,
            ),
        ):
            for w_gu, w_dn in ((gu_i, dn_i), (gu_d, dn_d)):
                actual = ffn(x_b, w_gu, w_dn, activation=act, norm=mod_norm, workspace_bytes=wb)
                exp = _reference_ffn(x_b, w_gu, w_dn, activation=act, norm=mod_norm)
                assert _rel_l2(actual, exp) < 2e-2

        # G=1 per-group 2-D norm, 1-D [H], and 2-D [G, D] (leading_shape=()) inputs.
        n_g1 = Norm.rms(torch.randn(1, 256, device="cuda", dtype=_BF16) * 0.2 + 1.0)
        x_g1 = torch.randn(4, 1, 256, device="cuda", dtype=_BF16) * 0.3
        out_g1 = ffn(x_g1, gu_i, dn_i, activation=act, norm=n_g1, workspace_bytes=wb)
        assert out_g1.shape == (4, 1, 256)
        assert _rel_l2(out_g1, _reference_ffn(x_g1, gu_i, dn_i, activation=act, norm=n_g1)) < 2e-2

        x_1d = torch.randn(256, device="cuda", dtype=_BF16) * 0.3
        n_1d = Norm.layer(torch.ones(256, device="cuda", dtype=_BF16))
        out_1d = ffn(x_1d, gu_i, dn_i, activation=act, norm=n_1d)
        assert _rel_l2(out_1d, _reference_ffn(x_1d, gu_i, dn_i, activation=act, norm=n_1d)) < 2e-2
        x_2d_grp = torch.randn(4, 64, device="cuda", dtype=_BF16) * 0.3
        out_2d_grp = ffn(x_2d_grp, gu_i, dn_i, activation=act, norm=n_grp)
        assert out_2d_grp.shape == (256,)
        exp_2d = _reference_ffn(x_2d_grp, gu_i, dn_i, activation=act, norm=n_grp)
        assert _rel_l2(out_2d_grp, exp_2d) < 2e-2

        # ConvRot INT8 autocast (FP32 input + FP32 norm) casts input once and matches BF16.
        xf32 = torch.randn(8, 256, device="cuda", dtype=torch.float32) * 0.3
        n_f32 = Norm.layer(
            torch.randn(256, device="cuda", dtype=torch.float32) * 0.2 + 1.0,
            torch.randn(256, device="cuda", dtype=torch.float32) * 0.05,
        )
        with torch.autocast("cuda", dtype=_BF16), InputCastCounter(xf32) as ctr_ac:
            out_ac = ffn(xf32, gu_i, dn_i, activation=act, norm=n_f32)
        assert ctr_ac.count == 1
        assert out_ac.dtype is _BF16
        torch.testing.assert_close(
            out_ac, ffn(xf32.to(_BF16), gu_i, dn_i, activation=act, norm=n_f32), rtol=0, atol=0
        )


@_trellis_w8a8
def test_gpu_compiled_static_generic_ffn_honors_workspace_bytes() -> None:
    """Static compiled (dynamic=False) generic FFNs honor explicit workspace_bytes budgets."""
    torch.manual_seed(2692)
    act = Activation.gelu()
    gu_d = torch.randn(128, 64, device="cuda", dtype=_BF16) * 0.1
    dn_d = torch.randn(64, 128, device="cuda", dtype=_BF16) * 0.1
    n_pg = Norm.rms(torch.randn(3, 64, device="cuda", dtype=_BF16) * 0.2 + 1.0, eps=1e-5)
    gu_t, dn_t = _make_pair(
        "convrot_trellis", "convrot_trellis", (256, 256, 256), act=act, seed=2693
    )
    n_rms = Norm.rms(torch.randn(256, device="cuda", dtype=_BF16) * 0.2 + 1.0, eps=1e-5)

    with torch.inference_mode():
        # 1) Dense + per-group 2-D norm + residual under dynamic=False chunks with workspace_bytes.
        x_d = torch.randn(10, 3, 64, device="cuda", dtype=_BF16) * 0.3
        ctr_un = CompileCounterWithBackend("aot_eager")
        c_un = torch.compile(
            lambda inp: ffn(inp, gu_d, dn_d, activation=act, norm=n_pg, residual=inp),
            backend=ctr_un,
            fullgraph=True,
            dynamic=False,
        )
        _ = c_un(x_d)

        ctr_ch = CompileCounterWithBackend("inductor")
        c_ch = torch.compile(
            lambda inp: ffn(
                inp, gu_d, dn_d, activation=act, norm=n_pg, residual=inp, workspace_bytes=4096
            ),
            backend=ctr_ch,
            fullgraph=True,
            dynamic=False,
        )
        with capture_triton_launches() as dense_launched:
            y_d = c_ch(x_d)
        exp_d = ffn(x_d, gu_d, dn_d, activation=act, norm=n_pg, residual=x_d, workspace_bytes=4096)
        torch.testing.assert_close(y_d, exp_d, rtol=1e-2, atol=1e-2)
        assert ctr_ch.frame_count == 1
        assert ctr_ch.op_count > ctr_un.op_count
        assert sum(name == "norm_kernel" for name in dense_launched) >= 2

        # 2) Trellis + RMSNorm under dynamic=False chunks with explicit workspace_bytes.
        x_t = torch.randn(24, 256, device="cuda", dtype=_BF16) * 0.3
        wb_t = 8 * (256 + 256) * 2
        ctr_t = CompileCounterWithBackend("aot_eager")
        c_t = torch.compile(
            lambda inp: ffn(inp, gu_t, dn_t, activation=act, norm=n_rms, workspace_bytes=wb_t),
            backend=ctr_t,
            fullgraph=True,
            dynamic=False,
        )
        with capture_triton_launches() as trellis_launched:
            y_t = c_t(x_t)
        exp_t = ffn(x_t, gu_t, dn_t, activation=act, norm=n_rms, workspace_bytes=wb_t)
        torch.testing.assert_close(y_t, exp_t, rtol=1e-2, atol=1e-2)
        assert ctr_t.frame_count == 1
        assert sum("norm_rotate_quantize" in name for name in trellis_launched) >= 2
