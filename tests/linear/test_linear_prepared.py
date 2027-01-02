"""Contract tests for unified prepared linear inputs and shared sibling projections."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
from typing import Any

import pytest
import torch
import triton
from _accelerators import (
    convrot_int8_w8a8_available,
    forbid_device_probes,
    forbid_triton_driver,
    mock_cuda_target,
    rdna4_available,
    sm80_plus_available,
)
from _oracles import InputCastCounter, apply_activation
from _trellis_fixtures import make_trellis_2d, make_trellis_3d
from _triton_inspection import capture_triton_launches
from torch._dynamo.testing import CompileCounterWithBackend
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.nn import functional as F  # noqa: N812

from piper_kernels._norm.reference import norm_reference
from piper_kernels._residual import ResidualAdd, build_fused_residual
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops import (
    Activation,
    Norm,
    NormGateType,
    PreparedActivation,
    ffn,
    linear,
    linear_projections,
    moe_ffn,
    norm,
    prepare_input,
)
from piper_kernels.ops._linear import dispatch as linear_dispatch
from piper_kernels.ops._linear.convrot.int8 import reference as int8_reference
from piper_kernels.weights import ConvRotInt8Tensor, ConvRotTrellisTensor, QuantizedWeight
from piper_kernels.weights.trellis import TrellisLayout

_BF16 = torch.bfloat16
_FUSED_NORM_KERNEL = "convrot_int8_norm_rotate_quantize_rows_kernel"
_gpu_skip = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm")
_trellis_skip = pytest.mark.skipif(
    not (sm80_plus_available() or rdna4_available()),
    reason="requires NVIDIA SM80+ or AMD RDNA4 for Trellis W8A8 prepared linear",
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


def _make_activation(name: str | None, *, up_first: bool = False) -> Activation | None:
    if name is None:
        return None
    if name == "swiglu":
        return Activation.swiglu(up_first=up_first)
    if name == "relu2":
        return Activation.relu2()
    if name == "gelu_tanh":
        return Activation.gelu_tanh()
    raise AssertionError(f"unexpected activation {name!r}")


def _make_int8(
    out_f: int,
    in_f: int,
    *,
    gs: int = 256,
    dtype: torch.dtype = _BF16,
    device: str | torch.device = "cuda",
    scale: float = 0.05,
    act_scale: torch.Tensor | None = None,
) -> ConvRotInt8Tensor:
    hp = torch.randn(out_f, in_f, device=device, dtype=dtype) * scale
    return ConvRotInt8Tensor.from_hp(hp, group_size=gs, act_per_tensor_scale=act_scale)


def _make_meta_int8(
    out_f: int,
    in_f: int,
    *,
    gs: int = 64,
    device: str = "meta",
    act_scale: torch.Tensor | None = None,
) -> ConvRotInt8Tensor:
    return ConvRotInt8Tensor.from_quantized(
        torch.empty(out_f, in_f, dtype=torch.int8, device=device),
        torch.empty(out_f, 1, dtype=torch.float32, device=device),
        group_size=gs,
        logical_dtype=_BF16,
        act_per_tensor_scale=act_scale,
    )


def _make_meta_trellis(
    out_f: int, in_f: int, *, bs: int = 64, gs: int = 64, device: str = "meta"
) -> ConvRotTrellisTensor:
    bpb = TrellisLayout.from_code_bits(bs, 4.0).bytes_per_block
    blocks = in_f // bs
    return ConvRotTrellisTensor.from_quantized(
        torch.empty(out_f * blocks * bpb, dtype=torch.uint8, device=device),
        torch.empty(out_f, blocks, dtype=torch.uint8, device=device),
        torch.empty(out_f, 1, dtype=torch.float32, device=device),
        torch.empty(out_f + 1, dtype=torch.int32, device=device),
        block_size=bs,
        group_size=gs,
        logical_dtype=_BF16,
    )


def _make_trellis(
    out_f: int,
    in_f: int,
    *,
    bs: int = 256,
    gs: int = 256,
    dtype: torch.dtype = _BF16,
    device: str | torch.device = "cpu",
    variable_rows: bool = False,
    seed: int = 17,
) -> ConvRotTrellisTensor:
    widths: tuple[int, ...] | None = None
    if variable_rows:
        step = max(4, bs // 16)
        lo, hi = bs // 4, 3 * bs // 4
        widths = (lo, (((lo + hi) // 2) // step) * step, hi)
    return make_trellis_2d(
        out_f,
        in_f,
        block_size=bs,
        group_size=gs,
        dtype=dtype,
        device=device,
        widths=widths,
        seed=seed,
    )


def _decode_trellis_as_int8(weight: ConvRotTrellisTensor) -> ConvRotInt8Tensor:
    return weight.transcode(ConvRotInt8Tensor)


def _record_launches[T](fn: Callable[[], T]) -> tuple[T, list[str]]:
    with capture_triton_launches() as launched:
        return fn(), launched


def _is_prep_kernel(name: str) -> bool:
    low = name.lower()
    return "unquantized" not in low and ("rotate" in low or "quantize" in low)


def _count_preps[T](fn: Callable[[], T]) -> tuple[T, int]:
    out, launched = _record_launches(fn)
    return out, sum(_is_prep_kernel(n) for n in launched)


def _raises(
    exc: type[BaseException], match: str | None, fn: Callable[..., Any], *args: Any, **kw: Any
) -> None:
    with pytest.raises(exc, match=match):
        fn(*args, **kw)


def _raises_no_mut(
    exc: type[BaseException],
    match: str,
    guarded: torch.Tensor,
    fn: Callable[..., Any],
    *args: Any,
    **kw: Any,
) -> None:
    orig, ver = guarded.clone(), guarded._version
    with pytest.raises(exc, match=match):
        fn(*args, **kw)
    assert torch.equal(guarded, orig)
    assert guarded._version == ver


def _capture_graph[T](fn: Callable[[], T]) -> tuple[torch.cuda.CUDAGraph, T]:
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = fn()
    return g, out


def _compile_1frame(
    fn: Callable[..., Any], *, backend: str = "inductor", reset: bool = True
) -> tuple[Callable[..., Any], CompileCounterWithBackend]:
    if reset:
        torch.compiler.reset()
    counter = CompileCounterWithBackend(backend)
    return torch.compile(fn, backend=counter, fullgraph=True, dynamic=True), counter


def _prep_pair(p: PreparedActivation) -> tuple[torch.Tensor, torch.Tensor]:
    assert p.scale is not None
    return p.data, p.scale


def _assert_int8_prep_ref(
    prep: PreparedActivation,
    ref_fp32: torch.Tensor,
    *,
    dtype: torch.dtype = _BF16,
    gs: int = 256,
    act_scale: torch.Tensor | None = None,
    max_q_diff: int = 1,
    rtol: float = 1e-4,
    atol: float = 1e-5,
) -> PreparedActivation:
    """Assert a ConvRot INT8 snapshot matches canonical ``int8_reference.prepare_input``."""
    ref_q, ref_s = int8_reference.prepare_input(ref_fp32, gs, act_scale)
    assert prep.format == "convrot_int8"
    assert prep.scale is not None
    assert prep.data.shape == ref_q.shape
    assert prep.scale.shape == ref_s.shape
    assert int((prep.data.to(torch.int16) - ref_q.to(torch.int16)).abs().max().item()) <= max_q_diff
    torch.testing.assert_close(prep.scale, ref_s, rtol=rtol, atol=atol)
    return PreparedActivation(
        format="convrot_int8",
        data=ref_q,
        logical_dtype=dtype,
        leading_shape=ref_fp32.shape[:-1],
        in_features=ref_fp32.shape[-1],
        scale=ref_s,
        group_size=gs,
        input_scale_source=act_scale,
    )


# ---------------------------------------------------------------------------
# CPU dense contracts, quantized/fused-norm CPU rejection, autograd & compile
# ---------------------------------------------------------------------------


def test_linear_prepared_cpu_rejects_quantized_and_fused_norm_without_mutation() -> None:
    torch.manual_seed(0)
    x = torch.randn(4, 64, dtype=_BF16)
    wd = torch.randn(32, 64, dtype=_BF16)
    wi = _make_int8(32, 64, gs=64, device="cpu", scale=1.0)
    wt = _make_trellis(16, 64, bs=64, gs=64)
    nw = torch.randn(64, dtype=_BF16)

    assert linear_projections(x, ()) == ()
    pd = prepare_input(x, wd)
    assert pd.format == "unquantized"
    assert torch.equal(linear(pd, wd), F.linear(x, wd))
    assert torch.equal(linear(x, wd), F.linear(x, wd))
    assert torch.equal(linear_projections(pd, [wd])[0], F.linear(x, wd))

    msg = r"requires? a supported CUDA or ROCm GPU"
    _raises(ValueError, msg, prepare_input, x, wi)
    _raises(ValueError, msg, prepare_input, x, wt)
    _raises(ValueError, msg, linear_projections, x, [wd, wi, wt])

    h = torch.randn_like(x)
    _raises_no_mut(
        ValueError, msg, h, prepare_input, x, wi, residual=h, norm=Norm.rms(nw, weight_offset=1.0)
    )
    _raises_no_mut(
        ValueError,
        msg,
        h,
        linear_projections,
        x,
        [wd, wi, wt],
        residual=h,
        norm=Norm.rms(nw, weight_offset=1.0),
    )
    _raises_no_mut(ValueError, msg, h, linear_projections, x, [wd, wi], residual=h)
    _raises_no_mut(ValueError, msg, h, prepare_input, x, wd, residual=h, norm=Norm.rms(nw))


@pytest.mark.parametrize(
    ("dtype", "leading_shape", "activation_fn", "up_first"),
    [
        (_BF16, (), None, False),
        (_BF16, (0,), None, False),
        (_BF16, (3,), "gelu_tanh", False),
        (_BF16, (2, 3), "swiglu", False),
        (_BF16, (2, 3), "swiglu", True),
        (torch.float16, (3,), None, False),
        (torch.float16, (2, 3), "gelu_tanh", False),
        (torch.float16, (0,), "swiglu", True),
        (torch.float32, (), "gelu_tanh", False),
        (torch.float32, (2, 3), "swiglu", False),
        (torch.float64, (3,), None, False),
        (torch.float64, (2, 3), "swiglu", True),
    ],
)
def test_dense_prepare_linear_and_projections_cpu(
    dtype: torch.dtype, leading_shape: tuple[int, ...], activation_fn: str | None, up_first: bool
) -> None:
    torch.manual_seed(11)
    k = 32
    x = torch.randn((*leading_shape, k * (2 if activation_fn == "swiglu" else 1)), dtype=dtype)
    w1, b1 = torch.randn(24, k, dtype=dtype), torch.randn(24, dtype=dtype)
    w2, w_empty = torch.randn(16, k, dtype=dtype), torch.randn(0, k, dtype=dtype)
    act = _make_activation(activation_fn, up_first=up_first)

    prep = prepare_input(x, w1, activation=act)
    assert isinstance(prep, PreparedActivation)
    assert (prep.format, prep.logical_dtype, prep.leading_shape, prep.in_features) == (
        "unquantized",
        dtype,
        leading_shape,
        k,
    )
    ref_act = apply_activation(x, activation_fn, dtype=dtype, up_first=up_first)
    o1, o2, oe = linear(prep, w1, b1), linear(prep, w2), linear(prep, w_empty)
    assert oe.shape == (*leading_shape, 0)
    assert oe.dtype is dtype
    assert torch.allclose(o1, F.linear(ref_act, w1, b1), atol=1e-3, rtol=1e-3)
    assert torch.allclose(o2, F.linear(ref_act, w2), atol=1e-3, rtol=1e-3)
    p1, p2, pe = linear_projections(x, [(w1, b1), w2, w_empty], activation=act)
    assert torch.equal(p1, o1)
    assert torch.equal(p2, o2)
    assert pe.shape == (*leading_shape, 0)


def test_dense_prepared_autograd_and_nn_parameter_compile_cpu() -> None:
    torch.manual_seed(104)
    x = torch.randn(4, 32, requires_grad=True)
    w1, b1 = torch.randn(16, 32, requires_grad=True), torch.randn(16, requires_grad=True)
    w2 = torch.randn(8, 32, requires_grad=True)
    y1, y2 = linear_projections(x, [(w1, b1), w2])
    (y1.sum() + y2.sum()).backward()
    assert all(t.grad is not None for t in (x, w1, b1, w2))

    wp, bp = torch.nn.Parameter(torch.randn(16, 32)), torch.nn.Parameter(torch.randn(16))
    xp = torch.randn(4, 32)

    @torch.compile(fullgraph=True, backend="eager")
    def fn(inp: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return linear(prepare_input(inp, w), w, b) + linear_projections(inp, [(w, b)])[0]

    torch.testing.assert_close(fn(xp, wp, bp), 2.0 * F.linear(xp, wp, bp))


# ---------------------------------------------------------------------------
# meta, FakeTensorMode, autocast single-cast & validation contracts (CPU)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("device", "act_fn"), [("meta", None), ("meta", "swiglu"), ("cpu", None), ("cuda", None)]
)
def test_meta_and_fake_tensor_prepare_and_projections_probe_free(
    monkeypatch: pytest.MonkeyPatch, device: str, act_fn: str | None
) -> None:
    k = 64
    act = _make_activation(act_fn)
    probe = forbid_device_probes(monkeypatch)
    with forbid_triton_driver() as guard, nullcontext() if device == "meta" else FakeTensorMode():
        x = torch.empty(2, 3, k * (2 if act_fn == "swiglu" else 1), dtype=_BF16, device=device)
        wd = torch.empty(16, k, dtype=_BF16, device=device)
        if device == "cpu":
            projs: list[torch.Tensor] = [wd]
            ns: tuple[int, ...] = (16,)
        else:
            wi, wt = _make_meta_int8(32, k, device=device), _make_meta_trellis(24, k, device=device)
            pt = prepare_input(x, wt, activation=act)
            assert pt.format == "convrot_int8"
            assert pt.scale is not None
            projs, ns = [wd, wi, wt], (16, 32, 24)
        outs = linear_projections(x, projs, activation=act)
    assert probe.call_count == 0
    assert guard.call_count == 0
    for out, n in zip(outs, ns, strict=True):
        assert (out.device.type, out.shape, out.dtype) == (device, (2, 3, n), _BF16)


@pytest.mark.parametrize("capability", [(8, 0), (8, 6), (8, 9), (9, 0), (12, 0)])
def test_trellis_cuda_capability_always_prepares_convrot_int8(
    monkeypatch: pytest.MonkeyPatch, capability: tuple[int, int]
) -> None:
    mock_cuda_target(monkeypatch, capability)
    with FakeTensorMode():
        x = torch.empty(4, 256, device="cuda", dtype=_BF16)
        assert (
            prepare_input(x, _make_meta_trellis(64, 256, bs=256, gs=256, device="cuda")).format
            == "convrot_int8"
        )


@pytest.mark.parametrize("mode", ["meta", "fake"])
def test_scale_alias_compatibility_on_meta_and_fake_tensor(mode: str) -> None:
    dev = "meta" if mode == "meta" else "cuda"
    with nullcontext() if mode == "meta" else FakeTensorMode():
        base = torch.empty(2, dtype=torch.float32, device=dev)
        w1 = _make_meta_int8(32, 64, device=dev, act_scale=base[0])
        w2 = _make_meta_int8(16, 64, device=dev, act_scale=base[0].view(()))
        w3 = _make_meta_int8(16, 64, device=dev, act_scale=base[1])
        prep = prepare_input(torch.empty(4, 64, dtype=_BF16, device=dev), w1)
        assert linear(prep, w2).shape == (4, 16)
        _raises(ValueError, "incompatible", linear, prep, w3)


def test_autocast_linear_projections_casts_input_once_cpu() -> None:
    torch.manual_seed(83)
    x = torch.randn(6, 64)
    w1, w2, w3, b3 = torch.randn(32, 64), torch.randn(16, 64), torch.randn(24, 64), torch.randn(24)

    with torch.autocast("cpu", dtype=_BF16), InputCastCounter(x) as ctr:
        o1, o2, o3 = linear_projections(x, [w1, w2, (w3, b3)])
    assert ctr.count == 1
    with torch.autocast("cpu", dtype=_BF16):
        assert torch.allclose(o1, F.linear(x, w1), atol=1e-3, rtol=1e-3)
        assert torch.allclose(o2, F.linear(x, w2), atol=1e-3, rtol=1e-3)
        assert torch.allclose(o3, F.linear(x, w3, b3), atol=1e-3, rtol=1e-3)

    wi = _make_int8(32, 64, gs=64, device="cpu", scale=1.0)
    with torch.autocast("cpu", dtype=_BF16), InputCastCounter(x) as fail_ctr:
        _raises(
            ValueError, "features", linear_projections, x, [wi, torch.randn(16, 32, dtype=_BF16)]
        )
    assert fail_ctr.count == 0


def test_prepare_and_linear_validation_and_incompatibility_cpu() -> None:
    k = 64
    x = torch.randn(4, k, dtype=_BF16)
    wd = torch.randn(16, k, dtype=_BF16)
    wi64 = _make_int8(16, k, gs=64, device="cpu", scale=1.0)
    wi16 = _make_int8(16, k, gs=16, device="cpu", scale=1.0)
    sa, sb = torch.tensor(0.05), torch.tensor(0.05)
    wisb = _make_int8(16, k, gs=64, device="cpu", scale=1.0, act_scale=sb)
    wt = _make_trellis(16, k, bs=64, gs=64)

    class _BadWeight(QuantizedWeight):
        def __new__(cls):
            return torch.Tensor._make_wrapper_subclass(
                cls, (16, k), dtype=_BF16, requires_grad=False
            )

    pd = prepare_input(x, wd)
    p_base: dict[str, Any] = {
        "format": "convrot_int8",
        "data": torch.zeros(4, k, dtype=torch.int8),
        "logical_dtype": _BF16,
        "leading_shape": (4,),
        "in_features": k,
        "scale": torch.ones(4),
        "group_size": 64,
    }
    pi64 = PreparedActivation(**p_base, input_scale_source=None)
    pisa = PreparedActivation(**p_base, input_scale_source=sa)
    moe_gu = ConvRotInt8Tensor.from_hp(torch.randn(3, 2 * k, k, dtype=_BF16) * 0.1, group_size=64)
    moe_dn = ConvRotInt8Tensor.from_hp(torch.randn(3, k, k, dtype=_BF16) * 0.1, group_size=64)
    ids, wts = torch.zeros((4, 1), dtype=torch.int64), torch.ones((4, 1), dtype=_BF16)

    _raises(TypeError, "unquantized tensor", prepare_input, wi64, wd)
    _raises(TypeError, "does not support quantized", prepare_input, x, _BadWeight())
    _raises(NotImplementedError, "transposed", prepare_input, x, wi64.T)
    _raises(ValueError, "2-D", prepare_input, x, torch.randn(2, 4, 16, k, dtype=_BF16))
    _raises(ValueError, "GPU", prepare_input, x, torch.randn(4, 16, k, dtype=_BF16))
    _raises(ValueError, "2-D", linear_projections, x, [torch.randn(4, 16, k, dtype=_BF16)])
    _raises(ValueError, "non-scalar", prepare_input, torch.tensor(1.0, dtype=_BF16), wd)
    _raises(ValueError, "non-scalar", prepare_input, torch.zeros(4, k, dtype=torch.int8), wd)
    _raises(ValueError, "features", prepare_input, torch.randn(4, k + 1, dtype=_BF16), wd)
    _raises(ValueError, "logical dtype", prepare_input, torch.randn(4, k), wi64)
    _raises(TypeError, "Activation or None", prepare_input, x, wd, activation="relu")
    _raises(TypeError, "up_first", Activation.swiglu, up_first=1)
    _raises(RuntimeError, "autograd", prepare_input, x.clone().requires_grad_(True), wi64)
    bg = torch.randn(16, requires_grad=True)
    _raises(RuntimeError, "autograd", linear_projections, x, [(wi64, bg)])
    _raises(TypeError, "sequence", linear_projections, x, wd)
    _raises(TypeError, "weight tensor or a", linear_projections, x, [(wd, None, None)])
    _raises(ValueError, "bias dtype", linear_projections, x, [(wd, torch.randn(16))])
    _raises(ValueError, "bias must have shape", linear_projections, x, [(wi64, torch.randn(8))])
    _raises(ValueError, "logical dtype", linear_projections, x, [wi64, torch.randn(16, k)])
    _raises(TypeError, "PreparedActivation", linear, "bad", wd)
    _raises(TypeError, "PreparedActivation", linear, wi64, wd)
    ones_norm = Norm.rms(torch.ones(k, dtype=_BF16))
    _raises(ValueError, "Cannot combine", linear_projections, pd, [wd], norm=ones_norm)
    for pair in (
        (pi64, wd),
        (pd, wi64),
        (pi64, wi16),
        (pisa, wi64),
        (pisa, wisb),
        (pisa, wt),
        (pd, wt),
    ):
        _raises(ValueError, "incompatible", linear, *pair)
    _raises(ValueError, "width", linear, pd, torch.randn(16, 32, dtype=_BF16))
    _raises(ValueError, "logical dtype", linear, pd, torch.randn(16, k))
    _raises(TypeError, "unquantized tensor or None", linear, pi64, wi64, wi64)
    _raises(ValueError, "activation", prepare_input, x, moe_gu, activation=Activation.swiglu())
    sw_up = Activation.swiglu(up_first=True)
    _raises(ValueError, "activation", prepare_input, x, moe_gu, activation=sw_up)
    _raises(ValueError, "requires a supported CUDA or ROCm GPU", prepare_input, x, moe_gu)
    _raises(ValueError, "PreparedActivation", moe_ffn, pisa, moe_gu, moe_dn, ids, wts)
    _raises(TypeError, None, moe_ffn, x, moe_gu, moe_dn, ids, wts, prepared_input=pisa)


def test_prepare_input_fused_and_grouped_norm_validation_meta_and_autocast_cpu() -> None:
    torch.manual_seed(751)
    k, g, hd = 64, 4, 64
    x, h = torch.randn(4, k, dtype=_BF16), torch.randn(4, k, dtype=_BF16)
    nw, wd = torch.randn(k, dtype=_BF16), torch.randn(32, k, dtype=_BF16)
    wi = ConvRotInt8Tensor.from_hp(wd, group_size=64)
    ns, nwg_grad = Norm.rms(nw), Norm.rms(nw.clone().requires_grad_(True))
    h_bcast = h[:1].expand(4, k)
    gelu, sw_up = Activation.gelu_tanh(), Activation.swiglu(up_first=True)

    _raises_no_mut(ValueError, "Cannot combine", h, prepare_input, x, wd, activation=gelu, norm=ns)
    _raises_no_mut(
        ValueError, "Cannot combine", h, prepare_input, x, wd, activation=sw_up, residual=h
    )
    _raises(ValueError, "gate_type", Norm.rms().gated, x, gate_type="relu")
    _raises_no_mut(
        ValueError, "Cannot combine", h, linear_projections, x, [wd], activation=gelu, residual=h
    )
    _raises(TypeError, r"unquantized torch\.Tensor", prepare_input, x, wd, residual=wi)
    _raises(TypeError, r"unquantized torch\.Tensor", prepare_input, x, wd, norm=Norm.rms(wi))
    _raises(
        TypeError, r"unquantized torch\.Tensor", prepare_input, x, wd, norm=Norm.rms().gated(wi)
    )
    _raises_no_mut(ValueError, "broadcast", h, prepare_input, x, wd, residual=h_bcast, norm=ns)
    _raises_no_mut(
        ValueError, "broadcast", h, linear_projections, x, [wd], residual=h_bcast, norm=ns
    )
    _raises_no_mut(RuntimeError, "autograd", h, prepare_input, x, wi, norm=nwg_grad)
    xg_req = x.clone().requires_grad_(True)
    _raises_no_mut(RuntimeError, "autograd", h, prepare_input, xg_req, wd, residual=h, norm=ns)
    _raises_no_mut(
        RuntimeError, "autograd", h, linear_projections, x, [wd], residual=h, norm=nwg_grad
    )
    empty = torch.empty(0, k, dtype=_BF16)
    _raises(ValueError, "CUDA or ROCm GPU", prepare_input, empty, wi, residual=empty, norm=ns)

    xf, hf = torch.randn(4, k), torch.randn(4, k)
    with torch.autocast("cpu", dtype=_BF16):
        _raises_no_mut(ValueError, "autocast", hf, prepare_input, xf, wd, residual=hf, norm=ns)
        _raises_no_mut(
            ValueError, "autocast", hf, linear_projections, xf, [wd], residual=hf, norm=ns
        )

    for shape, nw_s, w_in in (
        ((2, 3, k), (k,), k),
        ((0, k), (k,), k),
        ((2, g, hd), (g, hd), g * hd),
    ):
        for mode in ("meta", "fake"):
            if shape[0] == 0 and mode == "fake":
                continue
            dev = "meta" if mode == "meta" else "cuda"
            with nullcontext() if mode == "meta" else FakeTensorMode():
                n_meta = Norm.rms(torch.empty(nw_s, device=dev, dtype=_BF16), weight_offset=1.0)
                p = prepare_input(
                    torch.empty(shape, device=dev, dtype=_BF16),
                    _make_meta_int8(32, w_in, device=dev),
                    residual=torch.empty(shape, device=dev, dtype=_BF16),
                    norm=n_meta,
                )
                lead = shape[: -len(nw_s)]
                assert (p.data.device.type, p.data.shape) == (dev, (*lead, w_in))
                assert p.scale is not None
                assert p.scale.shape == lead

    xg, rg = torch.randn(2, g, hd, dtype=_BF16), torch.randn(2, g, hd, dtype=_BF16)
    nwg, w_grp = torch.randn(g, hd, dtype=_BF16), torch.randn(32, g * hd, dtype=_BF16)
    ng_spec, ng_grad = Norm.rms(nwg), Norm.rms(nwg.clone().requires_grad_(True))
    w_bad = torch.randn(32, 128, dtype=_BF16)
    _raises_no_mut(
        ValueError, "in_features", rg, prepare_input, xg, w_bad, residual=rg, norm=ng_spec
    )
    _raises_no_mut(
        ValueError, "disjoint", rg, prepare_input, xg, w_grp, residual=rg, norm=ng_spec, norm_out=rg
    )
    _raises_no_mut(
        RuntimeError, "autograd", rg, prepare_input, xg, w_grp, residual=rg, norm=ng_grad
    )


# ---------------------------------------------------------------------------
# GPU contracts: INT8 / Trellis W8A8, shared prep, mixed formats, compile, Graph
# ---------------------------------------------------------------------------


@_int8_gpu
@pytest.mark.parametrize(
    ("gs", "static_scale", "activation_fn", "up_first"),
    [
        (64, False, None, False),
        (64, False, "gelu_tanh", False),
        (64, False, "swiglu", False),
        (64, False, "swiglu", True),
        (64, True, None, False),
        (64, True, "swiglu", True),
        (16, False, "gelu_tanh", False),
        (16, True, "swiglu", False),
    ],
)
def test_convrot_int8_prepare_and_projections_gpu(
    gs: int, static_scale: bool, activation_fn: str | None, up_first: bool
) -> None:
    torch.manual_seed(13)
    dev = torch.device("cuda")
    k = 64
    width = k * (2 if activation_fn == "swiglu" else 1)
    sa = torch.tensor(0.04, device=dev) if static_scale else None
    sb = torch.tensor(0.07, device=dev) if static_scale else None
    w1 = _make_int8(32, k, gs=gs, device=dev, scale=1.0, act_scale=sa)
    w2 = _make_int8(16, k, gs=gs, device=dev, scale=1.0, act_scale=sa)
    w3 = _make_int8(16, k, gs=gs, device=dev, scale=1.0, act_scale=sb)
    b1 = torch.randn(32, device=dev)
    act = _make_activation(activation_fn, up_first=up_first)

    for shape in ((2, 3, width), (0, width)):
        x = torch.randn(shape, device=dev, dtype=_BF16)
        prep = prepare_input(x, w1, activation=act)
        assert (prep.format, prep.data.dtype, prep.group_size) == ("convrot_int8", torch.int8, gs)
        assert prep.scale is not None
        assert prep.scale.dtype is torch.float32
        assert prep.input_scale_source is sa
        o1, o2, o3 = linear_projections(x, [(w1, b1), w2, w3], activation=act)
        assert torch.equal(o1, linear(prepare_input(x, w1, activation=act), w1, b1))
        assert torch.equal(o2, linear(prepare_input(x, w2, activation=act), w2))
        assert torch.equal(o3, linear(prepare_input(x, w3, activation=act), w3))


@_trellis_w8a8
@pytest.mark.parametrize("variable_rows", [False, True])
@pytest.mark.parametrize(
    ("activation_fn", "up_first"),
    [(None, False), ("gelu_tanh", False), ("swiglu", False), ("swiglu", True)],
)
def test_convrot_trellis_prepare_and_projections_gpu(
    variable_rows: bool, activation_fn: str | None, up_first: bool
) -> None:
    torch.manual_seed(19)
    dev = torch.device("cuda")
    k = 64
    width = k * (2 if activation_fn == "swiglu" else 1)
    wt = _make_trellis(16, k, bs=64, gs=64, device=dev, variable_rows=variable_rows)
    bias = torch.randn(16, device=dev)
    x = torch.randn(3, width, device=dev, dtype=_BF16)
    act = _make_activation(activation_fn, up_first=up_first)

    prep = prepare_input(x, wt, activation=act)
    assert prep.format == "convrot_int8"
    out = linear(prep, wt, bias)
    wt_i8 = _decode_trellis_as_int8(wt)
    assert torch.equal(out, linear(prepare_input(x, wt_i8, activation=act), wt_i8, bias))

    x_empty = torch.randn(0, width, device=dev, dtype=_BF16)
    out_empty = linear(prepare_input(x_empty, wt, activation=act), wt, bias)
    assert (out_empty.shape, out_empty.dtype) == ((0, 16), _BF16)

    wi = _make_int8(16, k, gs=64, device=dev, scale=1.0)
    int8_prep = prepare_input(x, wi, activation=act)
    assert int8_prep.format == "convrot_int8"
    assert torch.equal(linear(int8_prep, wt, bias), out)


@_trellis_w8a8
@pytest.mark.parametrize(
    ("dtype", "variable_rows", "rows"),
    [
        (_BF16, True, 0),
        (_BF16, True, 1),
        (_BF16, True, 4),
        (_BF16, True, 8),
        (_BF16, True, 16),
        (_BF16, True, 64),
        (_BF16, True, 300),
        (_BF16, False, 1),
        (_BF16, False, 16),
        (torch.float16, True, 1),
        (torch.float16, False, 16),
        (torch.float32, True, 1),
        (torch.float32, False, 16),
    ],
)
def test_trellis_prepared_linear_gpu_bit_exact_and_zero_redundant_prep(
    dtype: torch.dtype, variable_rows: bool, rows: int
) -> None:
    torch.manual_seed(41)
    dev = torch.device("cuda")
    w = _make_trellis(128, 256, dtype=dtype, device=dev, variable_rows=variable_rows)
    bias = torch.randn(128, device=dev)
    x = torch.randn(rows, 256, device=dev, dtype=dtype)
    prep = prepare_input(x, w)
    assert (prep.format, prep.data.dtype, prep.input_scale_source) == (
        "convrot_int8",
        torch.int8,
        None,
    )
    assert prep.scale is not None
    assert prep.scale.dtype is torch.float32
    _ = linear(prep, w, bias)
    out, preps = _count_preps(lambda: linear(prep, w, bias))
    assert preps == 0
    assert torch.equal(out, F.linear(x, w, bias))
    assert torch.equal(out, F.linear(x, _decode_trellis_as_int8(w), bias))


@_trellis_w8a8
@pytest.mark.parametrize("bs", [32, 256])
def test_trellis_prepared_linear_gpu_3d_and_scratch_fallback(bs: int) -> None:
    torch.manual_seed(43)
    dev = torch.device("cuda")
    in_f = bs * 2
    w = _make_trellis(64, in_f, bs=bs, gs=64 if in_f % 64 == 0 else 16, device=dev)
    x = torch.randn(2, 5, in_f, device=dev, dtype=_BF16)
    prep = prepare_input(x, w)
    assert prep.format == "convrot_int8"
    out = linear(prep, w)
    assert out.shape == (2, 5, 64)
    assert torch.equal(out, F.linear(x, w))


@_trellis_w8a8
def test_linear_projections_shares_single_prep_across_trellis_int8_and_mixed_gpu() -> None:
    torch.manual_seed(47)
    dev = torch.device("cuda")
    x = torch.randn(16, 256, device=dev, dtype=_BF16)
    assert linear_projections(x, ()) == ()

    wq = _make_trellis(128, 256, device=dev, seed=1)
    wk = _make_trellis(64, 256, device=dev, seed=2)
    wv = _make_trellis(64, 256, device=dev, variable_rows=True, seed=3)
    bq = torch.randn(128, device=dev, dtype=_BF16)
    _ = linear_projections(x, [(wq, bq), wk, wv])
    (oq, ok, ov), n1 = _count_preps(lambda: linear_projections(x, [(wq, bq), wk, wv]))
    assert n1 == 1
    assert torch.equal(oq, F.linear(x, wq, bq))
    assert torch.equal(ok, F.linear(x, wk))
    assert torch.equal(ov, F.linear(x, wv))

    wi = _make_int8(128, 256, device=dev, scale=1.0)
    _ = linear_projections(x, [wq, wi])
    (ot, oi), n2 = _count_preps(lambda: linear_projections(x, [wq, wi]))
    assert n2 == 1
    assert torch.equal(ot, F.linear(x, wq))
    assert torch.equal(oi, F.linear(x, wi))

    # 7 heterogeneous projections share 4 INT8 preps: (wq+wi), wt64, (wsa1+wsa2), wsb.
    wt64 = _make_trellis(64, 256, bs=128, gs=64, device=dev, seed=4)
    sa, sb = torch.tensor(0.05, device=dev), torch.tensor(0.08, device=dev)
    wd = torch.randn(32, 256, device=dev, dtype=_BF16)
    specs = [
        wq,
        wi,
        wt64,
        _make_int8(64, 256, device=dev, scale=1.0, act_scale=sa),
        _make_int8(64, 256, device=dev, scale=1.0, act_scale=sa),
        _make_int8(64, 256, device=dev, scale=1.0, act_scale=sb),
        wd,
    ]
    _ = linear_projections(x, specs)
    outs, n3 = _count_preps(lambda: linear_projections(x, specs))
    assert n3 == 4
    for out, w in zip(outs, specs, strict=True):
        if w is wd:
            assert torch.allclose(out, F.linear(x, w), atol=1e-3, rtol=1e-3)
        else:
            assert torch.equal(out, F.linear(x, w))


@_trellis_w8a8
@pytest.mark.parametrize(
    ("act_fn", "up_first"), [("gelu_tanh", False), ("swiglu", False), ("swiglu", True)]
)
def test_activated_prepared_linear_gpu(act_fn: str, up_first: bool) -> None:
    torch.manual_seed(53)
    dev = torch.device("cuda")
    k = 256
    x = torch.randn(16, k * (2 if act_fn == "swiglu" else 1), device=dev, dtype=_BF16)
    wt = _make_trellis(128, k, device=dev)
    wt_i8, wi = _decode_trellis_as_int8(wt), _make_int8(128, k, device=dev, scale=1.0)
    wd = torch.randn(64, k, device=dev, dtype=_BF16)
    act = _make_activation(act_fn, up_first=up_first)
    ot, oi, od = linear_projections(x, [wt, wi, wd], activation=act)
    assert torch.equal(ot, linear(prepare_input(x, wt_i8, activation=act), wt_i8))
    assert torch.equal(oi, linear(prepare_input(x, wi, activation=act), wi))
    assert torch.allclose(
        od,
        F.linear(apply_activation(x, act_fn, dtype=_BF16, up_first=up_first), wd),
        atol=1e-2,
        rtol=1e-2,
    )


@_trellis_w8a8
def test_autocast_parity_and_single_cast_gpu() -> None:
    torch.manual_seed(61)
    dev = torch.device("cuda")
    x = torch.randn(8, 256, device=dev)
    wq, wk = _make_trellis(64, 256, device=dev, seed=1), _make_trellis(64, 256, device=dev, seed=2)
    wi, wd = _make_int8(64, 256, device=dev, scale=1.0), torch.randn(32, 256, device=dev)
    bt, bd = torch.randn(64, device=dev), torch.randn(32, device=dev)

    with torch.autocast("cuda", dtype=_BF16), InputCastCounter(x) as ctr:
        oq, ok, oi, od = linear_projections(x, [(wq, bt), wk, wi, (wd, bd)])
    assert ctr.count == 1
    with torch.autocast("cuda", dtype=_BF16):
        rq, rk, ri, rd = F.linear(x, wq, bt), F.linear(x, wk), F.linear(x, wi), F.linear(x, wd, bd)
    assert all(t.dtype is _BF16 for t in (oq, ok, oi, od))
    assert torch.equal(oq, rq)
    assert torch.equal(ok, rk)
    assert torch.equal(oi, ri)
    assert torch.allclose(od, rd, atol=1e-3, rtol=1e-3)


@_trellis_w8a8
@pytest.mark.parametrize("variable_rows", [False, True])
@pytest.mark.parametrize("with_bias", [False, True])
def test_opcheck_convrot_trellis_linear_raw_and_prepared_gpu(
    variable_rows: bool, with_bias: bool
) -> None:
    torch.manual_seed(67)
    dev = torch.device("cuda")
    w = _make_trellis(64, 256, device=dev, variable_rows=variable_rows)
    bias = torch.randn(64, device=dev, dtype=_BF16) if with_bias else None
    x = torch.randn(16, 256, device=dev, dtype=_BF16)
    prep = prepare_input(x, w)
    assert prep.format == "convrot_int8"
    assert prep.scale is not None
    base = (w.bitstreams, w.block_scales, w.scale, w.row_offsets, bias, w.block_size, w.group_size)
    op = torch.ops.piper_kernels.convrot_trellis_linear.default
    torch.library.opcheck(op, (x, *base))
    torch.library.opcheck(op, (prep.data, *base, prep.scale, w.dtype))


@_trellis_w8a8
def test_trellis_int8_dense_compile_and_cudagraph_gpu() -> None:
    torch.manual_seed(71)
    dev = torch.device("cuda")
    wt, wi = _make_trellis(128, 256, device=dev), _make_int8(128, 256, device=dev, scale=1.0)
    wd, bias = (
        torch.randn(64, 256, device=dev, dtype=_BF16),
        torch.randn(128, device=dev, dtype=_BF16),
    )

    compiled, ctr = _compile_1frame(
        lambda inp: linear_projections(inp, [(wt, bias), wi, wd]), reset=False
    )
    for rows in (2, 4, 16, 32, 1):
        xi = torch.randn(rows, 256, device=dev, dtype=_BF16)
        (ct, ci, cd), preps = _count_preps(lambda xi=xi: compiled(xi))
        assert preps == 1
        assert torch.equal(ct, F.linear(xi, wt, bias))
        assert torch.equal(ci, F.linear(xi, wi))
        assert torch.allclose(cd, F.linear(xi, wd), atol=1e-2, rtol=1e-2)
        if rows == 32:
            assert ctr.frame_count == 1

    sx = torch.randn(16, 256, device=dev, dtype=_BF16)
    _ = linear_projections(sx, [wt, wi, wd])
    graph, (ot, oi, od) = _capture_graph(lambda: linear_projections(sx, [wt, wi, wd]))
    for step in range(3):
        nx = torch.randn(16, 256, device=dev, dtype=_BF16) * (step + 1)
        sx.copy_(nx)
        graph.replay()
        assert torch.equal(ot, F.linear(nx, wt))
        assert torch.equal(oi, F.linear(nx, wi))
        assert torch.allclose(od, F.linear(nx, wd), atol=1e-2, rtol=1e-2)


@_gpu
def test_sm70_rejects_convrot_int8_linear_projections_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    if torch.version.hip is not None:
        pytest.skip("SM70 capability mock runs on NVIDIA CUDA builds")
    torch.manual_seed(97)
    dev = torch.device("cuda")
    w1, w2 = (
        _make_int8(64, 128, gs=64, device=dev, scale=1.0),
        _make_int8(32, 128, gs=64, device=dev, scale=1.0),
    )
    b1 = torch.randn(64, device=dev, dtype=_BF16)
    assert triton.runtime.driver.active is not None
    # Ensure Dynamo indexes real get_device_capability before SM70 patching (DTensor-safe).
    torch.compile(lambda: torch.cuda.get_device_capability(0), backend="eager")()
    mock_cuda_target(monkeypatch, (7, 0))
    xi, h = (
        torch.randn(4, 128, device=dev, dtype=_BF16),
        torch.randn(4, 128, device=dev, dtype=_BF16),
    )
    _raises_no_mut(ValueError, "unavailable", h, linear_projections, xi, [(w1, b1), w2], residual=h)

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device=None: (7, 0))
    compiled = torch.compile(
        lambda inp: linear_projections(inp, [(w1, b1), w2]),
        backend="eager",
        fullgraph=True,
        dynamic=True,
    )
    with pytest.raises((ValueError, torch._dynamo.exc.Unsupported), match="unavailable"):
        compiled(xi)


@_int8_gpu
def test_torch_compile_preserves_scale_alias_reuse_and_guards_soundness_gpu() -> None:
    torch.manual_seed(101)
    dev = torch.device("cuda")
    base = torch.tensor([0.05, 0.08], device=dev)
    w1 = _make_int8(64, 256, device=dev, scale=1.0, act_scale=base[0])
    w2 = _make_int8(64, 256, device=dev, scale=1.0, act_scale=base[0].view(()))
    w_dist = _make_int8(64, 256, device=dev, scale=1.0, act_scale=torch.tensor(0.05, device=dev))

    def reuse_fn(inp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        p = prepare_input(inp, w1)
        return linear(p, w1), linear(p, w2)

    compiled_reuse, ctr = _compile_1frame(reuse_fn, reset=False)
    for rows in (3, 8, 16):
        xi = torch.randn(rows, 256, device=dev, dtype=_BF16)
        (y1, y2), preps = _count_preps(lambda xi=xi: compiled_reuse(xi))
        assert preps == 1
        assert torch.equal(y1, F.linear(xi, w1))
        assert torch.equal(y2, F.linear(xi, w2))
    assert ctr.frame_count == 1

    proj_fn = torch.compile(
        lambda inp: linear_projections(inp, [w1, w2]), fullgraph=True, dynamic=True
    )
    x_test = torch.randn(8, 256, device=dev, dtype=_BF16)
    _ = proj_fn(x_test)
    (p1, p2), proj_preps = _count_preps(lambda: proj_fn(x_test))
    assert proj_preps == 1
    assert torch.equal(p1, F.linear(x_test, w1))
    assert torch.equal(p2, F.linear(x_test, w2))

    @torch.compile(fullgraph=True)
    def arg_reuse(inp: torch.Tensor, wa: ConvRotInt8Tensor, wb: ConvRotInt8Tensor) -> torch.Tensor:
        return linear(prepare_input(inp, wa), wb)

    assert torch.equal(arg_reuse(x_test, w1, w2), F.linear(x_test, w2))
    with pytest.raises((ValueError, torch._dynamo.exc.Unsupported), match="incompatible"):
        arg_reuse(x_test, w1, w_dist)


# ---------------------------------------------------------------------------
# Unified prepare_input reuse across linear, ffn, and moe_ffn (plain & fused)
# ---------------------------------------------------------------------------


def _make_moe_block(
    kind: str, *, hidden: int, inter: int, slots: int, device: torch.device
) -> tuple[ConvRotInt8Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    wr = _make_int8(slots, hidden, device=device)
    if kind == "convrot_int8":
        return (
            wr,
            _make_int8(2 * inter, hidden, device=device),
            _make_int8(hidden, inter, device=device),
            ConvRotInt8Tensor.from_hp(
                torch.randn(slots, 2 * inter, hidden, device=device, dtype=_BF16) * 0.05,
                group_size=256,
            ),
            ConvRotInt8Tensor.from_hp(
                torch.randn(slots, hidden, inter, device=device, dtype=_BF16) * 0.05, group_size=256
            ),
        )
    return (
        wr,
        _make_trellis(2 * inter, hidden, device=device, seed=31),
        _make_trellis(hidden, inter, device=device, seed=32),
        make_trellis_3d(
            slots, 2 * inter, hidden, block_size=256, group_size=256, device=device, seed=33
        ),
        make_trellis_3d(
            slots, hidden, inter, block_size=256, group_size=256, device=device, seed=34
        ),
    )


def _assert_moe_cudagraph(
    x: torch.Tensor,
    ids: torch.Tensor,
    wts: torch.Tensor,
    ws: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    nw: torch.Tensor | None = None,
) -> None:
    sgu, sdn, mgu, mdn = ws
    sx, sids, swts = x.clone(), ids.clone(), wts.clone()
    sh = None if nw is None else torch.randn_like(x)
    sout = torch.empty_like(sx)
    ns = None if nw is None else Norm.rms(nw, weight_offset=1.0)

    def _run() -> None:
        p = prepare_input(sx, mgu, residual=sh, norm=ns)
        ffn(p, sgu, sdn, out=sout)
        moe_ffn(p, mgu, mdn, sids, swts, out=sout, accumulate=True)

    graph, _ = _capture_graph(_run)
    nx = torch.randn_like(sx) * 0.25
    sx.copy_(nx)
    he = None
    if sh is not None:
        nh = torch.randn_like(sh)
        sh.copy_(nh)
        he = nh.clone()
    graph.replay()
    torch.cuda.synchronize()
    pe = prepare_input(nx, mgu, residual=he, norm=ns)
    eo = moe_ffn(pe, mgu, mdn, sids, swts, out=ffn(pe, sgu, sdn), accumulate=True)
    if sh is not None and he is not None:
        torch.testing.assert_close(sh, he, rtol=0.0, atol=0.0)
    assert torch.equal(sout, eo)


@_trellis_w8a8
@pytest.mark.parametrize("moe_kind", ["convrot_int8", "convrot_trellis"])
def test_unified_prepare_input_shared_across_linear_ffn_and_moe_gpu(moe_kind: str) -> None:
    torch.manual_seed(106)
    dev = torch.device("cuda")
    hidden, inter, slots = 256, 256, 4
    wr, sgu, sdn, mgu, mdn = _make_moe_block(
        moe_kind, hidden=hidden, inter=inter, slots=slots, device=dev
    )
    x = torch.randn(4, hidden, device=dev, dtype=_BF16) * 0.25
    ids = torch.randint(0, slots, (4, 2), device=dev, dtype=torch.int64)
    wts = torch.full((4, 2), 0.5, device=dev, dtype=_BF16)

    prep = prepare_input(x, mgu)
    assert prep.format == "convrot_int8"
    _ = (
        linear(prep, wr),
        ffn(x, sgu, sdn),
        ffn(prep, sgu, sdn),
        moe_ffn(x, mgu, mdn, ids, wts),
        moe_ffn(prep, mgu, mdn, ids, wts),
    )

    p, pn = _count_preps(lambda: prepare_input(x, mgu))
    ro, rn = _count_preps(lambda: linear(p, wr))
    es, fd = _count_preps(lambda: ffn(x, sgu, sdn))
    so, fr = _count_preps(lambda: ffn(p, sgu, sdn))
    eb, md = _count_preps(lambda: moe_ffn(x, mgu, mdn, ids, wts, out=es.clone(), accumulate=True))
    bo, mr = _count_preps(lambda: moe_ffn(p, mgu, mdn, ids, wts, out=so.clone(), accumulate=True))
    assert (pn, rn, fr, mr) == (1, 0, fd - 1, md - 1)
    assert torch.equal(ro, F.linear(x, wr))
    assert torch.equal(so, es)
    assert torch.equal(bo, eb)

    @torch.compile(fullgraph=True, dynamic=True)
    def compiled_blk(
        inp: torch.Tensor, i: torch.Tensor, w: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        p_ = prepare_input(inp, mgu)
        return linear(p_, wr), (ffn(p_, sgu, sdn).float() + moe_ffn(p_, mgu, mdn, i, w).float()).to(
            inp.dtype
        )

    for rows in (3, 7):
        xi = torch.randn(rows, hidden, device=dev, dtype=_BF16) * 0.25
        ii = torch.randint(0, slots, (rows, 2), device=dev, dtype=torch.int64)
        wi = torch.full((rows, 2), 0.5, device=dev, dtype=_BF16)
        rc, yc = compiled_blk(xi, ii, wi)
        assert torch.equal(rc, F.linear(xi, wr))
        ref_y = (ffn(xi, sgu, sdn).float() + moe_ffn(xi, mgu, mdn, ii, wi).float()).to(xi.dtype)
        torch.testing.assert_close(yc, ref_y, rtol=1e-2, atol=1e-2)

    _assert_moe_cudagraph(x, ids, wts, (sgu, sdn, mgu, mdn))


@_trellis_w8a8
@pytest.mark.parametrize("moe_kind", ["convrot_int8", "convrot_trellis"])
def test_prepare_input_fused_norm_shared_moe_block_gpu(moe_kind: str) -> None:
    torch.manual_seed(741)
    dev = torch.device("cuda")
    wr, sgu, sdn, mgu, mdn = _make_moe_block(moe_kind, hidden=256, inter=256, slots=4, device=dev)
    delta = torch.randn(4, 256, device=dev, dtype=_BF16) * 0.25
    nw = torch.randn(256, device=dev, dtype=_BF16)
    ids = torch.randint(0, 4, (4, 2), device=dev, dtype=torch.int64)
    wts = torch.full((4, 2), 0.5, device=dev, dtype=_BF16)
    ns = Norm.rms(nw, weight_offset=1.0)

    with torch.inference_mode():
        pw = prepare_input(delta, mgu, residual=torch.randn_like(delta), norm=ns)
        _ = linear(pw, wr), ffn(pw, sgu, sdn), moe_ffn(pw, mgu, mdn, ids, wts)

        h = torch.randn_like(delta)
        h_ref = h.clone()
        pf, launched = _record_launches(lambda: prepare_input(delta, mgu, residual=h, norm=ns))
        assert launched == [_FUSED_NORM_KERNEL], launched
        ref_fp32 = norm_reference(delta.float(), Norm.rms(nw, weight_offset=1.0), residual=h_ref)
        torch.testing.assert_close(h, h_ref, rtol=0.0, atol=0.0)
        pr = _assert_int8_prep_ref(pf, ref_fp32)

        bf = moe_ffn(pf, mgu, mdn, ids, wts, out=ffn(pf, sgu, sdn), accumulate=True)
        br = moe_ffn(pr, mgu, mdn, ids, wts, out=ffn(pr, sgu, sdn), accumulate=True)
        torch.testing.assert_close(linear(pf, wr), linear(pr, wr), rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(bf, br, rtol=2e-2, atol=2e-2)
        _assert_moe_cudagraph(delta, ids, wts, (sgu, sdn, mgu, mdn), nw=nw)


# ---------------------------------------------------------------------------
# Fused (residual_add +) norm (+ gate) inside prepare_input & linear_projections
# ---------------------------------------------------------------------------


@_int8_gpu
@pytest.mark.parametrize("dtype", [_BF16, torch.float16, torch.float32])
@pytest.mark.parametrize(
    ("with_res", "with_w", "w_off", "gate_mode", "eps_only"),
    [
        pytest.param(False, True, 0.0, None, False, id="norm-plain"),
        pytest.param(True, True, 1.0, None, False, id="res-norm-zero-centered"),
        pytest.param(True, True, 0.0, "silu", False, id="res-norm-gated-silu"),
        pytest.param(True, True, 0.0, "sigmoid", False, id="res-norm-gated-sigmoid"),
        pytest.param(True, False, 0.0, None, True, id="res-norm-weightless"),
        pytest.param(True, False, 0.0, None, False, id="res-only"),
    ],
)
def test_prepare_input_fused_norm_and_residual_contracts(
    dtype: torch.dtype,
    with_res: bool,
    with_w: bool,
    w_off: float,
    gate_mode: NormGateType | None,
    eps_only: bool,
) -> None:
    dev = torch.device("cuda")
    torch.manual_seed(701)
    k = 256
    x = torch.randn(3, 4, k, device=dev, dtype=dtype) * 0.5
    x_orig = x.clone()
    nw = torch.randn(k, device=dev, dtype=dtype) if with_w else None
    ng = torch.randn_like(x) if gate_mode is not None else None
    gtype: NormGateType = gate_mode or "silu"
    eps = 1e-6 if eps_only else None
    off = w_off if with_w else None
    has_norm = with_w or eps_only or gate_mode is not None
    ns: Norm | None = None
    if has_norm:
        base_n = Norm.rms(nw, eps=eps, weight_offset=off)
        ns = base_n if ng is None else base_n.gated(ng, gate_type=gtype)

    wd = torch.randn(64, k, device=dev, dtype=dtype) * 0.1
    weights = (
        wd,
        ConvRotInt8Tensor.from_hp(wd, group_size=256),
        ConvRotInt8Tensor.from_hp(
            wd, group_size=256, act_per_tensor_scale=torch.tensor(0.08, device=dev)
        ),
        _make_trellis(64, k, dtype=dtype, device=dev),
    )
    tol = 1e-4 if dtype is torch.float32 else 2e-2
    with torch.inference_mode():
        for w in weights:
            res = torch.randn_like(x) if with_res else None
            res_ref = None if res is None else res.clone()
            prep = prepare_input(x, w, residual=res, norm=ns)
            fp32 = prep.format == "convrot_int8"
            ref_in = norm_reference(x.float() if fp32 else x, ns, residual=res_ref)
            if fp32:
                ref_in = ref_in.float()
            torch.testing.assert_close(x, x_orig, rtol=0.0, atol=0.0)
            if res is not None and res_ref is not None:
                torch.testing.assert_close(res, res_ref, rtol=0.0, atol=0.0)
            ref_prep = (
                _assert_int8_prep_ref(
                    prep, ref_in, dtype=dtype, gs=prep.group_size, act_scale=prep.input_scale_source
                )
                if fp32
                else prepare_input(ref_in, w)
            )
            torch.testing.assert_close(linear(prep, w), linear(ref_prep, w), rtol=tol, atol=tol)


@_int8_gpu
@pytest.mark.parametrize("width", [256, 3072, 5120, 9216])
def test_prepare_input_fused_norm_wide_and_launch_counts_gpu(width: int) -> None:
    dev = torch.device("cuda")
    torch.manual_seed(721 + width)
    w_hp = torch.randn(128, width, device=dev, dtype=_BF16) * 0.05
    w_dyn = ConvRotInt8Tensor.from_hp(w_hp, group_size=256)
    w_st = ConvRotInt8Tensor.from_hp(
        w_hp, group_size=256, act_per_tensor_scale=torch.tensor(0.06, device=dev)
    )
    nw = torch.randn(width, device=dev, dtype=_BF16)
    x = torch.randn(4, width, device=dev, dtype=_BF16) * 0.5
    ng = torch.randn_like(x)

    with torch.inference_mode():
        cases: tuple[tuple[ConvRotInt8Tensor, NormGateType], ...] = (
            (w_dyn, "silu"),
            (w_st, "sigmoid"),
        )
        for wc, gt in cases:
            ns = Norm.rms(nw, weight_offset=1.0).gated(ng, gate_type=gt)
            _ = prepare_input(x, wc, residual=torch.randn_like(x), norm=ns)
            h = torch.randn_like(x)
            h_ref = h.clone()
            prep, launched = _record_launches(
                lambda w_=wc, h_=h, n_=ns: prepare_input(x, w_, residual=h_, norm=n_)
            )
            assert launched == [_FUSED_NORM_KERNEL], launched
            ref_fp32 = norm_reference(x.float(), ns, residual=h_ref)
            torch.testing.assert_close(h, h_ref, rtol=0.0, atol=0.0)
            _assert_int8_prep_ref(prep, ref_fp32, act_scale=wc.act_per_tensor_scale)

        alias = torch.randn(3, width, device=dev, dtype=_BF16) * 0.5
        a_init, a_ref = alias.clone(), alias.clone()
        p_al, al_launched = _record_launches(
            lambda: prepare_input(
                alias, w_dyn, residual=alias, norm=Norm.rms(nw, weight_offset=1.0)
            )
        )
        assert len(al_launched) == 1
        ref_al = norm_reference(a_init.float(), Norm.rms(nw, weight_offset=1.0), residual=a_ref)
        torch.testing.assert_close(alias, a_ref, rtol=0.0, atol=0.0)
        _assert_int8_prep_ref(p_al, ref_al)


@_int8_gpu
def test_prepare_input_fused_norm_views_and_dense_autograd_gpu() -> None:
    dev = torch.device("cuda")
    torch.manual_seed(725)
    w256, nw = _make_int8(64, 256, device=dev), torch.randn(256, device=dev, dtype=_BF16)
    ns = Norm.rms(nw)

    with torch.inference_mode():
        # 1-D input and 2-D-viewable packed 3-D slice both hit the single fused kernel.
        bx, bh = (
            torch.randn(2, 3, 512, device=dev, dtype=_BF16),
            torch.randn(2, 3, 512, device=dev, dtype=_BF16),
        )
        pairs = (
            (torch.randn(256, device=dev, dtype=_BF16), torch.randn(256, device=dev, dtype=_BF16)),
            (bx[..., :256], bh[..., :256]),
        )
        for xi, hi in pairs:
            _ = prepare_input(xi, w256, residual=hi.clone(), norm=ns)
            h_ref = hi.clone()
            p, launched = _record_launches(
                lambda x_=xi, h_=hi: prepare_input(x_, w256, residual=h_, norm=ns)
            )
            assert len(launched) == 1
            ref_fp32 = norm_reference(xi.float(), ns, residual=h_ref)
            torch.testing.assert_close(hi, h_ref, rtol=0.0, atol=0.0)
            _assert_int8_prep_ref(p, ref_fp32)

        # Non-2-D-viewable strided residual falls back cleanly.
        x_nc = torch.randn(2, 2, 256, device=dev, dtype=_BF16)
        h_nc = torch.randn(2, 5, 256, device=dev, dtype=_BF16)[:, :2, :]
        h_nc_ref = h_nc.clone()
        p_nc = prepare_input(x_nc, w256, residual=h_nc, norm=ns)
        normed_nc = norm(x_nc, ns, residual=h_nc_ref)
        torch.testing.assert_close(h_nc, h_nc_ref, rtol=0.0, atol=0.0)
        torch.testing.assert_close(
            linear(p_nc, w256), linear(prepare_input(normed_nc, w256), w256), rtol=1e-2, atol=1e-2
        )

        # Non-overlapping interleaved strided view succeeds on dense prepare_input.
        ires = torch.as_strided(torch.randn(16, device=dev, dtype=_BF16), (3, 2), (2, 3))
        ires_ref = ires.clone()
        ix, inw = (
            torch.randn(3, 2, device=dev, dtype=_BF16),
            torch.randn(2, device=dev, dtype=_BF16),
        )
        pi = prepare_input(
            ix, torch.randn(4, 2, device=dev, dtype=_BF16), residual=ires, norm=Norm.rms(inw)
        )
        torch.testing.assert_close(
            pi.data, norm_reference(ix, Norm.rms(inw), residual=ires_ref), rtol=1e-2, atol=1e-2
        )
        torch.testing.assert_close(ires, ires_ref, rtol=0.0, atol=0.0)

    xg = torch.randn(3, 64, device=dev, requires_grad=True)
    nwg = torch.randn(64, device=dev, requires_grad=True)
    wg = torch.randn(16, 64, device=dev, requires_grad=True)
    linear(prepare_input(xg, wg, norm=Norm.rms(nwg, weight_offset=1.0)), wg).sum().backward()
    assert all(t.grad is not None for t in (xg, nwg, wg))


@_int8_gpu
def test_linear_projections_fused_norm_and_residual() -> None:
    dev = torch.device("cuda")
    torch.manual_seed(731)
    k = 256
    x = torch.randn(3, 4, k, device=dev, dtype=_BF16) * 0.5
    nw = torch.randn(k, device=dev, dtype=_BF16)
    ns = Norm.rms(nw, weight_offset=1.0)
    wq, wk, wv = (
        _make_int8(64, k, device=dev),
        _make_int8(32, k, device=dev),
        _make_int8(32, k, device=dev),
    )
    bk = torch.randn(32, device=dev, dtype=_BF16) * 0.05
    wd = torch.randn(48, k, device=dev, dtype=_BF16) * 0.05
    wst = _make_int8(48, k, device=dev, act_scale=torch.tensor(0.07, device=dev))

    with torch.inference_mode():
        h_hom = torch.randn_like(x)
        h_hom_ref = h_hom.clone()
        _ = linear_projections(x, [wq, (wk, bk), wv], residual=h_hom.clone(), norm=ns)
        outs_hom, launched = _record_launches(
            lambda: linear_projections(x, [wq, (wk, bk), wv], residual=h_hom, norm=ns)
        )
        assert [n for n in launched if _is_prep_kernel(n)] == [_FUSED_NORM_KERNEL], launched
        assert not any("norm_kernel" in n for n in launched)
        ref_fp32 = norm_reference(x.float(), ns, residual=h_hom_ref)
        ref_q, ref_s = int8_reference.prepare_input(ref_fp32, 256)
        rp = PreparedActivation(
            format="convrot_int8",
            data=ref_q,
            logical_dtype=_BF16,
            leading_shape=x.shape[:-1],
            in_features=k,
            scale=ref_s,
            group_size=256,
        )
        torch.testing.assert_close(h_hom, h_hom_ref, rtol=0.0, atol=0.0)
        for act_o, exp_o in zip(
            outs_hom, (linear(rp, wq), linear(rp, wk, bk), linear(rp, wv)), strict=True
        ):
            torch.testing.assert_close(act_o, exp_o, rtol=2e-2, atol=2e-2)

        h_het = torch.randn_like(x)
        h_het_ref = h_het.clone()
        outs_het = linear_projections(x, [wd, wq, wst], residual=h_het, norm=ns)
        normed_het = norm(x, ns, residual=h_het_ref)
        torch.testing.assert_close(h_het, h_het_ref, rtol=0.0, atol=0.0)
        for act_o, exp_o in zip(
            outs_het, linear_projections(normed_het, [wd, wq, wst]), strict=True
        ):
            torch.testing.assert_close(act_o, exp_o, rtol=2e-2, atol=2e-2)

        h_emp = torch.randn_like(x)
        h_emp_exp = (h_emp.float() + x.float()).to(h_emp.dtype)
        assert linear_projections(x, (), residual=h_emp, norm=ns) == ()
        torch.testing.assert_close(h_emp, h_emp_exp, rtol=0.0, atol=0.0)


@_int8_gpu
@pytest.mark.parametrize("width", [256, 5120, 9216])
def test_prepare_input_fused_norm_compile_fullgraph_dynamic_gpu(width: int) -> None:
    dev = torch.device("cuda")
    torch.manual_seed(761 + width)
    wi = _make_int8(128, width, device=dev)
    ns = Norm.rms(torch.randn(width, device=dev, dtype=_BF16), weight_offset=1.0)

    def _run(inp: torch.Tensor, res: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return _prep_pair(prepare_input(inp, wi, residual=res, norm=ns))

    compiled, ctr = _compile_1frame(_run, backend="inductor" if width != 5120 else "eager")
    with torch.no_grad():
        for shape in ((2, 3, width), (3, 5, width)):
            x = torch.randn(shape, device=dev, dtype=_BF16) * 0.5
            x_orig, h = x.clone(), torch.randn(shape, device=dev, dtype=_BF16)
            h_ref = h.clone()
            q, s = compiled(x, h)
            qr, sr = _run(x, h_ref)
            torch.testing.assert_close(x, x_orig, rtol=0.0, atol=0.0)
            torch.testing.assert_close(h, h_ref, rtol=0.0, atol=0.0)
            assert torch.equal(q, qr)
            torch.testing.assert_close(s, sr, rtol=1e-5, atol=1e-5)
    assert ctr.frame_count == 1


@_int8_gpu
def test_linear_projections_fused_norm_compile_and_noncurrent_device_gpu() -> None:
    dev = torch.device("cuda")
    torch.manual_seed(769)
    w1, w2 = _make_int8(64, 256, device=dev), _make_int8(64, 256, device=dev)
    ns = Norm.rms(torch.randn(256, device=dev, dtype=_BF16), weight_offset=1.0)
    compiled_proj, ctr = _compile_1frame(
        lambda inp, res: linear_projections(inp, [w1, w2], residual=res, norm=ns)
    )
    compiled_ro = torch.compile(
        lambda inp: prepare_input(inp, w1, norm=ns).data, fullgraph=True, dynamic=True
    )
    with torch.no_grad():
        for shape in ((2, 3, 256), (3, 4, 256)):
            x = torch.randn(shape, device=dev, dtype=_BF16) * 0.5
            x_orig, h = x.clone(), torch.randn(shape, device=dev, dtype=_BF16)
            h_ref = h.clone()
            o1, o2 = compiled_proj(x, h)
            r1, r2 = linear_projections(x, [w1, w2], residual=h_ref, norm=ns)
            torch.testing.assert_close(h, h_ref, rtol=0.0, atol=0.0)
            torch.testing.assert_close(o1, r1, rtol=1e-2, atol=1e-2)
            torch.testing.assert_close(o2, r2, rtol=1e-2, atol=1e-2)
            q_ro = compiled_ro(x)
            torch.testing.assert_close(x, x_orig, rtol=0.0, atol=0.0)
            assert torch.equal(q_ro, prepare_input(x, w1, norm=ns).data)
    assert ctr.frame_count == 1

    if torch.cuda.device_count() >= 2:
        with torch.cuda.device(0):
            dev1 = torch.device("cuda", 1)
            x1 = torch.randn(3, 256, device=dev1, dtype=_BF16)
            h1 = torch.randn_like(x1)
            h1_exp = (h1.float() + x1.float()).to(h1.dtype)
            with torch.inference_mode():
                p1 = prepare_input(
                    x1,
                    _make_int8(64, 256, device=dev1),
                    residual=h1,
                    norm=Norm.rms(torch.randn(256, device=dev1, dtype=_BF16)),
                )
            assert (torch.cuda.current_device(), p1.data.device) == (0, dev1)
            torch.testing.assert_close(h1, h1_exp, rtol=0.0, atol=0.0)


@_int8_gpu
@pytest.mark.parametrize(
    ("hidden_dim", "strided", "backend"),
    [
        pytest.param(2304, False, "inductor", id="single-pass-contig"),
        pytest.param(10240, False, "eager", id="two-pass-contig"),
        pytest.param(2304, True, "eager", id="single-pass-strided"),
        pytest.param(10240, True, "inductor", id="two-pass-strided"),
    ],
)
def test_prepare_input_norm_out_eager_and_compile_gpu(
    hidden_dim: int, strided: bool, backend: str
) -> None:
    """``prepare_input(..., norm_out=...)`` matches standalone ``norm`` in eager and compile."""
    dev = torch.device("cuda", 0)
    torch.manual_seed((97 if strided else 41) + hidden_dim)
    nw = torch.randn((hidden_dim,), dtype=_BF16, device=dev)
    wi = _make_int8(64, hidden_dim, device=dev, scale=1.0)
    ns = Norm.rms(nw, eps=1e-5, weight_offset=1.0)
    pad = int(strided)

    compiled, ctr = _compile_1frame(
        lambda inp, res, no: _prep_pair(prepare_input(inp, wi, residual=res, norm=ns, norm_out=no)),
        backend=backend,
    )
    with torch.inference_mode():
        for rows in (2, 5):
            xi = torch.randn((rows, hidden_dim + pad), dtype=_BF16, device=dev)[:, :hidden_dim]
            rb = torch.randn((rows, hidden_dim + pad), dtype=_BF16, device=dev)
            rc, re, rref = (
                rb.clone()[:, :hidden_dim],
                rb.clone()[:, :hidden_dim],
                rb[:, :hidden_dim].clone(),
            )
            noc = torch.empty((rows, hidden_dim + pad), dtype=_BF16, device=dev)[:, :hidden_dim]
            noe = torch.empty((rows, hidden_dim + pad), dtype=_BF16, device=dev)[:, :hidden_dim]

            qc, sc = compiled(xi, rc, noc)
            pe = prepare_input(xi, wi, residual=re, norm=ns, norm_out=noe)
            assert pe.scale is not None
            no_ref = norm_reference(xi, ns, residual=rref)
            assert torch.equal(re, rref)
            assert torch.equal(rc, re)
            torch.testing.assert_close(noe, no_ref, rtol=2e-2, atol=2e-2)
            assert torch.equal(noc, noe)
            assert torch.equal(qc, pe.data)
            assert torch.equal(sc, pe.scale)

            if not strided and rows == 2:
                rbp = rb[:, :hidden_dim].clone()
                bp = prepare_input(xi, wi, residual=rbp, norm=ns)
                assert bp.scale is not None
                assert torch.equal(re, rbp)
                assert torch.equal(pe.data, bp.data)
                assert torch.equal(pe.scale, bp.scale)
                assert torch.equal(linear(pe, wi), linear(bp, wi))
    assert ctr.frame_count == 1


@_int8_gpu
@pytest.mark.parametrize(
    ("has_norm", "static", "has_in_norm"),
    [
        pytest.param(True, False, False, id="norm-dyn"),
        pytest.param(True, True, False, id="norm-static"),
        pytest.param(False, False, False, id="no-norm-dyn"),
        pytest.param(False, True, False, id="no-norm-static"),
        pytest.param(True, False, True, id="sandwich-dyn"),
        pytest.param(False, True, True, id="sandwich-no-norm-static"),
    ],
)
def test_prepare_input_two_pass_strided_residual_matches_contiguous(
    has_norm: bool, static: bool, has_in_norm: bool
) -> None:
    """Two-pass strided residual updates stay coherent across Pass 1 and Pass 2 in eager/compile."""
    dev = torch.device("cuda", 0)
    hd = 10240
    torch.manual_seed(313 + int(has_norm) * 10 + int(static) * 3 + int(has_in_norm))
    wi = _make_int8(
        64, hd, device=dev, scale=1.0, act_scale=torch.tensor(0.05, device=dev) if static else None
    )
    nc = (
        Norm.rms(torch.randn(hd, dtype=_BF16, device=dev), eps=1e-5, weight_offset=1.0)
        if has_norm
        else None
    )
    inc = Norm.rms(torch.randn(hd, dtype=_BF16, device=dev), eps=1e-5) if has_in_norm else None

    def _run(
        inp: torch.Tensor, res: torch.Tensor, no: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _prep_pair(
            prepare_input(inp, wi, residual=res, input_norm=inc, norm=nc, norm_out=no)
        )

    use_ind = (has_norm, static, has_in_norm) in ((True, False, True), (False, True, False))
    compiled, ctr = _compile_1frame(_run, backend="inductor" if use_ind else "eager")
    with torch.inference_mode():
        for rows in (2, 5):
            xi = torch.randn((rows, hd + 1), dtype=_BF16, device=dev)[:, :hd]
            rb = torch.randn((rows, hd + 1), dtype=_BF16, device=dev)
            rc = rb[:, :hd].contiguous().clone()
            noc = torch.empty((rows, hd), dtype=_BF16, device=dev) if has_norm else None
            qr, sr = _run(xi.contiguous(), rc, noc)
            for fn in (_run, compiled):
                ri = rb.clone()[:, :hd]
                no = (
                    torch.empty((rows, hd + 1), dtype=_BF16, device=dev)[:, :hd]
                    if has_norm
                    else None
                )
                q, s = fn(xi, ri, no)
                assert torch.equal(ri, rc)
                if has_norm and noc is not None and no is not None:
                    assert torch.equal(no, noc)
                assert torch.equal(q, qr)
                assert torch.equal(s, sr)
    assert ctr.frame_count == 1


# ---------------------------------------------------------------------------
# Grouped norm, sub-group-size norm, lazy neg view & 2-launch GDN decode
# ---------------------------------------------------------------------------


@_int8_gpu
@pytest.mark.parametrize(
    ("m", "g", "h", "k_mult", "layout", "with_res", "static"),
    [
        pytest.param(4, 4, 2048, 4, "A", False, False, id="A-4x2048-plain"),
        pytest.param(4, 4, 2048, 4, "A", True, False, id="A-4x2048-res-dyn"),
        pytest.param(4, 4, 2048, 4, "A", True, True, id="A-4x2048-res-static"),
        pytest.param(4, 4, 2048, 4, "B", True, False, id="B-flat-4x2048-res"),
        pytest.param(4, 4, 2560, 4, "A", True, False, id="A-4x2560-res"),
        pytest.param(4, 4, 5120, 4, "A", True, False, id="A-4x5120-res-dyn"),
        pytest.param(4, 4, 5120, 4, "A", True, True, id="A-4x5120-res-static"),
        pytest.param(4, 4, 5120, 4, "B", True, False, id="B-flat-4x5120-res"),
        pytest.param(4, 4, 2048, 1, "C", True, False, id="C-pergroup-4x2048-res"),
        pytest.param(4, 4, 192, 4, "A", True, False, id="A-nondiv-4x192"),
    ],
)
def test_prepare_input_grouped_int8_gpu(
    m: int, g: int, h: int, k_mult: int, layout: str, with_res: bool, static: bool
) -> None:
    dev = torch.device("cuda", 0)
    torch.manual_seed(901 + m + h + k_mult)
    k = h * k_mult
    act_s = torch.tensor(0.05, device=dev) if static else None
    wq = _make_int8(64, k, device=dev, scale=k**-0.5, act_scale=act_s)
    nw = torch.randn(g, h, device=dev, dtype=_BF16)
    ns = Norm.rms(nw, weight_offset=1.0)

    x_in = torch.randn(m, g, h, device=dev, dtype=_BF16)
    if layout == "B":
        x_in = x_in.flatten(-2).contiguous()
    res = torch.randn_like(x_in) if with_res else None
    res_ref = None if res is None else res.clone()
    no = torch.empty_like(x_in)

    with torch.inference_mode():
        if h == 2048 and with_res and not static:
            _ = prepare_input(
                x_in, wq, residual=None if res is None else res.clone(), norm=ns, norm_out=no
            )
        prep, launched = _record_launches(
            lambda: prepare_input(x_in, wq, residual=res, norm=ns, norm_out=no)
        )
        if h == 2048 and with_res and not static:
            assert len(launched) == 1, launched
        out = linear(prep, wq)

    assert out.shape == (*prep.leading_shape, 64)
    xg = x_in.unflatten(-1, (g, h)) if layout == "B" else x_in
    rg = None if res_ref is None else (res_ref.unflatten(-1, (g, h)) if layout == "B" else res_ref)
    norm_f = norm_reference(xg.float(), Norm.rms(nw, weight_offset=1.0), residual=rg)
    if res is not None and res_ref is not None:
        torch.testing.assert_close(res, res_ref, rtol=1e-2, atol=1e-2)
    no_ref = norm_f.to(_BF16)
    torch.testing.assert_close(
        no, no_ref.flatten(-2) if layout == "B" else no_ref, rtol=1e-2, atol=1e-2
    )
    rot_in = norm_f.flatten(-2) if layout in ("A", "B") else norm_f
    p_ref = _assert_int8_prep_ref(prep, rot_in, act_scale=act_s, max_q_diff=2, rtol=1e-2, atol=1e-4)
    torch.testing.assert_close(out, linear(p_ref, wq), rtol=2e-2, atol=5e-2)


@_trellis_w8a8
def test_prepare_input_and_linear_projections_grouped_trellis_moe_dense_gpu() -> None:
    dev = torch.device("cuda", 0)
    torch.manual_seed(950)
    g, h, k = 4, 2048, 8192
    x_in, r0 = (
        torch.randn(2, g, h, device=dev, dtype=_BF16),
        torch.randn(2, g, h, device=dev, dtype=_BF16),
    )
    nw = torch.randn(g, h, device=dev, dtype=_BF16)
    ns = Norm.rms(nw, weight_offset=1.0)
    wt, wi = _make_trellis(64, k, device=dev), _make_int8(64, k, device=dev)
    wd = torch.randn(64, k, device=dev, dtype=_BF16) * 0.05

    with torch.inference_mode():
        rq = r0.clone()
        yt, yi = linear_projections(x_in, (wt, wi), residual=rq, norm=ns)
        assert (yt.shape, yi.shape) == ((2, 64), (2, 64))

        rm, rref = r0.clone(), r0.clone()
        yd, yi2 = linear_projections(x_in, (wd, wi), residual=rm, norm=ns)
        norm_bf = norm(x_in, ns, residual=rref).flatten(-2)
        torch.testing.assert_close(rm, rq, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(yd, F.linear(norm_bf, wd), rtol=2e-2, atol=2e-2)
        assert torch.equal(yi2, yi)

        re = r0.clone()
        assert linear_projections(x_in, [], residual=re, norm=ns) == ()
        torch.testing.assert_close(re, rq, rtol=1e-2, atol=1e-2)

        _, _, _, mgu, _ = _make_moe_block("convrot_int8", hidden=k, inter=256, slots=2, device=dev)
        rmoe = r0.clone()
        pm = prepare_input(x_in, mgu, residual=rmoe, norm=ns)
        assert (pm.data.shape, pm.leading_shape) == ((2, k), (2,))
        torch.testing.assert_close(rmoe, rq, rtol=1e-2, atol=1e-2)

    xg = torch.randn(2, 2, 64, device=dev, requires_grad=True)
    nwg = torch.randn(2, 64, device=dev, requires_grad=True)
    wg = torch.randn(16, 128, device=dev, requires_grad=True)
    linear(prepare_input(xg, wg, norm=Norm.rms(nwg, weight_offset=1.0)), wg).sum().backward()
    assert all(t.grad is not None for t in (xg, nwg, wg))


@_int8_gpu
@pytest.mark.parametrize(
    ("g", "h", "broadcast_gate", "backend"),
    [
        pytest.param(4, 2048, False, "inductor", id="4x2048"),
        pytest.param(4, 5120, False, "eager", id="4x5120"),
        pytest.param(32, 128, True, "inductor", id="32x128-subgs-bcast-gate"),
    ],
)
def test_prepare_input_grouped_compile_and_cudagraph_gpu(
    g: int, h: int, broadcast_gate: bool, backend: str
) -> None:
    dev = torch.device("cuda", 0)
    torch.manual_seed(960 + h)
    wq = _make_int8(64, g * h, device=dev)
    nw = (
        torch.randn(1, h, device=dev, dtype=_BF16).expand(g, h)
        if broadcast_gate
        else torch.randn(g, h, device=dev, dtype=_BF16)
    )

    def _run(
        inp: torch.Tensor, aux: torch.Tensor, no: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if broadcast_gate:
            return _prep_pair(prepare_input(inp, wq, norm=Norm.rms(nw, eps=1e-6).gated(aux)))
        return _prep_pair(
            prepare_input(inp, wq, residual=aux, norm=Norm.rms(nw, weight_offset=1.0), norm_out=no)
        )

    compiled, ctr = _compile_1frame(_run, backend=backend)
    with torch.inference_mode():
        for m in (2, 5):
            xi = torch.randn(m, g, h, device=dev, dtype=_BF16)
            ac = torch.randn_like(xi)
            ae = ac.clone()
            noc = None if broadcast_gate else torch.empty_like(xi)
            noe = None if broadcast_gate else torch.empty_like(xi)
            qc, sc = compiled(xi, ac, noc)
            qe, se = _run(xi, ae, noe)
            if not broadcast_gate and noc is not None and noe is not None:
                torch.testing.assert_close(ac, ae, rtol=1e-2, atol=1e-2)
                torch.testing.assert_close(noc, noe, rtol=1e-2, atol=1e-2)
            assert int((qc.int() - qe.int()).abs().max().item()) <= 1
            torch.testing.assert_close(sc, se, rtol=1e-4, atol=1e-4)
        assert ctr.frame_count == 1

        gm = 1 if broadcast_gate else 4
        gx, ga = (
            torch.randn(gm, g, h, device=dev, dtype=_BF16),
            torch.randn(gm, g, h, device=dev, dtype=_BF16),
        )
        gno = None if broadcast_gate else torch.empty_like(ga)
        _ = _run(gx, ga.clone(), gno)
        graph, (gq, gs) = _capture_graph(lambda: _run(gx, ga, gno))
        nx, na = torch.randn_like(gx), torch.randn_like(ga)
        na_ref, nno_ref = na.clone(), None if broadcast_gate else torch.empty_like(na)
        gx.copy_(nx)
        ga.copy_(na)
        graph.replay()
        torch.cuda.synchronize()
        eq, es = _run(nx, na_ref, nno_ref)
        if not broadcast_gate and gno is not None and nno_ref is not None:
            torch.testing.assert_close(ga, na_ref, rtol=0.0, atol=0.0)
            torch.testing.assert_close(gno, nno_ref, rtol=0.0, atol=0.0)
        assert torch.equal(gq, eq)
        torch.testing.assert_close(gs, es, rtol=0.0, atol=0.0)


@_int8_gpu
def test_prepare_input_resolves_lazy_neg_view_2d_and_3d_gpu() -> None:
    torch.manual_seed(911)
    x = torch.randn(2, 64, device="cuda", dtype=_BF16)
    neg = torch._neg_view(x)
    assert neg.is_contiguous()
    assert neg.is_neg()

    w2d = _make_int8(32, 64, gs=64, scale=1.0)
    gu_d = torch.randn(2, 128, 64, device="cuda", dtype=_BF16)
    gu_i = ConvRotInt8Tensor.from_hp(gu_d, group_size=64)
    dn_i = ConvRotInt8Tensor.from_hp(
        torch.randn(2, 64, 64, device="cuda", dtype=_BF16), group_size=64
    )
    ids = torch.tensor([[0, 1], [1, 0]], device="cuda", dtype=torch.int64)
    wts = torch.tensor([[0.6, 0.4], [0.3, 0.7]], device="cuda", dtype=_BF16)

    with torch.inference_mode():
        for w in (w2d, gu_i, gu_d):
            pv, pr = prepare_input(neg, w), prepare_input(-x, w)
            assert torch.equal(pv.data, pr.data)
            if pr.scale is not None:
                assert pv.scale is not None
                assert torch.equal(pv.scale, pr.scale)
        out_ref = moe_ffn(-x, gu_i, dn_i, ids, wts)
        assert torch.equal(moe_ffn(prepare_input(neg, gu_i), gu_i, dn_i, ids, wts), out_ref)
        compiled = torch.compile(
            lambda inp: moe_ffn(prepare_input(torch._neg_view(inp), gu_i), gu_i, dn_i, ids, wts),
            fullgraph=True,
            dynamic=True,
        )
        assert torch.equal(compiled(x), out_ref)


@_int8_gpu
@pytest.mark.parametrize(
    ("g", "h", "gs", "bcast_w", "flat_in", "gtype"),
    [
        pytest.param(32, 128, 256, True, False, "silu", id="32x128-bcast-3d-silu"),
        pytest.param(32, 128, 256, False, True, "sigmoid", id="32x128-uniq-flat-sigmoid"),
        pytest.param(24, 128, 256, True, False, "silu", id="24x128-nonpow2-silu"),
        pytest.param(16, 64, 256, True, False, "silu", id="16x64-4heads-per-gs"),
    ],
)
def test_prepare_input_grouped_sub_group_size_fused_gpu(
    g: int, h: int, gs: int, bcast_w: bool, flat_in: bool, gtype: NormGateType
) -> None:
    dev = torch.device("cuda", 0)
    torch.manual_seed(977 + g + h)
    with torch.inference_mode():
        wq = _make_int8(32, g * h, gs=gs, device=dev)
        x3 = torch.randn(3, g, h, device=dev, dtype=_BF16)
        g3, r3 = torch.randn_like(x3), torch.randn_like(x3)
        nw = (
            torch.randn(1, h, device=dev, dtype=_BF16).expand(g, h)
            if bcast_w
            else torch.randn(g, h, device=dev, dtype=_BF16)
        )
        r_ref = r3.clone()
        norm_ref = norm(
            x3,
            Norm.rms(nw, eps=1e-6, weight_offset=0.25).gated(g3, gate_type=gtype),
            residual=r_ref,
        )
        p_ref = prepare_input(norm_ref.flatten(-2), wq)

        xi, gi = (x3.flatten(-2), g3.flatten(-2)) if flat_in else (x3, g3)
        ri = (r3.flatten(-2) if flat_in else r3).clone()
        no = torch.empty_like(xi)
        ns = Norm.rms(nw, eps=1e-6, weight_offset=0.25).gated(gi, gate_type=gtype)
        pf, launched = _record_launches(
            lambda: prepare_input(xi, wq, residual=ri, norm=ns, norm_out=no)
        )
        assert launched == [_FUSED_NORM_KERNEL], launched
        assert pf.scale is not None
        assert p_ref.scale is not None
        assert int((pf.data.int() - p_ref.data.int()).abs().max().item()) <= 1
        torch.testing.assert_close(pf.scale, p_ref.scale, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(ri.view_as(r_ref), r_ref, rtol=0.0, atol=0.0)
        torch.testing.assert_close(no.view_as(norm_ref), norm_ref, rtol=1e-2, atol=1e-2)


@pytest.mark.gpu
@pytest.mark.skipif(not sm80_plus_available(), reason="requires NVIDIA SM80+ GPU")
def test_linear_projections_grouped_sub_group_size_trellis_two_launches_gpu() -> None:
    from torch.profiler import ProfilerActivity, profile  # noqa: PLC0415

    device = torch.device("cuda", 0)
    torch.manual_seed(979)

    allowed_aten = frozenset(
        {
            "aten::empty",
            "aten::empty_strided",
            "aten::view",
            "aten::reshape",
            "aten::expand",
            "aten::as_strided",
            "aten::slice",
            "aten::select",
            "aten::alias",
            "aten::detach",
            "aten::lift_fresh",
            "aten::is_pinned",
        }
    )

    with torch.inference_mode():
        # GDN out_proj decode shape: [1, 32, 128] -> [1, 2048] with broadcast per-head weight.
        w_trellis = ConvRotTrellisTensor.from_hp(
            torch.randn(2048, 4096, device=device, dtype=torch.bfloat16) * 0.02,
            block_size=256,
            group_size=256,
            code_bits=4,
        )
        y = torch.randn(1, 32, 128, device=device, dtype=torch.bfloat16)
        gate = torch.randn(1, 32, 128, device=device, dtype=torch.bfloat16)
        nw = torch.randn(1, 128, device=device, dtype=torch.bfloat16).expand(32, 128)

        ref_norm = norm(y, Norm.rms(nw, eps=1e-6).gated(gate)).flatten(-2)
        ref_out = linear_projections(ref_norm, [w_trellis])[0]

        # Warm up compilation before capturing exact GPU launches without CUPTI xdist races.
        # ProfilerActivity.CPU traces nested ATen calls inside custom-op bodies without CUPTI.
        _ = linear_projections(y, [w_trellis], norm=Norm.rms(nw, eps=1e-6).gated(gate))[0]
        torch.cuda.synchronize()
        with (
            profile(activities=[ProfilerActivity.CPU]) as prof,
            capture_triton_launches() as triton_kernels,
        ):
            fused_out = linear_projections(y, [w_trellis], norm=Norm.rms(nw, eps=1e-6).gated(gate))[
                0
            ]
            torch.cuda.synchronize()

        unexpected_aten = [
            evt.key
            for evt in prof.events()
            if evt.key.startswith("aten::") and evt.key not in allowed_aten
        ]
        assert not unexpected_aten, f"unexpected ATen compute/copy ops: {unexpected_aten}"
        assert triton_kernels == [
            "convrot_int8_norm_rotate_quantize_rows_kernel",
            "trellis_dp4a_w8a8_gemv_nvidia_kernel",
        ]
        torch.testing.assert_close(fused_out, ref_out, rtol=5e-2, atol=5e-2)


# ---------------------------------------------------------------------------
# RDNA4 wave32, NVIDIA warp32 & Mamba2-style norm_before_gate=False
# ---------------------------------------------------------------------------


def _assert_plain_parity_and_graph(
    dev: torch.device, cases: tuple[tuple[int, int, torch.dtype, int], ...], *, with_no: bool
) -> None:
    for width, gs, dtype, rows in cases:
        w = _make_int8(64, width, gs=gs, dtype=dtype, device=dev)
        x = torch.randn(rows, width, device=dev, dtype=dtype) * 0.5
        x[0].zero_()
        prep, launched = _record_launches(lambda x_=x, w_=w: prepare_input(x_, w_))
        assert launched == ["convrot_int8_rotate_quantize_rows_kernel"], (width, launched)
        _assert_int8_prep_ref(prep, x.float(), dtype=dtype, gs=gs)

    w2k, nw = _make_int8(64, 2048, device=dev), torch.randn(2048, device=dev, dtype=_BF16)
    gx, gr = (
        torch.randn(1, 2048, device=dev, dtype=_BF16) * 0.5,
        torch.randn(1, 2048, device=dev, dtype=_BF16),
    )
    nout = torch.empty_like(gx) if with_no else None
    _, fl = _record_launches(
        lambda: prepare_input(
            gx,
            w2k,
            residual=gr.clone(),
            norm=Norm.rms(nw),
            norm_out=torch.empty_like(gx) if with_no else None,
        )
    )
    assert fl == [_FUSED_NORM_KERNEL], fl
    graph, gp = _capture_graph(
        lambda: prepare_input(gx, w2k, residual=gr, norm=Norm.rms(nw), norm_out=nout)
    )
    nx, nr = torch.randn_like(gx), torch.randn_like(gr)
    nr_ref, no_ref = nr.clone(), torch.empty_like(gx) if with_no else None
    gx.copy_(nx)
    gr.copy_(nr)
    graph.replay()
    torch.cuda.synchronize()
    ep = prepare_input(nx, w2k, residual=nr_ref, norm=Norm.rms(nw), norm_out=no_ref)
    assert torch.equal(gr, nr_ref)
    if nout is not None and no_ref is not None:
        assert torch.equal(nout, no_ref)
    assert torch.equal(gp.data, ep.data)
    assert gp.scale is not None
    assert ep.scale is not None
    torch.testing.assert_close(gp.scale, ep.scale, rtol=0.0, atol=0.0)


@_int8_gpu
def test_rdna4_wave32_prepare_input_parity_and_cliff_dodge_gpu() -> None:
    """Verify RDNA4 wave32 ConvRot parity across group sizes, dtypes, M=256, and HIP Graph."""
    target = AcceleratorTarget.from_device(torch.device("cuda", 0))
    if not (target.is_amd_hip and target.is_supported):
        pytest.skip("requires AMD RDNA4 (gfx1200/gfx1201) GPU")
    torch.manual_seed(2026)
    with torch.inference_mode():
        _assert_plain_parity_and_graph(
            torch.device("cuda", 0),
            (
                (512, 16, _BF16, 9),
                (768, 64, torch.float16, 4),
                (2048, 256, _BF16, 256),
                (4096, 256, torch.float32, 2),
            ),
            with_no=False,
        )


@_int8_gpu
def test_nvidia_warp32_prepare_input_parity_compile_and_graph_gpu() -> None:
    """Verify NVIDIA warp32 ConvRot parity across plain, 3-chunk, GDN norm, compile & Graph."""
    target = AcceleratorTarget.from_device(torch.device("cuda", 0))
    if not (target.is_nvidia_cuda and target.is_supported):
        pytest.skip("requires supported NVIDIA GPU")
    dev = torch.device("cuda", 0)
    torch.manual_seed(2027)
    with torch.inference_mode():
        _assert_plain_parity_and_graph(
            dev,
            (
                (512, 16, _BF16, 9),
                (768, 64, torch.float16, 4),
                (2048, 256, _BF16, 1),
                (4096, 256, torch.float32, 2),
                (5376, 256, _BF16, 3),
            ),
            with_no=True,
        )
        # Grouped GDN 32x128 norm+silu.
        w4k = _make_int8(64, 4096, device=dev)
        xg = torch.randn(1, 32, 128, device=dev, dtype=_BF16) * 0.5
        nwg, gg = torch.randn(32, 128, device=dev, dtype=_BF16), torch.randn_like(xg)
        pg, lg = _record_launches(
            lambda: prepare_input(xg, w4k, norm=Norm.rms(nwg).gated(gg, gate_type="silu"))
        )
        assert lg == [_FUSED_NORM_KERNEL], lg
        _assert_int8_prep_ref(
            pg,
            norm_reference(xg.float(), Norm.rms(nwg).gated(gg, gate_type="silu")).reshape(1, 4096),
        )

        # Dynamic fullgraph torch.compile over rows=(1, 9, 32).
        w2k, nw = _make_int8(64, 2048, device=dev), torch.randn(2048, device=dev, dtype=_BF16)
        compiled = torch.compile(
            lambda inp, res, w: _prep_pair(prepare_input(inp, w2k, residual=res, norm=Norm.rms(w))),
            fullgraph=True,
            dynamic=True,
        )
        for rows in (1, 9, 32):
            cx = torch.randn(rows, 2048, device=dev, dtype=_BF16) * 0.5
            rc = torch.randn_like(cx)
            re = rc.clone()
            cq, cs = compiled(cx, rc, nw)
            eq, es = _prep_pair(prepare_input(cx, w2k, residual=re, norm=Norm.rms(nw)))
            assert torch.equal(rc, re)
            assert torch.equal(cq, eq)
            torch.testing.assert_close(cs, es, rtol=0.0, atol=0.0)


@_int8_gpu
@pytest.mark.parametrize("width", [256, 2048, 9216], ids=["d256", "d2048", "two-pass-9216"])
@pytest.mark.parametrize("gtype", ["silu", "sigmoid"])
def test_prepare_input_and_projections_norm_before_gate_false_gpu(
    width: int, gtype: NormGateType
) -> None:
    """Verify Mamba2-style ``Norm.rms(..., norm_before_gate=False)`` across fused INT8 paths."""
    dev = torch.device("cuda", 0)
    torch.manual_seed(2901 + width + int(gtype == "sigmoid"))
    wi = _make_int8(64, width, device=dev)
    nw = torch.randn(width, device=dev, dtype=_BF16) * 0.3
    x = torch.randn(3, width, device=dev, dtype=_BF16) * 0.5
    gate = torch.randn(3, width, device=dev, dtype=_BF16) * 1.5
    res = torch.randn_like(x) * 0.5
    res_ref, no = res.clone(), torch.empty_like(x)
    ns = Norm.rms(nw, eps=1e-5, weight_offset=1.0).gated(
        gate, gate_type=gtype, norm_before_gate=False
    )

    with torch.inference_mode():
        _ = prepare_input(x, wi, residual=res.clone(), norm=ns, norm_out=torch.empty_like(x))
        prep, launched = _record_launches(
            lambda: prepare_input(x, wi, residual=res, norm=ns, norm_out=no)
        )
        assert launched == [_FUSED_NORM_KERNEL], launched
        ref_fp32 = norm_reference(x.float(), ns, residual=res_ref)
        torch.testing.assert_close(res, res_ref, rtol=0.0, atol=0.0)
        torch.testing.assert_close(no, ref_fp32.to(_BF16), rtol=1e-2, atol=1e-2)
        _assert_int8_prep_ref(prep, ref_fp32)

        res_lp = res_ref.clone()
        (out_lp,) = linear_projections(x, [wi], residual=res_lp, norm=ns)
        torch.testing.assert_close(
            res_lp, (res_ref.float() + x.float()).to(x.dtype), rtol=0.0, atol=0.0
        )
        assert torch.equal(
            out_lp, linear(prepare_input(x, wi, residual=res_ref.clone(), norm=ns), wi)
        )


@_int8_gpu
def test_prepare_input_norm_before_gate_false_grouped_and_compile_gpu() -> None:
    """Verify grouped-in-row ``norm_before_gate=False`` and inside/outside ``Norm`` compile."""
    dev = torch.device("cuda", 0)
    torch.manual_seed(2950)
    g, h = 32, 128
    wq = _make_int8(64, g * h, device=dev)
    nw_b = torch.randn(1, h, device=dev, dtype=_BF16).expand(g, h)
    x3 = torch.randn(2, g, h, device=dev, dtype=_BF16) * 0.5
    g3 = torch.randn(2, g, h, device=dev, dtype=_BF16) * 1.5
    no = torch.empty_like(x3)
    ng = Norm.rms(nw_b, weight_offset=0.25).gated(g3, gate_type="silu", norm_before_gate=False)

    with torch.inference_mode():
        _ = prepare_input(x3, wq, norm=ng, norm_out=torch.empty_like(x3))
        p_grp, launched = _record_launches(lambda: prepare_input(x3, wq, norm=ng, norm_out=no))
        assert launched == [_FUSED_NORM_KERNEL], launched
        ref_f = norm_reference(x3.float(), ng)
        torch.testing.assert_close(no, ref_f.to(_BF16), rtol=1e-2, atol=1e-2)
        _assert_int8_prep_ref(p_grp, ref_f.flatten(-2))

        w256, nw256 = _make_int8(64, 256, device=dev), torch.randn(256, device=dev, dtype=_BF16)
        out_norm = Norm.rms(nw256)
        cases: tuple[
            tuple[
                Callable[..., tuple[torch.Tensor, torch.Tensor]], Callable[[int], tuple[Any, ...]]
            ],
            ...,
        ] = (
            (
                lambda inp, gt: _prep_pair(
                    prepare_input(
                        inp,
                        w256,
                        norm=Norm.rms(nw256).gated(gt, gate_type="sigmoid", norm_before_gate=False),
                    )
                ),
                lambda r: (
                    torch.randn(r, 256, device=dev, dtype=_BF16),
                    torch.randn(r, 256, device=dev, dtype=_BF16),
                ),
            ),
            (
                lambda inp, na: _prep_pair(prepare_input(inp, w256, norm=na)),
                lambda r: (torch.randn(r, 256, device=dev, dtype=_BF16), out_norm),
            ),
        )
        for fn, mk in cases:
            compiled, ctr = _compile_1frame(fn)
            for rows in (2, 5):
                args = mk(rows)
                qc, sc = compiled(*args)
                qe, se = fn(*args)
                assert torch.equal(qc, qe)
                torch.testing.assert_close(sc, se, rtol=0.0, atol=0.0)
            assert ctr.frame_count == 1


# ---------------------------------------------------------------------------
# Fused LayerNorm, Token GroupNorm, AdaLN, and AdaRMSNorm in prepare_input & linear_projections
# ---------------------------------------------------------------------------


_ADALN_PREP_MODES: tuple[str, ...] = (
    "layernorm-affine",
    "layernorm-weightless",
    "layernorm-bias-only",
    "adaln-bcast",
    "adaln-seq-leading-bcast",
    "adaln-per-token",
    "adaln-indexed-minimax",
    "adaln-affine-film",
    "adarms-indexed",
    "layernorm-sandwich",
)


def _build_layernorm_adaln_spec(
    mode: str,
    *,
    batch: int,
    seq: int,
    k: int,
    dev: torch.device,
    dtype: torch.dtype,
) -> tuple[Norm, Norm | None, bool]:
    nw = torch.randn(k, device=dev, dtype=dtype) * 0.3 + 1.0
    nb = torch.randn(k, device=dev, dtype=dtype) * 0.2
    in_norm: Norm | None = None
    with_res = True
    if mode == "layernorm-affine":
        spec = Norm.layer(nw, nb, eps=1e-5, weight_offset=0.25)
    elif mode == "layernorm-weightless":
        spec, with_res = Norm.layer(eps=1e-6), False
    elif mode == "layernorm-bias-only":
        spec = Norm.layer(None, nb, eps=1e-5)
    elif mode == "adaln-bcast":
        scale = torch.randn(batch, 1, k, device=dev, dtype=dtype) * 0.3
        shift = torch.randn(batch, 1, k, device=dev, dtype=dtype) * 0.2
        spec = Norm.layer(eps=1e-6).modulated(scale, shift)
    elif mode == "adaln-seq-leading-bcast":
        scale = torch.randn(1, seq, k, device=dev, dtype=dtype) * 0.3
        shift = torch.randn(k, device=dev, dtype=dtype) * 0.2
        spec = Norm.layer(eps=1e-6).modulated(scale, shift)
    elif mode == "adaln-per-token":
        scale = torch.randn(batch, seq, k, device=dev, dtype=dtype) * 0.3
        shift = torch.randn(batch, seq, k, device=dev, dtype=dtype) * 0.2
        spec = Norm.layer(eps=1e-6).modulated(scale, shift)
    elif mode == "adaln-indexed-minimax":
        scale = torch.randn(3, k, device=dev, dtype=dtype) * 0.3
        shift = torch.randn(3, k, device=dev, dtype=dtype) * 0.2
        indices = torch.tensor(
            [0, 0, 1, 1, -1, 2, 1, -3, 0, 2, 2, -2], device=dev, dtype=torch.int32
        )
        spec = Norm.layer(eps=1e-6).modulated(scale, shift, indices=indices, python_indexing=True)
    elif mode == "adaln-affine-film":
        scale = torch.randn(batch, 1, k, device=dev, dtype=dtype) * 0.3 + 1.0
        shift = torch.randn(batch, 1, k, device=dev, dtype=dtype) * 0.2
        spec = Norm.layer(nw, nb, eps=1e-5).modulated(scale, shift, scale_offset=0.0)
    elif mode == "adarms-indexed":
        scale = torch.randn(4, k, device=dev, dtype=dtype) * 0.3
        shift = torch.randn(4, k, device=dev, dtype=dtype) * 0.2
        indices = torch.tensor(
            [[0, 1, 2, 3, 1, 0], [3, 2, 1, 0, 2, 3]], device=dev, dtype=torch.int64
        )
        spec = Norm.rms(nw, eps=1e-5).modulated(
            scale, shift, indices=indices, python_indexing=False
        )
    else:
        assert mode == "layernorm-sandwich"
        in_norm = Norm.layer(
            torch.randn(k, device=dev, dtype=dtype) * 0.2 + 1.0,
            torch.randn(k, device=dev, dtype=dtype) * 0.1,
            eps=1e-5,
        )
        spec = Norm.layer(nw, nb, eps=1e-5)
    return spec, in_norm, with_res


@_int8_gpu
@pytest.mark.parametrize("dtype", [_BF16, torch.float16, torch.float32])
@pytest.mark.parametrize("mode", _ADALN_PREP_MODES)
def test_prepare_input_fused_layernorm_and_adaln_parity_and_single_launch_gpu(
    dtype: torch.dtype,
    mode: str,
) -> None:
    """Verify fused LayerNorm, AdaLN (broadcast/per-token/indexed), FiLM, and AdaRMSNorm."""
    dev = torch.device("cuda", 0)
    torch.manual_seed(3101 + _ADALN_PREP_MODES.index(mode) * 17)
    batch, seq, k = 2, 6, 512
    # Add large per-row DC offset so LayerNorm mean-centering is strongly exercised.
    x = torch.randn(batch, seq, k, device=dev, dtype=dtype) * 0.5 + 12.0
    res0 = torch.randn_like(x) * 0.5
    w_hp = torch.randn(64, k, device=dev, dtype=dtype) * 0.05
    w_i8 = ConvRotInt8Tensor.from_hp(w_hp, group_size=256)
    w_tr = _make_trellis(64, k, dtype=dtype, device=dev)
    spec, in_norm, with_res = _build_layernorm_adaln_spec(
        mode, batch=batch, seq=seq, k=k, dev=dev, dtype=dtype
    )

    tol = 1e-4 if dtype is torch.float32 else 2e-2
    # Quantized INT8 linear can differ by ~1e-2 when a 1e-6 FP32 norm diff flips a .5 INT8 tie.
    gemm_tol = 1e-2 if dtype is torch.float32 else 2e-2
    with torch.inference_mode():
        _ = prepare_input(
            x,
            w_i8,
            residual=res0.clone() if with_res else None,
            input_norm=in_norm,
            norm=spec,
            norm_out=torch.empty_like(x),
        )
        res_i8 = res0.clone() if with_res else None
        no_i8 = torch.empty_like(x)
        prep_i8, launches = _record_launches(
            lambda: prepare_input(
                x, w_i8, residual=res_i8, input_norm=in_norm, norm=spec, norm_out=no_i8
            )
        )
        assert launches == [_FUSED_NORM_KERNEL], (mode, launches)

        res_ref = res0.clone() if with_res else None
        ref_fp32 = norm_reference(x.float(), spec, residual=res_ref, input_norm=in_norm)
        if res_i8 is not None and res_ref is not None:
            torch.testing.assert_close(res_i8, res_ref, rtol=tol, atol=tol)
        torch.testing.assert_close(no_i8, ref_fp32.to(dtype), rtol=tol, atol=tol)
        ref_prep = _assert_int8_prep_ref(prep_i8, ref_fp32, dtype=dtype, gs=256)
        torch.testing.assert_close(
            linear(prep_i8, w_i8), linear(ref_prep, w_i8), rtol=gemm_tol, atol=gemm_tol
        )

        # Also check unquantized + Trellis shared preparation via linear_projections.
        res_lp = res0.clone() if with_res else None
        y_hp, y_tr = linear_projections(
            x, [w_hp, w_tr], residual=res_lp, input_norm=in_norm, norm=spec
        )
        torch.testing.assert_close(y_hp, F.linear(ref_fp32.to(dtype), w_hp), rtol=tol, atol=tol)
        torch.testing.assert_close(y_tr, linear(ref_prep, w_tr), rtol=gemm_tol, atol=gemm_tol)


@_int8_gpu
def test_prepare_input_grouped_layernorm_and_wide_layernorm_gpu() -> None:
    """Verify 2-D grouped LayerNorm (= token GroupNorm) and wide H > 8192 LayerNorm/AdaLN."""
    dev = torch.device("cuda", 0)
    torch.manual_seed(3201)

    with torch.inference_mode():
        # Grouped 2-D LayerNorm (G=16, H=128 -> K=2048, fused single-pass).
        g, h = 16, 128
        wq = _make_int8(64, g * h, device=dev)
        x3 = torch.randn(3, g, h, device=dev, dtype=_BF16) * 0.5 + 8.0
        nw2 = torch.randn(g, h, device=dev, dtype=_BF16) * 0.3 + 1.0
        nb2 = torch.randn(g, h, device=dev, dtype=_BF16) * 0.2
        spec_g = Norm.layer(nw2, nb2, eps=1e-5)
        no = torch.empty_like(x3)
        _ = prepare_input(x3, wq, norm=spec_g, norm_out=torch.empty_like(x3))
        pg, launches = _record_launches(lambda: prepare_input(x3, wq, norm=spec_g, norm_out=no))
        assert launches == [_FUSED_NORM_KERNEL], launches
        ref_g = norm_reference(x3.float(), spec_g)
        torch.testing.assert_close(no, ref_g.to(_BF16), rtol=2e-2, atol=2e-2)
        _assert_int8_prep_ref(pg, ref_g.flatten(-2))

        # Wide H = 9216 (> 8192 single-pass cap) with large mean offset + indexed AdaLN.
        w_wide = _make_int8(64, 9216, device=dev)
        xw = torch.randn(2, 3, 9216, device=dev, dtype=_BF16) * 0.5 + 50.0
        rw = torch.randn_like(xw) * 0.5
        rw_ref = rw.clone()
        sc = torch.randn(3, 9216, device=dev, dtype=_BF16) * 0.2
        sh = torch.randn(3, 9216, device=dev, dtype=_BF16) * 0.1
        idx = torch.tensor([0, 2, 1, 1, 0, 2], device=dev, dtype=torch.int32)
        spec_w = Norm.layer(eps=1e-6).modulated(sc, sh, indices=idx)
        pw = prepare_input(xw, w_wide, residual=rw, norm=spec_w)
        ref_w = norm_reference(xw, spec_w, residual=rw_ref)
        torch.testing.assert_close(rw, rw_ref, rtol=1e-2, atol=1e-2)
        _assert_int8_prep_ref(pw, ref_w)


@_int8_gpu
def test_prepare_input_fused_adaln_compile_fullgraph_dynamic_gpu() -> None:
    """Verify fullgraph dynamic torch.compile for broadcast & indexed AdaLN prepare_input."""
    dev = torch.device("cuda", 0)
    torch.manual_seed(3301)
    k = 1024
    wq = _make_int8(64, k, device=dev)

    with torch.inference_mode():
        # Broadcast [B, 1, H] AdaLN with dynamic B and S.
        def _bcast_fn(
            inp: torch.Tensor, res: torch.Tensor, sc: torch.Tensor, sh: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return _prep_pair(
                prepare_input(
                    inp,
                    wq,
                    residual=res,
                    norm=Norm.layer(eps=1e-6).modulated(sc, sh),
                )
            )

        compiled_bcast, ctr_bcast = _compile_1frame(_bcast_fn)
        for b, s in ((2, 4), (3, 7)):
            xi = torch.randn(b, s, k, device=dev, dtype=_BF16) + 5.0
            rc, re = torch.randn_like(xi), None
            re = rc.clone()
            sc = torch.randn(b, 1, k, device=dev, dtype=_BF16) * 0.2
            sh = torch.randn(b, 1, k, device=dev, dtype=_BF16) * 0.2
            qc, sc_out = compiled_bcast(xi, rc, sc, sh)
            qe, se_out = _bcast_fn(xi, re, sc, sh)
            assert torch.equal(rc, re)
            assert torch.equal(qc, qe)
            torch.testing.assert_close(sc_out, se_out, rtol=0.0, atol=0.0)
        assert ctr_bcast.frame_count == 1

        # Indexed [N_cond, H] MiniMax-H3 AdaLN with dynamic sequence length.
        def _idx_fn(
            inp: torch.Tensor,
            sc: torch.Tensor,
            sh: torch.Tensor,
            idx: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return _prep_pair(
                prepare_input(
                    inp,
                    wq,
                    norm=Norm.layer(eps=1e-6).modulated(sc, sh, indices=idx),
                )
            )

        compiled_idx, ctr_idx = _compile_1frame(_idx_fn)
        sc_tbl = torch.randn(3, k, device=dev, dtype=_BF16) * 0.2
        sh_tbl = torch.randn(3, k, device=dev, dtype=_BF16) * 0.2
        for s in (5, 11):
            xi = torch.randn(2, s, k, device=dev, dtype=_BF16) + 5.0
            idx = torch.randint(0, 3, (2 * s,), device=dev, dtype=torch.int32)
            qc, sc_out = compiled_idx(xi, sc_tbl, sh_tbl, idx)
            qe, se_out = _idx_fn(xi, sc_tbl, sh_tbl, idx)
            assert torch.equal(qc, qe)
            torch.testing.assert_close(sc_out, se_out, rtol=0.0, atol=0.0)
        assert ctr_idx.frame_count == 1


def _assert_prepared_residual_version_bump(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    dtype: torch.dtype,
) -> None:
    dev, n = x.device, weight.shape[0]
    buf = torch.randn(16, n, device=dev, dtype=dtype, requires_grad=True)
    loss = (buf * buf).sum()
    v0 = buf._version
    with torch.no_grad():
        prep_s = prepare_input(x[:16], weight)
        fused_s = build_fused_residual(
            target=buf.detach(), leading_shape=(16,), rows=16, out_features=n
        )
        assert fused_s is not None
        with pytest.raises(ValueError, match="Cannot specify both out and residual_add"):
            linear_dispatch.execute_validated_linear_prepared(
                prep_s, weight, bias, out=buf.detach(), residual_add=fused_s
            )
        linear_dispatch.execute_validated_linear_prepared(
            prep_s, weight, bias, residual_add=fused_s
        )
    assert buf._version > v0
    with pytest.raises(RuntimeError, match="inplace operation"):
        loss.backward()

    # Autograd-tracked tensors under grad_enabled must be rejected before mutating output.
    leaf = torch.ones(16, n, device=dev, dtype=dtype, requires_grad=True)
    before_leaf = leaf.detach().clone()
    prep_g = prepare_input(x[:16], weight)
    fused_g = build_fused_residual(target=leaf, leading_shape=(16,), rows=16, out_features=n)
    assert fused_g is not None
    with pytest.raises(RuntimeError, match="inference-only"):
        linear_dispatch.execute_validated_linear_prepared(
            prep_g, weight, bias, residual_add=fused_g
        )
    assert torch.equal(leaf.detach(), before_leaf)

    # Mutating an inference tensor outside inference_mode must fail before mutating output.
    with torch.inference_mode():
        inf_target = torch.ones(16, n, device=dev, dtype=dtype)
        fused_inf = build_fused_residual(
            target=inf_target, leading_shape=(16,), rows=16, out_features=n
        )
    assert fused_inf is not None
    before_inf = inf_target.clone()
    with pytest.raises(RuntimeError, match="InferenceMode"):
        linear_dispatch.execute_validated_linear_prepared(
            prep_g, weight, bias, residual_add=fused_inf
        )
    assert torch.equal(inf_target, before_inf)


@pytest.mark.parametrize("kind", ["int8", "trellis", "bf16", "fp16"])
@_int8_gpu
def test_execute_validated_linear_prepared_residual_add_gpu(kind: str) -> None:
    """Verify execute_validated_linear_prepared residual_add fusion, row_offset, and version."""
    if kind == "trellis" and not (sm80_plus_available() or rdna4_available()):
        pytest.skip("requires NVIDIA SM80+ or AMD RDNA4 for Trellis")
    dev = torch.device("cuda", 0)
    torch.manual_seed(3401 + len(kind))
    dtype = torch.float16 if kind == "fp16" else _BF16
    total_rows, k, n = 48, 256, 256
    x = torch.randn(total_rows, k, device=dev, dtype=dtype) * 0.4
    bias = torch.randn(n, device=dev, dtype=dtype) * 0.05
    if kind == "int8":
        weight: torch.Tensor = _make_int8(n, k, gs=64, dtype=dtype, device=dev)
        ref_w = weight.dequantize()
    elif kind == "trellis":
        weight = _make_trellis(n, k, bs=64, gs=64, dtype=dtype, device=dev)
        ref_w = weight.dequantize()
    else:
        weight = torch.randn(n, k, device=dev, dtype=dtype) * 0.05
        ref_w = weight

    base_init = torch.randn(total_rows, n, device=dev, dtype=dtype) * 0.3
    gate = torch.randn(4, n, device=dev, dtype=dtype) * 0.5
    indices = torch.arange(total_rows, device=dev, dtype=torch.int32) % 4
    expected = (
        base_init.float() + gate.index_select(0, indices).float() * F.linear(x, ref_w, bias).float()
    ).to(dtype)

    with torch.inference_mode():
        target = base_init.clone()
        res_add = ResidualAdd(base=target, gate=gate, gate_indices=indices, python_indexing=False)
        launched_all: list[str] = []
        for start in (0, 16, 32):
            stop = start + 16
            prep = prepare_input(x[start:stop], weight)
            chunk_out, launched = _record_launches(
                lambda _p=prep, _s=start: linear_dispatch.execute_validated_linear_prepared(
                    _p, weight, bias, residual_add=res_add, row_offset=_s
                )
            )
            launched_all.extend(launched)
            assert chunk_out.data_ptr() == target[start:stop].data_ptr()
        torch.cuda.synchronize()

    if kind == "int8":
        # ConvRot INT8 fuses residual directly into the GEMM epilogue without residual_add_kernel.
        assert not any(n_k == "residual_add_kernel" for n_k in launched_all), launched_all
    else:
        assert any(n_k == "residual_add_kernel" for n_k in launched_all), launched_all
    tol = 6e-2 if kind in ("int8", "trellis") else 2e-2
    torch.testing.assert_close(target, expected, rtol=tol, atol=tol)
    _assert_prepared_residual_version_bump(x, weight, bias, dtype)


def test_execute_validated_linear_prepared_residual_add_meta_and_validation() -> None:
    """Validate meta-device execution and malformed residual_add rejections."""
    xm = torch.empty(2, 8, 64, device="meta", dtype=_BF16)
    wm = _make_meta_int8(32, 64, gs=64)
    prep = prepare_input(xm, wm)
    base = torch.empty(2, 8, 32, device="meta", dtype=_BF16)
    gate = torch.empty(1, 32, device="meta", dtype=_BF16)
    idx = torch.empty(16, device="meta", dtype=torch.int32)
    res_add = ResidualAdd(base=base, gate=gate, gate_indices=idx, python_indexing=False)
    out_m = linear_dispatch.execute_validated_linear_prepared(prep, wm, None, residual_add=res_add)
    assert out_m.shape == (2, 8, 32)
    assert out_m.device.type == "meta"

    with pytest.raises(ValueError, match="row_offset"):
        linear_dispatch.execute_validated_linear_prepared(
            prep, wm, None, residual_add=res_add, row_offset=-1
        )
    with pytest.raises(ValueError, match="residual add base"):
        linear_dispatch.execute_validated_linear_prepared(
            prep, wm, None, residual_add=res_add, row_offset=1
        )

    # Zero-feature (out_features == 0) residual update must validate bounds and avoid view(-1, 0).
    w0 = torch.empty(0, 64, device="meta", dtype=_BF16)
    p0 = prepare_input(xm, w0)
    res0 = ResidualAdd(
        base=torch.empty(2, 8, 0, device="meta", dtype=_BF16),
        gate=torch.empty(1, 0, device="meta", dtype=_BF16),
        gate_indices=idx,
        python_indexing=False,
    )
    out0 = linear_dispatch.execute_validated_linear_prepared(p0, w0, None, residual_add=res0)
    assert out0.shape == (2, 8, 0)
    with pytest.raises(ValueError, match="residual add base"):
        linear_dispatch.execute_validated_linear_prepared(
            p0, w0, None, residual_add=res0, row_offset=1
        )
