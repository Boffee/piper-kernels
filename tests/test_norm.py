"""Contract, numerical, strided, and compiler tests for generalized ``Norm`` and ``norm``."""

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
from torch.nn import functional as F  # noqa: N812

from piper_kernels import _norm as norm_pkg
from piper_kernels._norm.reference import norm_reference
from piper_kernels.attention import SparseIndexerKeyCache, update_sparse_indexer_keys_
from piper_kernels.collectives._collectives.reference import all_reduce_reference
from piper_kernels.ops import (
    Norm,
    NormGateType,
    gated_delta_net,
    hc_prepare,
    linear_projections,
    norm,
    prepare_input,
)
from piper_kernels.weights import ConvRotInt8Tensor

norm_kernel = norm_pkg.norm_kernel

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


def _make_rms(
    weight: torch.Tensor | None = None,
    *,
    eps: float | None = None,
    weight_offset: float | None = None,
    gate: torch.Tensor | None = None,
    gate_type: NormGateType = "silu",
    norm_before_gate: bool = True,
) -> Norm:
    spec = Norm.rms(weight, eps=eps, weight_offset=weight_offset)
    if gate is not None:
        spec = spec.gated(gate, gate_type=gate_type, norm_before_gate=norm_before_gate)
    return spec


def _check_norm_parity(
    x: torch.Tensor,
    spec: Norm,
    *,
    residual: torch.Tensor | None = None,
    input_norm: Norm | None = None,
    expected_launch: str | None = None,
    exact_residual: bool = True,
    check_x_unchanged: bool = False,
    rtol: float | None = None,
    atol: float | None = None,
) -> torch.Tensor:
    x_ref = x.clone()
    res_ref = None if residual is None else (x_ref if residual is x else residual.clone())
    with torch.inference_mode():
        cm: Any = capture_triton_launches() if expected_launch is not None else nullcontext()
        with cm as launches:
            actual = norm(x, spec, residual=residual, input_norm=input_norm)
        if expected_launch == "exact":
            assert launches == ["norm_kernel"], launches
        elif expected_launch == "present":
            assert "norm_kernel" in launches, launches
        expected = norm_reference(x_ref, spec, residual=res_ref, input_norm=input_norm)
    default_rtol, default_atol = standard_dtype_tolerance(x.dtype)
    eff_rtol = default_rtol if rtol is None else rtol
    eff_atol = default_atol if atol is None else atol
    assert (actual.dtype, actual.device) == (x.dtype, x.device)
    if check_x_unchanged:
        torch.testing.assert_close(x, x_ref, rtol=0.0, atol=0.0)
    if residual is not None and res_ref is not None:
        r_rtol, r_atol = (0.0, 0.0) if exact_residual else (eff_rtol, eff_atol)
        torch.testing.assert_close(residual, res_ref, rtol=r_rtol, atol=r_atol)
    torch.testing.assert_close(actual, expected, rtol=eff_rtol, atol=eff_atol)
    return actual


# ---------------------------------------------------------------------------
# GPU numerical parity tests: RMSNorm, LayerNorm, Token GroupNorm, & AdaLN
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
    gtype: NormGateType = "silu" if gate_mode is None else gate_mode
    eps = 1e-6 if norm_before_gate else 1e-5
    if not norm_before_gate:
        assert gate is not None
        assert weight is not None
        x, gate, weight = x * 0.5, gate * 1.5, weight * 0.3
        res = None if res is None else res * 0.5
        res_cmp = None if res is None else res.clone()
        spec = _make_rms(
            weight,
            eps=eps,
            weight_offset=weight_offset,
            gate=gate,
            gate_type=gtype,
            norm_before_gate=False,
        )
        actual = _check_norm_parity(x, spec, residual=res, expected_launch="present")
        with torch.inference_mode():
            norm_first = norm_reference(
                x,
                _make_rms(
                    weight,
                    eps=eps,
                    weight_offset=weight_offset,
                    gate=gate,
                    gate_type=gtype,
                    norm_before_gate=True,
                ),
                residual=res_cmp,
            )
        assert (actual.float() - norm_first.float()).abs().max().item() > 0.1
        return
    spec = _make_rms(
        weight,
        eps=eps,
        weight_offset=weight_offset,
        gate=gate,
        gate_type=gtype,
        norm_before_gate=True,
    )
    _check_norm_parity(
        x,
        spec,
        residual=res,
        exact_residual=w_mode != "2d",
        check_x_unchanged=with_res and w_mode != "2d",
    )


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    ("dtype", "shape", "w_mode", "with_bias", "weight_offset", "gate_mode", "with_res"),
    [
        _p(_BF16, (2, 3, 128), "none", False, 0.0, None, False, id="bf16-h128-weightless"),
        _p(_BF16, (2, 3, 160), "1d", True, 0.0, None, False, id="bf16-h160-affine"),
        _p(_BF16, (2, 3, 256), "none", True, 0.0, None, True, id="bf16-h256-bias-only-res"),
        _p(_BF16, (2, 3, 2048), "1d", True, 1.0, "silu", True, id="bf16-h2048-offset-gated-res"),
        _p(_BF16, (2, 3, 9216), "1d", True, 0.0, None, True, id="bf16-h9216-3pass-res"),
        _p(_FP16, (2, 3, 160), "1d", True, 0.0, "sigmoid", True, id="fp16-h160-gated-res"),
        _p(_FP32, (2, 3, 192), "1d", True, 0.0, None, False, id="fp32-h192-exact-flayernorm"),
        _p(_FP32, (2, 3, 9216), "1d", True, 0.0, None, False, id="fp32-h9216-3pass-dc-offset"),
        _p(_BF16, (2, 3, 4, 256), "2d", True, 0.0, None, True, id="grp-bf16-token-groupnorm"),
        _p(_FP32, (2, 3, 2, 9216), "2d", True, 0.0, None, False, id="grp-fp32-h9216-3pass"),
    ],
)
def test_layer_norm_matches_reference_and_pytorch_flayernorm(
    device: str,
    dtype: torch.dtype,
    shape: tuple[int, ...],
    w_mode: str,
    with_bias: bool,
    weight_offset: float,
    gate_mode: NormGateType | None,
    with_res: bool,
) -> None:
    """Verify LayerNorm (1-pass, 3-pass wide with large DC offset, grouped, gated, residual)."""
    h = shape[-1]
    torch.manual_seed(1700 + h + int(with_res) * 10)
    # Large DC offset (+1000 on FP32 wide rows) has condition number ~2000 (mean FP32 ULP ~5e-4,
    # while naive E[x^2] - E[x]^2 suffers >0.1 catastrophic cancellation).
    high_dc = dtype is _FP32 and h > 8192
    dc_offset = 1000.0 if high_dc else 15.0
    x = torch.randn(shape, device=device, dtype=dtype) * 0.5 + dc_offset
    aff_shape = (shape[-2], h) if w_mode == "2d" else (h,)
    weight = None if w_mode == "none" else torch.randn(aff_shape, device=device, dtype=dtype)
    bias = torch.randn(aff_shape, device=device, dtype=dtype) if with_bias else None
    gate = torch.randn_like(x) if gate_mode is not None else None
    res = torch.randn_like(x) if with_res else None
    spec = Norm.layer(weight, bias, eps=1e-5, weight_offset=weight_offset)
    if gate is not None:
        assert gate_mode is not None
        spec = spec.gated(gate, gate_type=gate_mode)
    actual = _check_norm_parity(
        x,
        spec,
        residual=res,
        expected_launch="exact",
        exact_residual=w_mode != "2d",
        check_x_unchanged=with_res and w_mode != "2d",
        rtol=2e-3 if high_dc else None,
        atol=2e-3 if high_dc else None,
    )
    if high_dc and weight is not None and bias is not None:
        xd = x.double()
        m64 = xd.mean(dim=-1, keepdim=True)
        v64 = ((xd - m64) ** 2).mean(dim=-1, keepdim=True)
        ref64 = ((xd - m64) * torch.rsqrt(v64 + 1e-5) * weight.double() + bias.double()).float()
        torch.testing.assert_close(actual, ref64, rtol=1e-3, atol=1e-3)
    if w_mode == "1d" and weight_offset == 0.0 and gate is None and not with_res and dtype is _FP32:
        pt_ref = F.layer_norm(x, (h,), weight, bias, eps=1e-5)
        pt_tol = 1e-3 if high_dc else 1e-4
        torch.testing.assert_close(actual, pt_ref, rtol=pt_tol, atol=pt_tol)


_MOD_NORM_CASES: tuple[str, ...] = (
    "adaln-const",
    "adaln-batch-bcast",
    "adaln-seq-leading-bcast",
    "adaln-video-bcast-4d",
    "adaln-video-middle-bcast-4d",
    "adaln-per-token",
    "adaln-indexed-neg",
    "adaln-indexed-2d",
    "adaln-scale-only-film",
    "adaln-shift-only",
    "adaln-affine",
    "adarms-indexed",
    "adaln-wide-3pass",
)


def _build_modulated_case_spec(
    case: str,
    *,
    shape: tuple[int, ...],
    device: str,
    dtype: torch.dtype,
) -> Norm:
    h = shape[-1]
    bcast_shapes: dict[str, tuple[tuple[int, ...] | None, tuple[int, ...] | None]] = {
        "adaln-const": ((h,), (h,)),
        "adaln-batch-bcast": ((2, 1, h), (2, 1, h)),
        "adaln-seq-leading-bcast": ((1, 5, h), (h,)),
        "adaln-video-bcast-4d": ((2, 3, 1, h), (2, 3, 1, h)),
        "adaln-video-middle-bcast-4d": ((1, 3, 1, h), (1, 3, 1, h)),
        "adaln-per-token": (shape, shape),
        "adaln-shift-only": (None, (2, 1, h)),
    }
    if case in bcast_shapes:
        s_sh, t_sh = bcast_shapes[case]
        sc = None if s_sh is None else torch.randn(s_sh, device=device, dtype=dtype) * 0.3
        sh = None if t_sh is None else torch.randn(t_sh, device=device, dtype=dtype) * 0.2
        return Norm.layer(eps=1e-6).modulated(sc, sh)
    nw = torch.randn(h, device=device, dtype=dtype) * 0.3 + 1.0
    nb = torch.randn(h, device=device, dtype=dtype) * 0.2
    if case == "adaln-scale-only-film":
        return Norm.layer(eps=1e-5).modulated(
            torch.randn(2, 1, h, device=device, dtype=dtype) * 0.3 + 1.0,
            None,
            scale_offset=0.0,
        )
    if case == "adaln-affine":
        return Norm.layer(nw, nb, eps=1e-5).modulated(
            torch.randn(2, 1, h, device=device, dtype=dtype) * 0.3,
            torch.randn(2, 1, h, device=device, dtype=dtype) * 0.2,
        )
    if case == "adaln-indexed-neg":
        idx = torch.tensor([0, 1, -1, 2, -3, 1, 0, -2, 2, 0], device=device, dtype=torch.int32)
        return Norm.layer(eps=1e-6).modulated(
            torch.randn(3, h, device=device, dtype=dtype) * 0.3,
            torch.randn(3, h, device=device, dtype=dtype) * 0.2,
            indices=idx,
            python_indexing=True,
        )
    if case == "adaln-indexed-2d":
        idx = torch.tensor([[0, 1, 2, 0, 1], [2, 2, 1, 0, 2]], device=device, dtype=torch.int64)
        return Norm.layer(eps=1e-6).modulated(
            torch.randn(3, h, device=device, dtype=dtype) * 0.3,
            torch.randn(3, h, device=device, dtype=dtype) * 0.2,
            indices=idx,
            python_indexing=False,
        )
    idx = torch.tensor([0, 1, 0, 2, 1, 2, 0, 1, 2, 0], device=device, dtype=torch.int32)
    base = (
        Norm.rms(nw, eps=1e-5, weight_offset=0.5)
        if case == "adarms-indexed"
        else Norm.layer(nw, nb, eps=1e-5)
    )
    return base.modulated(
        torch.randn(3, h, device=device, dtype=dtype) * 0.2,
        torch.randn(3, h, device=device, dtype=dtype) * 0.1,
        indices=idx,
    )


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", [_BF16, _FP16, _FP32])
@pytest.mark.parametrize("case", _MOD_NORM_CASES)
def test_modulated_norm_adaln_and_adarms_matches_reference(
    device: str,
    dtype: torch.dtype,
    case: str,
) -> None:
    """Verify AdaLN, FiLM, AdaRMSNorm across broadcast, per-token, indexed, and wide 3-pass."""
    torch.manual_seed(1800 + _MOD_NORM_CASES.index(case) * 19)
    h = 9216 if case == "adaln-wide-3pass" else 256
    shape = (
        (2, 3, 4, h)
        if case in ("adaln-video-bcast-4d", "adaln-video-middle-bcast-4d")
        else (2, 5, h)
    )
    x = torch.randn(shape, device=device, dtype=dtype) * 0.5 + 10.0
    res = torch.randn_like(x) * 0.5
    spec = _build_modulated_case_spec(case, shape=shape, device=device, dtype=dtype)

    _check_norm_parity(
        x,
        spec,
        residual=res,
        expected_launch="exact",
        check_x_unchanged=True,
    )


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    ("dtype", "hidden_dim", "in_kind", "in_w", "in_off", "out_kind", "out_w", "out_off", "gate_m"),
    [
        _p(_BF16, 128, "rms", True, 0.0, "rms", True, 0.0, None, id="bf16-d128-rms-rms"),
        _p(_BF16, 6656, "rms", True, 1.0, "rms", True, 1.0, None, id="bf16-d6656-gemma"),
        _p(_BF16, 9216, "rms", False, 0.0, "rms", False, 0.0, None, id="bf16-d9216-wless"),
        _p(_BF16, 9216, "rms", True, 0.5, "rms", True, 1.0, "silu", id="bf16-d9216-silu"),
        _p(_BF16, 256, "layer", True, 0.0, "layer", True, 0.0, None, id="bf16-d256-layer-layer"),
        _p(_BF16, 9216, "layer", True, 0.0, "layer", True, 0.0, None, id="bf16-d9216-layer-3pass"),
        _p(_FP16, 128, "rms", False, 0.0, "rms", False, 0.0, None, id="fp16-d128-wless"),
        _p(_FP16, 6656, "rms", True, 0.5, "rms", True, 1.0, "silu", id="fp16-d6656-silu"),
        _p(_FP16, 9216, "rms", True, 1.0, "rms", True, 1.0, None, id="fp16-d9216-gemma"),
        _p(_FP32, 6656, "rms", True, 0.0, "rms", True, 0.0, None, id="fp32-d6656-plain"),
        _p(_FP32, 9216, "layer", True, 0.0, "rms", True, 1.0, "silu", id="fp32-d9216-layer-rms"),
    ],
)
def test_norm_input_norm_matches_reference(
    device: str,
    dtype: torch.dtype,
    hidden_dim: int,
    in_kind: str,
    in_w: bool,
    in_off: float,
    out_kind: str,
    out_w: bool,
    out_off: float,
    gate_m: NormGateType | None,
) -> None:
    torch.manual_seed(1500 + hidden_dim)
    x = torch.randn(2, 3, hidden_dim, device=device, dtype=dtype) + 5.0
    iw = torch.randn(hidden_dim, device=device, dtype=dtype) if in_w else None
    ib = torch.randn(hidden_dim, device=device, dtype=dtype) if in_kind == "layer" else None
    ow = torch.randn(hidden_dim, device=device, dtype=dtype) if out_w else None
    ob = torch.randn(hidden_dim, device=device, dtype=dtype) if out_kind == "layer" else None
    in_spec = (
        Norm.layer(iw, ib, eps=1e-5, weight_offset=in_off)
        if in_kind == "layer"
        else Norm.rms(iw, eps=1e-5, weight_offset=in_off)
    )
    out_spec = (
        Norm.layer(ow, ob, eps=1e-6, weight_offset=out_off)
        if out_kind == "layer"
        else Norm.rms(ow, eps=1e-6, weight_offset=out_off)
    )
    if gate_m is not None:
        out_spec = out_spec.gated(torch.randn_like(x), gate_type=gate_m)
    _check_norm_parity(
        x,
        out_spec,
        residual=torch.randn_like(x),
        input_norm=in_spec,
        expected_launch="exact",
        exact_residual=False,
        check_x_unchanged=True,
    )


# ---------------------------------------------------------------------------
# Strided views, aliasing, fallbacks, autograd, and empty edges
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _DEVICES)
def test_norm_strided_alias_and_fallbacks(device: str) -> None:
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
        spec = _make_rms(w, gate=gate, gate_type="sigmoid")
        _check_norm_parity(inp, spec)
        _check_norm_parity(inp, spec, residual=res)

    # Disjoint interior broadcast [2, 1, 4, H] and mismatched scale/shift axes fall back cleanly.
    _check_norm_parity(
        _r(2, 3, 4, 128),
        Norm.layer().modulated(_r(2, 1, 4, 128) * 0.2, _r(2, 1, 4, 128) * 0.2),
    )
    _check_norm_parity(
        _r(2, 5, 128),
        Norm.layer().modulated(_r(2, 1, 128) * 0.2, _r(1, 5, 128) * 0.2),
    )

    for dim in (128, 9216):
        ax, buf = _r(2, 3, dim), _r(2, dim)
        _check_norm_parity(ax, Norm.rms(_r(dim), weight_offset=1.0), residual=ax)
        _check_norm_parity(
            buf,
            Norm.rms(_r(dim)),
            residual=buf,
            input_norm=Norm.rms(_r(dim), eps=1e-5, weight_offset=1.0),
            exact_residual=False,
        )

    inter_buf = _r(64)
    for shape, strides in (((3, 2), (2, 3)), ((3, 2, 4), (8, 12, 1)), ((2, 2, 2), (2, 3, 6))):
        _check_norm_parity(
            _r(*shape),
            Norm.rms(_r(shape[-1])),
            residual=torch.as_strided(inter_buf, shape, strides),
        )

    _check_norm_parity(_r(2, 6, 4, 256)[:, ::2], Norm.rms(_r(8, 512)[::2, ::2], weight_offset=1.0))
    xg, wg = _r(2, 4, 256), _r(4, 256)
    gg = torch.randn_like(xg)
    for w_opt in (wg, None):
        _check_norm_parity(xg, _make_rms(w_opt, gate=gg, gate_type="silu", norm_before_gate=False))
    for dim in (256, 9216):
        xd = _r(2, dim)
        _check_norm_parity(
            xd,
            _make_rms(
                _r(dim),
                eps=1e-6,
                weight_offset=1.0,
                gate=torch.randn_like(xd),
                gate_type="sigmoid",
                norm_before_gate=False,
            ),
            residual=torch.randn_like(xd),
            input_norm=Norm.rms(_r(dim * 2)[::2], eps=1e-5, weight_offset=1.0),
            expected_launch="exact",
            exact_residual=False,
        )
    _check_norm_parity(
        _r(2, 3, 256)[..., ::2],
        Norm.rms(_r(128, dtype=_FP32)),
        residual=_r(2, 3, 256)[..., ::2],
        input_norm=Norm.rms(torch._neg_view(_r(128, dtype=_FP32)), eps=1e-5),
        exact_residual=False,
    )


@pytest.mark.gpu
@_gpu
def test_norm_autograd_and_empty_edges() -> None:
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
        sa = _make_rms(w, weight_offset=1.0, gate=g, gate_type=gtype, norm_before_gate=nbg)
        sr = _make_rms(wr, weight_offset=1.0, gate=gr, gate_type=gtype, norm_before_gate=nbg)
        ya, yr = norm(x, sa), norm_reference(xr, sr)
        torch.testing.assert_close(ya, yr, rtol=1e-5, atol=1e-5)
        ya.backward(grad_out)
        yr.backward(grad_out)
        for got, ref in ((x.grad, xr.grad), (w.grad, wr.grad), (g.grad, gr.grad)):
            assert got is not None
            assert ref is not None
            torch.testing.assert_close(got, ref, rtol=grad_tol, atol=grad_tol)

    # LayerNorm + indexed AdaLN autograd parity.
    xl, wl, bl = _rg(2, 4, 64), _rg(64), _rg(64)
    sl, tl = _rg(3, 64), _rg(3, 64)
    xlr, wlr, blr, slr, tlr = (
        t.detach().clone().requires_grad_(True) for t in (xl, wl, bl, sl, tl)
    )
    idx = torch.tensor([0, 1, 2, -1, 2, 0, 1, 0], device="cuda", dtype=torch.int32)
    ya_l = norm(xl, Norm.layer(wl, bl, eps=1e-5).modulated(sl, tl, indices=idx))
    yr_l = norm_reference(xlr, Norm.layer(wlr, blr, eps=1e-5).modulated(slr, tlr, indices=idx))
    torch.testing.assert_close(ya_l, yr_l, rtol=1e-5, atol=1e-5)
    gout = torch.randn_like(xl)
    ya_l.backward(gout)
    yr_l.backward(gout)
    for got, ref in (
        (xl.grad, xlr.grad),
        (wl.grad, wlr.grad),
        (bl.grad, blr.grad),
        (sl.grad, slr.grad),
        (tl.grad, tlr.grad),
    ):
        assert got is not None
        assert ref is not None
        torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-4)

    xg, wg = _rg(2, 4, 128), _rg(4, 128)
    norm(xg, Norm.rms(wg, weight_offset=1.0)).sum().backward()
    assert (xg.grad is not None, wg.grad is not None) == (True, True)

    empty_y = norm(torch.empty((2, 0, 128), device="cuda", dtype=_BF16), Norm.rms())
    assert (empty_y.shape, empty_y.requires_grad) == ((2, 0, 128), False)
    assert norm(
        torch.empty((2, 0, 64), device="cuda", dtype=_BF16),
        Norm.rms(torch.randn(64, device="cuda", dtype=_BF16)),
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
        ye = norm(xe, _make_rms(we, gate=ge, gate_type="sigmoid"))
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
def test_norm_compile_fullgraph_dynamic(device: str) -> None:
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
        lambda x, g: norm(x, Norm.rms(w128).gated(g, gate_type="sigmoid")),
        lambda x, g: norm_reference(x, Norm.rms(w128).gated(g, gate_type="sigmoid")),
        kind="x_gate",
    )
    _check(
        ((2, 4, 16, 128),),
        lambda x, g: norm(
            torch._neg_view(x), Norm.rms(w128).gated(torch._neg_view(g), gate_type="sigmoid")
        ),
        lambda x, g: norm_reference(-x, Norm.rms(w128).gated(-g, gate_type="sigmoid")),
        kind="x_gate",
        dynamic=False,
    )
    for dim in (128, 5120, 9216):
        wd = _r(dim)
        _check(
            ((2, 3, dim), (3, 5, dim)),
            lambda x, r, _w=wd: norm(x, Norm.rms(_w, weight_offset=1.0), residual=r),
            lambda x, r, _w=wd: norm_reference(x, Norm.rms(_w, weight_offset=1.0), residual=r),
            kind="x_res",
        )
    _check(
        ((2, 4, 128),),
        lambda x: norm(x, Norm.rms(w128, weight_offset=1.0)),
        lambda x: norm_reference(x, Norm.rms(w128, weight_offset=1.0)),
    )
    wg = _r(4, 2048)
    _check(
        ((2, 4, 2048), (5, 4, 2048)),
        lambda x, r: norm(x, Norm.rms(wg, weight_offset=1.0), residual=r),
        lambda x, r: norm_reference(x, Norm.rms(wg, weight_offset=1.0), residual=r),
        kind="x_res",
        res_tol=1e-2,
    )
    for dim in (256, 9216):
        wc, in_cfg = _r(dim), Norm.rms(_r(dim), eps=1e-5, weight_offset=1.0)
        _check(
            ((2, dim), (5, dim)),
            lambda x, g, _w=wc: norm(
                x,
                Norm.rms(_w, weight_offset=1.0).gated(g, gate_type="silu", norm_before_gate=False),
            ),
            lambda x, g, _w=wc: norm_reference(
                x,
                Norm.rms(_w, weight_offset=1.0).gated(g, gate_type="silu", norm_before_gate=False),
            ),
            kind="x_gate",
        )
        _check(
            ((2, dim), (5, dim)),
            lambda x, r, _w=wc, _in=in_cfg: norm(
                x, Norm.rms(_w, eps=1e-5, weight_offset=1.0), residual=r, input_norm=_in
            ),
            lambda x, r, _w=wc, _in=in_cfg: norm_reference(
                x, Norm.rms(_w, eps=1e-5, weight_offset=1.0), residual=r, input_norm=_in
            ),
            kind="x_res",
            res_tol=1e-2,
        )

    # Dynamic fullgraph LayerNorm + indexed AdaLN + broadcast AdaLN.
    sc_tbl, sh_tbl = _r(3, 256) * 0.2, _r(3, 256) * 0.2
    with (
        _single_frame_compile(
            lambda x, idx: norm(x, Norm.layer(eps=1e-6).modulated(sc_tbl, sh_tbl, indices=idx))
        ) as compiled_idx,
        torch.no_grad(),
    ):
        for s in (4, 9):
            xi = _r(2, s, 256) + 5.0
            idx = torch.randint(0, 3, (2 * s,), device=device, dtype=torch.int32)
            torch.testing.assert_close(
                compiled_idx(xi, idx),
                norm_reference(xi, Norm.layer(eps=1e-6).modulated(sc_tbl, sh_tbl, indices=idx)),
                rtol=1e-2,
                atol=1e-2,
            )


@pytest.mark.gpu
@_gpu
def test_norm_cudagraph_and_noncurrent_device() -> None:
    torch.manual_seed(756)

    def _r(*shape: int, dev: str | torch.device = "cuda") -> torch.Tensor:
        return torch.randn(shape, device=dev, dtype=_BF16)

    def _check_graph(
        shape: tuple[int, ...],
        make_spec: Callable[[torch.Tensor | None], Norm],
        *,
        with_gate: bool = False,
        with_res: bool = True,
        res_tol: float = 0.0,
        input_norm: Norm | None = None,
    ) -> None:
        sx, nx = _r(*shape), _r(*shape)
        sg, sr = (torch.randn_like(sx) if f else None for f in (with_gate, with_res))
        ng, nr = (torch.randn_like(sx) if f else None for f in (with_gate, with_res))
        nr_ref = None if nr is None else nr.clone()
        reloads = [
            (a, b) for a, b in ((sx, nx), (sg, ng), (sr, nr)) if a is not None and b is not None
        ]
        s_spec = make_spec(sg)
        n_spec = make_spec(ng)
        out = _graph_replay(
            lambda: norm(sx, s_spec, residual=sr, input_norm=input_norm),
            reloads,
            warmup=lambda: norm(
                sx, s_spec, residual=None if sr is None else sr.clone(), input_norm=input_norm
            ),
        )
        torch.testing.assert_close(
            out,
            norm_reference(nx, n_spec, residual=nr_ref, input_norm=input_norm),
            rtol=1e-2,
            atol=1e-2,
        )
        if sr is not None and nr_ref is not None:
            torch.testing.assert_close(sr, nr_ref, rtol=res_tol, atol=res_tol)

    w128, w2k = _r(128), _r(2048)
    with torch.inference_mode():
        _check_graph(
            (2, 4, 48, 128),
            lambda g: _make_rms(w128, gate=g, gate_type="sigmoid"),
            with_gate=True,
            with_res=False,
        )
        _check_graph(
            (2, 4, 48, 128),
            lambda g: _make_rms(w128, gate=g, gate_type="sigmoid"),
            with_gate=True,
            with_res=True,
        )
        w4_2k = _r(4, 2048)
        _check_graph((4, 4, 2048), lambda _g: Norm.rms(w4_2k, weight_offset=1.0), res_tol=1e-2)
        _check_graph(
            (3, 2048),
            lambda g: _make_rms(w2k, gate=g, norm_before_gate=False),
            with_gate=True,
        )
        _check_graph(
            (3, 2048),
            lambda _g: Norm.rms(w2k),
            res_tol=1e-2,
            input_norm=Norm.rms(_r(2048), eps=1e-5, weight_offset=1.0),
        )
        sc_g, sh_g = _r(3, 2048) * 0.2, _r(3, 2048) * 0.2
        idx_g = torch.tensor([0, 2, 1], device="cuda", dtype=torch.int32)
        _check_graph(
            (3, 2048),
            lambda _g: Norm.layer(eps=1e-6).modulated(sc_g, sh_g, indices=idx_g),
        )

    if torch.cuda.device_count() >= 2:
        with torch.cuda.device(0):
            dev1 = torch.device("cuda", 1)
            x1 = _r(2, 4, 48, 128, dev=dev1)
            g1, h1, w1 = torch.randn_like(x1), torch.randn_like(x1), _r(128, dev=dev1)
            h1_ref = h1.clone()
            with torch.inference_mode():
                s1 = Norm.rms(w1).gated(g1, gate_type="silu")
                y1 = norm(x1, s1, residual=h1)
                y1_ref = norm_reference(x1, s1, residual=h1_ref)
                y1_g = norm(
                    _r(2, 4, 256, dev=dev1),
                    Norm.rms(_r(4, 256, dev=dev1), weight_offset=1.0),
                )
            assert (torch.cuda.current_device(), y1.device, y1_g.device) == (0, dev1, dev1)
            torch.testing.assert_close(h1, h1_ref, rtol=0.0, atol=0.0)
            torch.testing.assert_close(y1, y1_ref, rtol=1e-2, atol=1e-2)


def _fill(value: object, names: str) -> dict[str, object]:
    return dict.fromkeys(names.split(), value)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("hidden_dim", [2048, 9216], ids=["single-pass", "multi-pass"])
@pytest.mark.parametrize("is_layer", [False, True], ids=["rms", "layer"])
def test_norm_kernel_ttir_writes(device: str, hidden_dim: int, is_layer: bool) -> None:
    """Verify single/multi-pass norm_kernel reports exact TTIR write targets."""
    x = torch.randn(2, hidden_dim, device=device, dtype=_BF16)
    res, y = torch.randn_like(x), torch.empty_like(x)
    in_w = torch.randn(hidden_dim, device=device, dtype=_BF16)
    idx = torch.zeros((2,), device=device, dtype=torch.int32)
    sp = hidden_dim <= 8192
    base: dict[str, object] = {
        **_fill(0, "sx0 sx1 sr0 sr1 sw_group sw sb_group sb sg0 sg1 ms_row_stride mt_row_stride"),
        **_fill(hidden_dim, "sx2 sr2 sg2 sy_row hidden_dim"),
        "total_rows": 2,
        **_fill(1, "n1 n2 num_groups num_cond mod_repeat mod_period in_sw in_sb"),
        **_fill(
            False,
            "has_weight has_bias is_grouped_affine has_gate gate_is_sigmoid "
            "mod_has_repeat mod_has_period",
        ),
        **_fill(1e-6, "eps in_eps"),
        **_fill(0.0, "weight_offset in_weight_offset"),
        "mod_scale_offset": 1.0,
        **_fill(x, "x_ptr w_ptr b_ptr gate_ptr ms_ptr mt_ptr in_b_ptr"),
        "mod_idx_ptr": idx,
        "has_mod_scale": is_layer,
        "has_mod_shift": is_layer,
        "mod_is_indexed": is_layer,
        "mod_python_indexing": True,
        "norm_before_gate": True,
        "is_2d_strided": True,
        "is_layer_norm": is_layer,
        "single_pass": sp,
        "block_d": 2048 if sp else 1024,
    }
    for has_res, has_in, has_norm, store_out in (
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
            "input_norm_is_layer": is_layer and has_in,
            "has_input_norm_weight": has_in,
            "has_input_norm_bias": is_layer and has_in,
            "has_norm": has_norm,
            "store_out": store_out,
        }
        acc = identify_accessed_tensors(norm_kernel, kw, {})
        expected = sorted((["res_ptr"] if has_res else []) + (["y_ptr"] if store_out else []))
        assert sorted(d.name for d in acc.read_writes.writes) == expected


# ---------------------------------------------------------------------------
# Portable validation, meta/FakeTensor tracing, CPU rejection, and Norm API
# ---------------------------------------------------------------------------


def test_norm_meta_fake_and_cpu_reference() -> None:
    def _m(*shape: int, dtype: torch.dtype = _BF16, **kw: Any) -> torch.Tensor:
        return torch.empty(shape, device="meta", dtype=dtype, **kw)

    meta_y = norm(_m(2, 3, 128), Norm.rms())
    assert (meta_y.device.type, meta_y.shape, meta_y.requires_grad) == ("meta", (2, 3, 128), False)
    meta_ln = norm(
        _m(2, 3, 128),
        Norm.layer(_m(128), _m(128)).modulated(_m(2, 1, 128), _m(2, 1, 128)),
    )
    assert (meta_ln.device.type, meta_ln.shape) == ("meta", (2, 3, 128))
    for meta_shape in ((2, 3, 64), (0, 64)):
        my = norm(
            _m(*meta_shape, dtype=_FP32, requires_grad=True),
            Norm.rms(_m(64, dtype=_FP32, requires_grad=True)),
        )
        assert (my.device.type, my.shape, my.requires_grad, my.grad_fn is not None) == (
            "meta",
            meta_shape,
            True,
            True,
        )

    meta_res_y = norm(_m(2, 3, 128), Norm.rms(), residual=_m(2, 3, 128))
    assert (meta_res_y.device.type, meta_res_y.shape) == ("meta", (2, 3, 128))
    mx_g, mw_g = _m(2, 3, 4, 64), _m(4, 64)
    assert norm(mx_g, Norm.rms(mw_g, weight_offset=1.0), residual=_m(2, 3, 4, 64)).shape == (
        mx_g.shape
    )

    mx_in, mres_in, mw_in = _m(2, 4, 64), _m(2, 4, 64), _m(64)
    in_meta = Norm.rms(mw_in, eps=1e-5, weight_offset=1.0)
    for out_spec, in_n in (
        (Norm.rms(mw_in), in_meta),
        (Norm.layer(mw_in, mw_in), Norm.layer(mw_in, mw_in)),
        (Norm.rms(), Norm.rms()),
    ):
        assert norm(mx_in, out_spec, residual=mres_in, input_norm=in_n).shape == mx_in.shape

    with FakeTensorMode():
        fake_y = norm(
            torch.empty((2, 3, 4, 64), device="cuda", dtype=_BF16),
            Norm.layer(
                torch.empty((4, 64), device="cuda", dtype=_BF16),
                torch.empty((4, 64), device="cuda", dtype=_BF16),
            ),
            residual=torch.empty((2, 3, 4, 64), device="cuda", dtype=_BF16),
        )
        assert fake_y.shape == (2, 3, 4, 64)

    w_e = torch.randn(64, dtype=_FP32, requires_grad=True)
    norm_reference(
        torch.empty((0, 64), dtype=_BF16, requires_grad=True),
        Norm.rms(w_e).gated(
            torch.empty((0, 64), dtype=_BF16, requires_grad=True), gate_type="sigmoid"
        ),
    ).sum().backward()
    assert w_e.grad is not None
    torch.testing.assert_close(w_e.grad, torch.zeros_like(w_e))


def test_norm_validation_and_cpu_rejection() -> None:
    def _m(*shape: int, dtype: torch.dtype = _BF16, **kw: Any) -> torch.Tensor:
        return torch.empty(shape, device="meta", dtype=dtype, **kw)

    x, h, w, b = (
        torch.randn(4, 64, dtype=_BF16),
        torch.full((4, 64), 3.0, dtype=_BF16),
        torch.randn(64, dtype=_BF16),
        torch.randn(64, dtype=_BF16),
    )
    h_orig, h_ver = h.clone(), h._version
    xg, w_2d = torch.randn(2, 3, 4, 64, dtype=_BF16), torch.randn(4, 64, dtype=_BF16)
    res_g, res_g_orig = (t := torch.randn_like(xg)), t.clone()
    mx, mres, mw, mw_g = _m(2, 4, 64), _m(2, 4, 64), _m(64), _m(4, 64)

    for exc, match, fn in (
        (TypeError, r"torch\.Tensor", lambda: norm([1.0], Norm.rms())),  # type: ignore[arg-type]
        (TypeError, "norm spec must be a Norm", lambda: norm(x, w)),  # type: ignore[arg-type]
        (TypeError, r"torch\.Tensor", lambda: norm(x, Norm.rms(w), residual=[1.0])),  # type: ignore[arg-type]
        (
            TypeError,
            "norm input_norm must be a Norm",
            lambda: norm(mx, Norm.rms(mw), residual=mres, input_norm=mw),
        ),  # type: ignore[arg-type]
        (
            RuntimeError,
            "autograd",
            lambda: norm(x.clone().requires_grad_(True), Norm.rms(w), residual=h),
        ),
        (
            RuntimeError,
            "autograd",
            lambda: norm(x, Norm.rms(w), residual=h.clone().requires_grad_(True)),
        ),
        (
            RuntimeError,
            "autograd",
            lambda: norm(x, Norm.rms(w.clone().requires_grad_(True)), residual=h),
        ),
        (
            RuntimeError,
            "autograd",
            lambda: norm(
                mx, Norm.rms(mw), residual=mres, input_norm=Norm.rms(_m(64, requires_grad=True))
            ),
        ),
    ):
        _expect_err(match, fn, exc)
    gpu_msg = "requires a supported CUDA or ROCm GPU"
    for match, spec, kw in (
        ("gate shape", Norm.rms().gated(torch.randn(4, 32, dtype=_BF16)), {}),
        ("bias shape", Norm.layer(w, torch.randn(4, 64, dtype=_BF16)), {}),
        ("not broadcastable", Norm.layer().modulated(torch.randn(3, 64, dtype=_BF16)), {}),
        (
            "indexed mod_scale must have shape",
            Norm.layer().modulated(
                torch.randn(3, 32, dtype=_BF16), indices=torch.zeros(4, dtype=torch.int32)
            ),
            {},
        ),
        (
            "mod_indices must have shape",
            Norm.layer().modulated(
                torch.randn(3, 64, dtype=_BF16), indices=torch.zeros(5, dtype=torch.int32)
            ),
            {},
        ),
        (
            "residual shape",
            Norm.rms(w),
            {"residual": torch.randn(2, 64, dtype=_BF16)},
        ),
        (
            "residual dtype",
            Norm.rms(w),
            {"residual": torch.randn(4, 64, dtype=_FP32)},
        ),
        ("negated or conjugated", Norm.rms(w), {"residual": torch._neg_view(h)}),
        ("broadcast or negative strides", Norm.rms(w), {"residual": h[:1].expand(4, 64)}),
        (
            r"residual must be disjoint from input_norm\.weight",
            Norm.rms(w),
            {"residual": h, "input_norm": Norm.rms(h[0])},
        ),
        ("residual must be disjoint from weight", Norm.rms(h[0]), {"residual": h}),
        ("residual must be disjoint from bias", Norm.layer(w, h[0]), {"residual": h}),
        ("residual must be disjoint from gate", Norm.rms(w).gated(h), {"residual": h}),
        ("residual must be disjoint from mod_scale", Norm.layer().modulated(h), {"residual": h}),
        (gpu_msg, Norm.rms(w), {}),
        (gpu_msg, Norm.layer(w, b), {}),
        (gpu_msg, Norm.rms(w, weight_offset=1.0), {"residual": h}),
        (gpu_msg, Norm.rms(w), {"residual": h, "input_norm": Norm.rms(w)}),
    ):
        _expect_err(match, lambda _s=spec, _kw=kw: norm(x, _s, **_kw))
    _expect_err("at least 2 dimensions", lambda: norm(torch.randn(64, dtype=_BF16), Norm.rms(w_2d)))
    _expect_err(
        "weight must have shape", lambda: norm(xg, Norm.rms(torch.randn(2, 64, dtype=_BF16)))
    )
    _expect_err(
        "cannot be combined with 2-D grouped",
        lambda: norm(xg, Norm.layer(w_2d).modulated(torch.randn(64, dtype=_BF16))),
    )
    _expect_err(
        "indexed mod_scale must be nonempty",
        lambda: norm(
            x,
            Norm.layer().modulated(
                torch.empty(0, 64, dtype=_BF16), indices=torch.zeros(4, dtype=torch.int32)
            ),
        ),
    )
    _expect_err(
        "matching row count",
        lambda: norm(
            x,
            Norm.layer().modulated(
                torch.randn(2, 64, dtype=_BF16),
                torch.randn(3, 64, dtype=_BF16),
                indices=torch.zeros(4, dtype=torch.int32),
            ),
        ),
    )
    _expect_err(
        "mod_indices must be contiguous",
        lambda: norm(
            x,
            Norm.layer().modulated(
                torch.randn(2, 64, dtype=_BF16),
                indices=torch.zeros(8, dtype=torch.int32)[::2],
            ),
        ),
    )
    _expect_err(
        "mod_indices dtype must be int32 or int64",
        lambda: norm(
            x,
            Norm.layer().modulated(
                torch.randn(2, 64, dtype=_BF16),
                indices=torch.zeros(4, dtype=torch.int16),
            ),
        ),
    )
    overlap_buf = torch.zeros(4, 64, dtype=_BF16)
    overlap_idx = overlap_buf.view(torch.int32).reshape(-1)[:4]
    _expect_err(
        "residual must be disjoint from mod_indices",
        lambda: norm(
            x,
            Norm.layer().modulated(torch.randn(2, 64, dtype=_BF16), indices=overlap_idx),
            residual=overlap_buf,
        ),
    )
    _expect_err(
        "input_norm requires residual",
        lambda: norm(mx, Norm.rms(mw), input_norm=Norm.rms(mw)),
    )
    for match, out_spec, in_n in (
        ("does not support gated Norm", Norm.rms(mw), Norm.rms(mw).gated(mx)),
        ("does not support modulated Norm", Norm.rms(mw), Norm.layer(mw).modulated(mw)),
        (r"input_norm\.weight must have shape", Norm.rms(mw), Norm.rms(_m(32))),
        (r"input_norm\.weight dtype", Norm.rms(mw), Norm.rms(_m(64, dtype=_FP16))),
        (r"input_norm\.weight must be on", Norm.rms(mw), Norm.rms(w)),
        (r"input_norm\.weight must have shape \[64\]", Norm.rms(mw), Norm.rms(mw_g)),
        ("input_norm cannot be combined with 2-D grouped", Norm.rms(mw_g), Norm.rms(mw)),
    ):
        _expect_err(
            match, lambda _os=out_spec, _in=in_n: norm(mx, _os, residual=mres, input_norm=_in)
        )
    torch.testing.assert_close(h, h_orig, rtol=0.0, atol=0.0)
    assert h._version == h_ver
    torch.testing.assert_close(res_g, res_g_orig, rtol=0.0, atol=0.0)

    with torch.inference_mode():
        inf_h = torch.randn(4, 64, dtype=_BF16)
    inf_h_orig = inf_h.clone()
    _expect_err("InferenceMode", lambda: norm(x, Norm.rms(w), residual=inf_h), RuntimeError)
    torch.testing.assert_close(inf_h, inf_h_orig, rtol=0.0, atol=0.0)


def test_norm_value_object_and_factory_validation() -> None:
    """Verify frozen Norm API, .gated(), .modulated(), equality/hash, immutability, and repr."""

    def _fields(n: Norm) -> tuple[object, ...]:
        return (
            n.name,
            n.is_gated,
            n.is_modulated,
            n._weight,
            n._bias,
            n._gate,
            n._eps_value,
            n._weight_offset_value,
            n._gate_type,
            n._norm_before_gate,
            n._mod_scale,
            n._mod_shift,
            n._mod_indices,
            n._mod_scale_offset_value,
            n._mod_python_indexing,
        )

    _expect_err(r"Construct Norm via Norm\.rms", Norm, TypeError)
    w, b, g = (
        torch.ones(64, dtype=_BF16),
        torch.zeros(64, dtype=_BF16),
        torch.ones(2, 64, dtype=_BF16),
    )
    sc, sh = torch.ones(3, 64, dtype=_BF16), torch.zeros(3, 64, dtype=_BF16)
    idx = torch.zeros(2, dtype=torch.int32)

    n_default = Norm.rms()
    assert _fields(n_default) == (
        "rms",
        False,
        False,
        None,
        None,
        None,
        1e-6,
        0.0,
        "silu",
        True,
        None,
        None,
        None,
        1.0,
        True,
    )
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

    n_gated = Norm.rms(w, eps=1e-5, weight_offset=1.0).gated(
        g, gate_type="sigmoid", norm_before_gate=False
    )
    n_gated_i = Norm.rms(w, eps=1e-5, weight_offset=1).gated(
        g, gate_type="sigmoid", norm_before_gate=False
    )
    assert (n_gated.is_gated, n_gated.is_modulated) == (True, False)
    assert (n_gated, hash(n_gated)) == (n_gated_i, hash(n_gated_i))
    r_gated = repr(n_gated)
    assert r_gated.startswith("Norm.rms(")
    assert ".gated(" in r_gated
    for tok in ("eps=1e-05", "weight_offset=1.0", "gate_type='sigmoid'", "norm_before_gate=False"):
        assert tok in r_gated

    n_mod = Norm.layer(w, b, eps=1e-5, weight_offset=0.5).modulated(
        sc, sh, indices=idx, scale_offset=0.0, python_indexing=False
    )
    n_mod_def = Norm.layer().modulated(sc, sh)
    assert (n_mod.is_gated, n_mod.is_modulated) == (False, True)
    assert n_mod._mod_scale_offset_value == 0.0
    assert n_mod_def._mod_scale_offset_value == 1.0
    assert n_mod_def == Norm.layer().modulated(sc, sh, scale_offset=1.0)
    assert hash(n_mod_def) == hash(Norm.layer().modulated(sc, sh, scale_offset=1.0))
    r_mod = repr(n_mod)
    assert r_mod.startswith("Norm.layer(")
    assert ".modulated(" in r_mod
    for tok in ("scale_offset=0.0", "python_indexing=False"):
        assert tok in r_mod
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
        (TypeError, "gate must be a Tensor", lambda: Norm.rms().gated(1.0)),  # type: ignore[arg-type]
        (TypeError, "weight must be a Tensor or None", lambda: Norm.layer(1.0)),  # type: ignore[arg-type]
        (TypeError, "bias must be a Tensor or None", lambda: Norm.layer(bias=1.0)),  # type: ignore[arg-type]
        (ValueError, "gate_type", lambda: Norm.rms().gated(g, gate_type="tanh")),  # type: ignore[arg-type]
        (
            TypeError,
            "norm_before_gate must be a bool",
            lambda: Norm.rms().gated(g, norm_before_gate=0),
        ),  # type: ignore[arg-type]
        (ValueError, "already gated", lambda: n_gated.gated(g)),
        (ValueError, "Cannot combine gated and modulated", lambda: n_gated.modulated(sc)),
        (ValueError, "already modulated", lambda: n_mod.modulated(sc)),
        (ValueError, "Cannot combine gated and modulated", lambda: n_mod.gated(g)),
        (ValueError, "requires scale and/or shift", lambda: Norm.layer().modulated()),
        (
            ValueError,
            "scale_offset requires scale",
            lambda: Norm.layer().modulated(None, sh, scale_offset=0.0),
        ),
        (TypeError, "scale must be a Tensor or None", lambda: Norm.layer().modulated(1.0)),  # type: ignore[arg-type]
        (TypeError, "shift must be a Tensor or None", lambda: Norm.layer().modulated(None, 1.0)),  # type: ignore[arg-type]
        (
            TypeError,
            "indices must be a Tensor or None",
            lambda: Norm.layer().modulated(sc, indices=[0]),
        ),  # type: ignore[arg-type]
        (
            TypeError,
            "python_indexing must be a bool",
            lambda: Norm.layer().modulated(sc, python_indexing=1),
        ),  # type: ignore[arg-type]
        (
            ValueError,
            "python_indexing=False requires indices",
            lambda: Norm.layer().modulated(sc, python_indexing=False),
        ),
        (ValueError, "weight_offset requires weight", lambda: Norm.rms(weight_offset=1.0)),
        (ValueError, "weight_offset requires weight", lambda: Norm.layer(weight_offset=1.0)),
        (TypeError, "eps", lambda: Norm.rms(eps=True)),
        (TypeError, "weight_offset", lambda: Norm.rms(w, weight_offset=False)),
        (TypeError, "scale_offset", lambda: Norm.layer().modulated(sc, scale_offset=True)),
    ):
        _expect_err(match, fn, exc)
    for bad_eps in (-1e-6, math.nan, math.inf, -math.inf):
        for ctor in (Norm.rms, Norm.layer):
            _expect_err("eps", lambda _c=ctor, _e=bad_eps: _c(w, eps=_e))
    for bad_off in (math.nan, math.inf, -math.inf):
        for ctor in (Norm.rms, Norm.layer):
            _expect_err("weight_offset", lambda _c=ctor, _o=bad_off: _c(w, weight_offset=_o))
        _expect_err("scale_offset", lambda _o=bad_off: Norm.layer().modulated(sc, scale_offset=_o))


def test_norm_op_rejections_across_all_operators() -> None:
    """Verify ops enforce their exact allowed Norm kinds, gating, modulation, and Tensor types."""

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

    def _call_ops(spec: Any) -> tuple[Callable[[], object], ...]:
        return (
            lambda: prepare_input(x_cpu, lin_w, norm=spec),
            lambda: linear_projections(x_cpu, [lin_w], norm=spec),
            lambda: gated_delta_net(q, k, v, None, beta, norm=spec),
            lambda: hc_prepare(hc_x, hc_dw, hc_uw, norm=spec),
            lambda: all_reduce_reference([x_cpu], norm=spec),
        )

    for bad_norm in ("rms", 123):
        for fn in (
            *_call_ops(bad_norm),
            lambda _n=bad_norm: update_sparse_indexer_keys_(
                idx_rk, idx_cache, start_pos=idx_pos, norm=_n
            ),
        ):
            _expect_err("norm must be a Norm or None", fn, TypeError)

    # Ops that do not support Norm.layer:
    layer_spec = Norm.layer(w, b, eps=1e-5, weight_offset=0.5)
    for fn in (
        lambda: gated_delta_net(q, k, v, None, beta, norm=layer_spec),
        lambda: hc_prepare(hc_x, hc_dw, hc_uw, norm=layer_spec),
    ):
        _expect_err(r"does not support Norm\.layer", fn)

    # Ops that do not support modulated Norm:
    mod_rms = Norm.rms(w).modulated(w)
    for fn in (
        lambda: gated_delta_net(q, k, v, None, beta, norm=mod_rms),
        lambda: hc_prepare(hc_x, hc_dw, hc_uw, norm=mod_rms),
        lambda: update_sparse_indexer_keys_(
            idx_rk, idx_cache, start_pos=idx_pos, norm=Norm.layer(idx_w).modulated(idx_w)
        ),
    ):
        _expect_err("does not support modulated Norm", fn)

    # all_reduce_reference supports Norm.layer and modulated Norm matching norm_reference.
    torch.testing.assert_close(
        all_reduce_reference([x_cpu], norm=layer_spec),
        norm_reference(x_cpu, layer_spec),
    )
    torch.testing.assert_close(
        all_reduce_reference([x_cpu], norm=mod_rms),
        norm_reference(x_cpu, mod_rms),
    )

    # Meta tracing succeeds for Norm.layer + modulated in prepare_input and sparse_indexer.
    assert prepare_input(
        _m(2, 64), _m(32, 64), norm=Norm.layer(_m(64), _m(64)).modulated(_m(2, 64), _m(2, 64))
    ).data.shape == (2, 64)
    idx_out = update_sparse_indexer_keys_(
        idx_rk, idx_cache, start_pos=idx_pos, norm=Norm.layer(idx_w)
    )
    assert (idx_out.shape, idx_out.dtype) == ((1,), torch.int32)
    for fn in (
        lambda: hc_prepare(hc_x, hc_dw, hc_uw, norm=Norm.rms(w).gated(hc_x)),
        lambda: update_sparse_indexer_keys_(
            idx_rk, idx_cache, start_pos=idx_pos, norm=Norm.rms(idx_w).gated(idx_g)
        ),
    ):
        _expect_err("does not support gated Norm", fn)
    for fn in (
        lambda: prepare_input(x_cpu, lin_w, norm=Norm.rms(w_q)),
        lambda: prepare_input(x_cpu, lin_w, norm=Norm.layer(None, w_q)),
        lambda: prepare_input(x_cpu, lin_w, norm=Norm.layer().modulated(w_q)),
        lambda: linear_projections(x_cpu, [lin_w], norm=Norm.rms(w_q)),
        lambda: hc_prepare(hc_x, hc_dw, hc_uw, norm=Norm.rms(w_q)),
    ):
        _expect_err(r"unquantized torch\.Tensor", fn, TypeError)


@pytest.mark.gpu
@_gpu
def test_norm_empty_tensor_rejects_unsupported_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    weight = torch.randn(64, device="cuda", dtype=_BF16)
    x_empty = torch.empty((0, 64), device="cuda", dtype=_BF16)
    res_empty = torch.zeros((0, 64), device="cuda", dtype=_BF16)
    res_ver = res_empty._version

    mock_cuda_target(monkeypatch, (7, 5))
    mock_triton_driver(monkeypatch, backend="cuda", arch=75, device_index=x_empty.device.index or 0)
    _expect_err("requires a supported CUDA or ROCm GPU", lambda: norm(x_empty, Norm.rms(weight)))
    _expect_err(
        "requires a supported CUDA or ROCm GPU",
        lambda: norm(x_empty, Norm.rms(weight), residual=res_empty),
    )
    assert res_empty._version == res_ver


def test_norm_map_tensors_and_slice_norm_rows() -> None:
    """Verify L0 Norm._map_tensors, norm_per_group_dim, and slice_norm_rows broadcast parity."""
    torch.manual_seed(9510)
    h = 16
    w = torch.randn(h) * 0.2 + 1.0
    ms = torch.randn(4, h) * 0.2
    idx = torch.tensor([0, 2, 1, 3], dtype=torch.int32)
    spec_idx = Norm.rms(w, eps=1e-5, weight_offset=0.5).modulated(ms, indices=idx)
    assert spec_idx._map_tensors(lambda t: t, include_indices=True) is spec_idx
    mapped_no_idx = spec_idx._map_tensors(lambda t: t.clone(), include_indices=False)
    assert mapped_no_idx._weight is not w
    assert mapped_no_idx._mod_scale is not ms
    assert mapped_no_idx._mod_indices is idx
    mapped_all = spec_idx._map_tensors(lambda t: t.clone(), include_indices=True)
    assert mapped_all._mod_indices is not idx

    # norm_per_group_dim distinguishes G=1 per-group 2-D norms from 1-D norms.
    n_g1 = Norm.rms(torch.ones(1, h))
    n_g3 = Norm.rms(torch.ones(3, h))
    assert norm_pkg.norm_per_group_dim(n_g1, grouped_in_row=False) == 1
    assert norm_pkg.norm_row_alignment(n_g1, grouped_in_row=False) == 1
    assert norm_pkg.norm_per_group_dim(n_g3, grouped_in_row=False) == 3
    assert norm_pkg.norm_row_alignment(n_g3, grouped_in_row=False) == 3
    assert norm_pkg.norm_per_group_dim(n_g3, grouped_in_row=True) is None

    # slice_norm_rows matches full norm_reference across const, single-span, general 4-D, indexed.
    lead = (2, 3, 4)
    rows = 24
    x = torch.randn(*lead, h) * 0.5
    x_flat = x.reshape(rows, h)
    specs = [
        Norm.layer(w).modulated(torch.randn(h) * 0.2, torch.randn(h) * 0.2),
        Norm.layer().modulated(torch.randn(*lead, h) * 0.2, torch.randn(*lead, h) * 0.2),
        Norm.layer().modulated(torch.randn(2, 1, 1, h) * 0.2, torch.randn(1, 1, 4, h) * 0.2),
        Norm.layer().modulated(torch.randn(1, 3, 1, h) * 0.2, torch.randn(2, 1, 4, h) * 0.2),
        # Stride-0 expanded constant and partial-broadcast modulation tensors.
        Norm.layer().modulated(
            (torch.randn(1, 1, 1, h) * 0.2).expand(*lead, h),
            (torch.randn(2, 1, 1, h) * 0.2).expand(*lead, h),
        ),
        Norm.layer().modulated((torch.randn(1, 1, h) * 0.2).expand(3, 4, h), None),
        Norm.rms().modulated(
            torch.randn(5, h) * 0.2,
            torch.randn(5, h) * 0.2,
            indices=torch.randint(-5, 5, lead, dtype=torch.int64),
            python_indexing=True,
        ),
        Norm.rms(w).gated(torch.randn(*lead, h) * 0.5),
    ]
    for spec in specs:
        expected = norm_reference(x, spec).reshape(rows, h)
        for start, stop in ((0, 5), (5, 13), (13, 24)):
            sliced = norm_pkg.slice_norm_rows(spec, lead, start, stop)
            torch.testing.assert_close(
                norm_reference(x_flat[start:stop], sliced),
                expected[start:stop],
                rtol=1e-5,
                atol=1e-5,
            )

    # Per-group G=1 and G=3 gated norms preserve [chunk_batches, G, D] layout.
    for g in (1, 3):
        xg = torch.randn(4, g, h) * 0.5
        gg = torch.randn(4, g, h) * 0.5
        sg = Norm.rms(torch.randn(g, h) * 0.2 + 1.0).gated(gg)
        exp_g = norm_reference(xg, sg).reshape(4 * g, h)
        sliced_g = norm_pkg.slice_norm_rows(sg, (4, g), g, 3 * g, per_group_dim=g)
        actual_g = norm_reference(xg.reshape(4 * g, h)[g : 3 * g].view(-1, g, h), sliced_g)
        torch.testing.assert_close(actual_g.reshape(-1, h), exp_g[g : 3 * g], rtol=1e-5, atol=1e-5)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm")
def test_norm_wave_cliff_rows_parity_and_dynamic_compile() -> None:
    """Verify RDNA4 wave-cliff row counts keep exact parity and 1-frame dynamic compile."""
    device = "cuda"
    torch.manual_seed(9520)

    for rows, hidden in ((125, 8192), (128, 8192), (253, 4096), (256, 4096), (512, 1024)):
        x = torch.randn((rows, hidden), device=device, dtype=_BF16)
        w = torch.randn((hidden,), device=device, dtype=_BF16) * 0.2 + 1.0
        _check_norm_parity(x, Norm.rms(w), expected_launch="exact")

    # Verify padded wave-cliff CTAs never overwrite trailing guard rows in out= or residual= slices.
    backing = torch.full((140, 8192), -7.5, device=device, dtype=_BF16)
    res_backing = torch.full((140, 8192), -3.25, device=device, dtype=_BF16)
    x_cliff = torch.randn((128, 8192), device=device, dtype=_BF16)
    w_dyn = torch.randn((8192,), device=device, dtype=_BF16) * 0.2 + 1.0
    norm_pkg.norm_triton(x_cliff, Norm.rms(w_dyn), out=backing[:128])
    torch.testing.assert_close(
        backing[:128], norm_reference(x_cliff, Norm.rms(w_dyn)), rtol=1.6e-2, atol=1.6e-2
    )
    assert (backing[128:] == -7.5).all()
    _ = norm(x_cliff, Norm.rms(w_dyn), residual=res_backing[:128])
    assert (res_backing[128:] == -3.25).all()

    counter = CompileCounterWithBackend("inductor")

    @torch.compile(backend=counter, fullgraph=True, dynamic=True)
    def compiled_rms(inp: torch.Tensor) -> torch.Tensor:
        return norm(inp, Norm.rms(w_dyn))

    torch.compiler.reset()
    try:
        for rows in (124, 125, 128, 130):
            x = torch.randn((rows, 8192), device=device, dtype=_BF16)
            actual = compiled_rms(x)
            expected = norm_reference(x, Norm.rms(w_dyn))
            torch.testing.assert_close(actual, expected, rtol=1.6e-2, atol=1.6e-2)
        assert counter.frame_count == 1
    finally:
        torch.compiler.reset()
