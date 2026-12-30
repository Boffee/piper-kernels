"""Contract, numerical, strided, and torch.compile tests for Hyper-Connections ops."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import replace
from functools import partial
from typing import Any

import pytest
import torch
import triton
import triton.language as tl
from _accelerators import mock_cuda_target, sm12x_available
from _oracles import standard_dtype_tolerance
from _triton_inspection import capture_triton_launches, record_triton_launches
from torch._dynamo.backends.common import aot_autograd
from torch._dynamo.testing import CompileCounterWithBackend
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.autograd import forward_ad

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning import DispatchThreshold
from piper_kernels.ops import (
    GraphWorkspace,
    Norm,
    ResidualScaleMode,
    SinkhornMode,
    hc_gate_mix,
    hc_prepare,
    mhc_prepare,
    stream_combine,
    stream_step,
)
from piper_kernels.ops._hyper_connections._amd import backend as amd_backend
from piper_kernels.ops._hyper_connections._amd import tuning as amd_tuning
from piper_kernels.ops._hyper_connections._nvidia import backend as nv_backend
from piper_kernels.ops._hyper_connections._nvidia import tuning as nv_tuning
from piper_kernels.ops._hyper_connections.contracts import HcPrepareInputs, HcPrepareTcPlan
from piper_kernels.ops._hyper_connections.dispatch import (
    apply_hc_prologue_standalone,
    hc_gate_mix_triton,
    hc_prepare_int8_triton,
    hc_prepare_triton,
)
from piper_kernels.ops._hyper_connections.reference import (
    apply_hc_residual_combine_reference,
    hc_gate_mix_reference,
    hc_prepare_reference,
    hc_prologue_reference,
    mhc_prepare_reference,
    stream_combine_reference,
    stream_step_reference,
)
from piper_kernels.ops._hyper_connections.validation import HcPrologue
from piper_kernels.weights import ConvRotInt8Tensor, ConvRotTrellisTensor

_BF16, _FP16, _FP32 = torch.bfloat16, torch.float16, torch.float32
_p = pytest.param
_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm")
_multi_gpu = pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires >= 2 GPUs")
_DEVICES = [_p("cuda", marks=[pytest.mark.gpu, _gpu])]
_HCWeights = tuple[Any, Any, torch.Tensor | None, torch.Tensor | None, Any, torch.Tensor | None]


# ---------------------------------------------------------------------------
# Shared test helpers
# ---------------------------------------------------------------------------


def _plan_int8_tc(
    target: AcceleratorTarget, inputs: HcPrepareInputs, *, num_sms: int
) -> HcPrepareTcPlan:
    backend = amd_backend.BACKEND if target.is_amd_hip else nv_backend.BACKEND
    return backend.plan_int8_tc(target, inputs, num_sms=num_sms)


def _tc_max_fused_rows(device: str) -> DispatchThreshold:
    target = AcceleratorTarget.from_device(torch.device(device))
    backend = amd_backend.BACKEND if target.is_amd_hip else nv_backend.BACKEND
    return DispatchThreshold(
        backend.plan_tc(
            target,
            HcPrepareInputs(num_streams=4, hidden_dim=512, rank=128, n_down=132, total_rows=4),
            num_sms=32,
        ).max_fused_rows
    )


def _int8_tol(dtype: torch.dtype) -> tuple[float, float]:
    return (5e-2, 5e-2) if dtype is _BF16 else (3e-2, 3e-2)


def _assert_close(
    got: torch.Tensor | tuple[torch.Tensor, ...],
    ref: torch.Tensor | tuple[torch.Tensor, ...],
    *,
    rtol: float,
    atol: float,
    expected_dtype: torch.dtype | None = None,
) -> None:
    items = zip(got, ref, strict=True) if isinstance(ref, tuple) else ((got, ref),)
    if isinstance(ref, tuple):
        assert isinstance(got, tuple)
        assert len(got) == len(ref)
    for a, b in items:
        assert isinstance(a, torch.Tensor)
        assert isinstance(b, torch.Tensor)
        if expected_dtype is not None:
            assert a.dtype is expected_dtype
        torch.testing.assert_close(a, b, rtol=rtol, atol=atol)


def _assert_grads_finite(*tensors: torch.Tensor) -> None:
    for t in tensors:
        assert t.grad is not None
        assert torch.isfinite(t.grad).all()


def _expect_err(
    match: str, fn: Callable[[], object], exc: type[BaseException] = ValueError
) -> None:
    with pytest.raises(exc, match=match):
        fn()


@contextmanager
def _single_frame_compile[F: Callable[..., Any]](
    fn: F, *, dynamic: bool = True, backend: str = "inductor"
) -> Iterator[F]:
    torch.compiler.reset()
    counter = CompileCounterWithBackend(backend)
    yield torch.compile(fn, backend=counter, fullgraph=True, dynamic=dynamic)  # type: ignore[misc]
    assert counter.frame_count == 1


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


def _expected_dense_hc_launches(device: str, rows: int, dtype: torch.dtype) -> list[str] | None:
    if rows == 1:
        return ["hc_down_m1_kernel", "hc_up_mix_m1_kernel"]
    if dtype not in (_FP16, _BF16):
        return None
    if _tc_max_fused_rows(device).allows(rows):
        return ["hc_down_tc_kernel", "hc_up_mix_packed_tc_kernel"]
    return ["hc_gate_mix_kernel"]


def _assert_int8_hc_launches(
    launches: list[str],
    device: str,
    shape: tuple[int, int, int, int],
    *,
    down_gs: int,
    n_down: int,
    with_prologue: bool = False,
) -> None:
    rows, g, h, rank = shape
    target = AcceleratorTarget.from_device(torch.device(device))
    plan = _plan_int8_tc(
        target,
        HcPrepareInputs(num_streams=g, hidden_dim=h, rank=rank, n_down=n_down, total_rows=rows),
        num_sms=torch.cuda.get_device_properties(torch.device(device)).multi_processor_count,
    )
    can_s1 = h <= 4096 and h % down_gs == 0 and h % plan.down_block_k == 0
    m1_seq = (
        ["hc_down_int8_m1_amd_kernel", "hc_up_mix_int8_m1_amd_kernel"]
        if target.is_amd_hip
        else [
            "hc_down_int8_m1_nvidia_kernel",
            "hc_reduce_rot_quant_kernel",
            "hc_up_mix_int8_m1_nvidia_kernel",
        ]
    )
    tc_seq = [
        "hc_prep_int8_streams_kernel",
        "hc_down_int8_tc_kernel",
        "hc_reduce_rot_quant_kernel",
        "hc_up_mix_int8_tc_kernel",
    ]
    within_fused = plan.allows_rows(rows)
    if with_prologue:
        if rows == 1 and target.is_supported:
            expected_m1 = ["hc_prologue_kernel", *m1_seq]
            assert launches[: len(expected_m1)] == expected_m1
        elif within_fused and can_s1:
            assert launches[:4] == tc_seq
            assert "hc_prologue_kernel" not in launches
        elif within_fused and not can_s1:
            assert "hc_gate_mix_kernel" in launches
        return
    if rows == 1 and target.is_supported:
        assert launches == m1_seq
    elif within_fused and can_s1:
        assert launches[:4] == tc_seq
    else:
        assert "hc_gate_mix_kernel" in launches


def _make_hc_weights(
    shape: tuple[int, int, int],
    *,
    device: str | torch.device,
    dtype: torch.dtype,
    quantized: bool = False,
    group_sizes: tuple[int, int] = (64, 64),
    with_bias: bool = False,
    bias_dtype: torch.dtype | None = None,
    inject_mode: str = "dense",
    std: float | None = None,
    act_scales: tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None] = (
        None,
        None,
        None,
    ),
) -> _HCWeights:
    g, h, rank = shape
    down_gs, up_gs = group_sizes
    down_act, up_act, inj_act = act_scales
    flat = g * h
    d_std = flat**-0.5 if std is None else std
    u_std = rank**-0.5 if std is None else std
    b_dtype = dtype if bias_dtype is None else bias_dtype
    wd_hp = torch.randn(rank, flat, device=device, dtype=dtype) * d_std
    wu_hp = torch.randn(flat, rank, device=device, dtype=dtype) * u_std
    wd: Any = (
        ConvRotInt8Tensor.from_hp(wd_hp, group_size=down_gs, act_per_tensor_scale=down_act)
        if quantized
        else wd_hp
    )
    wu: Any = (
        ConvRotInt8Tensor.from_hp(wu_hp, group_size=up_gs, act_per_tensor_scale=up_act)
        if quantized
        else wu_hp
    )
    bd = torch.randn(rank, device=device, dtype=b_dtype) * 0.05 if with_bias else None
    bu = torch.randn(flat, device=device, dtype=b_dtype) * 0.05 if with_bias else None
    wi: Any = None
    if inject_mode in ("dense", "dense-fp32"):
        wi = (
            torch.randn(
                g, flat, device=device, dtype=_FP32 if inject_mode == "dense-fp32" else dtype
            )
            * d_std
        )
    elif inject_mode == "int8":
        wi = ConvRotInt8Tensor.from_hp(
            torch.randn(g, flat, device=device, dtype=dtype) * d_std,
            group_size=down_gs,
            act_per_tensor_scale=inj_act,
        )
    elif inject_mode != "none":
        raise AssertionError(f"unexpected inject_mode={inject_mode!r}")
    bi = (
        torch.randn(g, device=device, dtype=b_dtype) * 0.05
        if (wi is not None and with_bias)
        else None
    )
    return wd, wu, bd, bu, wi, bi


def _hc_kw(weights: _HCWeights, **extra: Any) -> dict[str, Any]:
    _, _, bd, bu, wi, bi = weights
    return {"down_bias": bd, "up_bias": bu, "inject_weight": wi, "inject_bias": bi, **extra}


def _empty_int8(
    rows: int, cols: int, *, group_size: int, device: str, dtype: torch.dtype = _BF16
) -> ConvRotInt8Tensor:
    return ConvRotInt8Tensor.from_quantized(
        torch.empty((rows, cols), device=device, dtype=torch.int8),
        torch.empty((rows,), device=device, dtype=_FP32),
        group_size=group_size,
        logical_dtype=dtype,
    )


def _check_hc_parity(
    x: torch.Tensor,
    wd: Any,
    wu: Any,
    *,
    rtol: float,
    atol: float,
    expected_dtype: torch.dtype | None = None,
    record_launches: bool = False,
    **kw: Any,
) -> tuple[Any, list[str]]:
    if record_launches:
        got, launches = record_triton_launches(partial(hc_prepare, x, wd, wu, **kw))
    else:
        got, launches = hc_prepare(x, wd, wu, **kw), []
    ref = hc_prepare_reference(x, wd, wu, **kw)
    _assert_close(got, ref, rtol=rtol, atol=atol, expected_dtype=expected_dtype)
    return got, launches


# ---------------------------------------------------------------------------
# hc_gate_mix GPU & contract tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    ("dtype", "flat_gate", "num_groups", "hidden_dim"),
    [
        pytest.param(_BF16, False, 1, 256, id="bf16-unflat-g1-h256"),
        pytest.param(_FP16, True, 1, 256, id="fp16-flat-g1-h256"),
        pytest.param(_BF16, True, 4, 2048, id="bf16-flat-g4-h2048"),
        pytest.param(_FP32, False, 4, 2048, id="fp32-unflat-g4-h2048"),
        pytest.param(_FP16, False, 4, 5120, id="fp16-unflat-g4-h5120"),
        pytest.param(_FP32, True, 4, 5120, id="fp32-flat-g4-h5120"),
        pytest.param(_BF16, False, 12, 512, id="bf16-unflat-g12-h512"),
        pytest.param(_FP16, True, 12, 512, id="fp16-flat-g12-h512"),
    ],
)
def test_hc_gate_mix_matches_reference(
    device: str, dtype: torch.dtype, flat_gate: bool, num_groups: int, hidden_dim: int
) -> None:
    torch.manual_seed(801 + num_groups * 10 + hidden_dim)
    x = torch.randn(3, 5, num_groups, hidden_dim, device=device, dtype=dtype)
    gate = torch.randn_like(x).flatten(-2) if flat_gate else torch.randn_like(x)
    with torch.inference_mode():
        y, y_ref = hc_gate_mix(gate, x), hc_gate_mix_reference(gate, x)
    rtol, atol = standard_dtype_tolerance(dtype)
    torch.testing.assert_close(y, y_ref, rtol=rtol, atol=atol)


@pytest.mark.parametrize("device", _DEVICES)
def test_hc_gate_mix_strided_autograd_graph_compile(device: str) -> None:
    torch.manual_seed(850)
    x_s = torch.randn(2, 6, 4, 256, device=device, dtype=_BF16)[:, ::2]
    g_s = torch.randn(2, 6, 4 * 256, device=device, dtype=_BF16)[:, ::2]
    with torch.inference_mode():
        torch.testing.assert_close(
            hc_gate_mix(g_s, x_s), hc_gate_mix_reference(g_s, x_s), rtol=1e-2, atol=1e-2
        )

    xg = torch.randn(2, 4, 128, device=device, dtype=_FP32, requires_grad=True)
    gg = torch.randn(2, 4 * 128, device=device, dtype=_FP32, requires_grad=True)
    hc_gate_mix(gg, xg).sum().backward()
    _assert_grads_finite(xg, gg)

    with _single_frame_compile(hc_gate_mix) as compiled, torch.inference_mode():
        for m in (2, 9):
            xc = torch.randn(m, 4, 2048, device=device, dtype=_BF16)
            gc = torch.randn(m, 4 * 2048, device=device, dtype=_BF16)
            torch.testing.assert_close(
                compiled(gc, xc), hc_gate_mix_reference(gc, xc), rtol=1e-2, atol=1e-2
            )

    with torch.inference_mode():
        gx = torch.randn(4, 4, 2048, device=device, dtype=_BF16)
        gg_cap = torch.randn(4, 4 * 2048, device=device, dtype=_BF16)
        nx, ng = torch.randn_like(gx), torch.randn_like(gg_cap)
        gy = _graph_replay(partial(hc_gate_mix, gg_cap, gx), [(gx, nx), (gg_cap, ng)])
        torch.testing.assert_close(gy, hc_gate_mix_reference(ng, nx), rtol=1e-2, atol=1e-2)


def test_hc_gate_mix_validation_meta_fake_and_cpu_rejection() -> None:
    meta_y = hc_gate_mix(
        torch.empty((2, 3, 4 * 128), device="meta", dtype=_BF16),
        torch.empty((2, 3, 4, 128), device="meta", dtype=_BF16),
    )
    assert (meta_y.device.type, meta_y.shape) == ("meta", (2, 3, 128))
    with FakeTensorMode():
        fy = hc_gate_mix(
            torch.empty((2, 4, 128), device="cuda", dtype=_BF16),
            torch.empty((2, 4, 128), device="cuda", dtype=_BF16),
        )
        assert fy.shape == (2, 128)

    xe = torch.empty((0, 4, 64), dtype=_FP32, requires_grad=True)
    ge = torch.empty((0, 4 * 64), dtype=_FP32, requires_grad=True)
    hc_gate_mix_reference(ge, xe).sum().backward()
    assert xe.grad is not None
    assert ge.grad is not None

    _expect_err("ndim >= 2", lambda: hc_gate_mix(torch.randn(64), torch.randn(64)))
    _expect_err("num_groups >= 1", lambda: hc_gate_mix(torch.empty(2, 0), torch.empty(2, 0, 64)))
    _expect_err("gate shape", lambda: hc_gate_mix(torch.randn(2, 3, 64), torch.randn(2, 4, 64)))
    _expect_err(
        "requires a supported CUDA or ROCm GPU",
        lambda: hc_gate_mix(torch.randn(2, 4, 64), torch.randn(2, 4, 64)),
    )


# ---------------------------------------------------------------------------
# mhc_prepare, stream_combine, and stream_step GPU & contract tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    ("dtype", "fp32_weight", "with_bias", "num_streams", "hidden_dim"),
    [
        pytest.param(_BF16, False, False, 1, 96, id="bf16-match-nobias-g1"),
        pytest.param(_FP16, True, True, 1, 96, id="fp16-fp32w-bias-g1"),
        pytest.param(_FP32, False, True, 2, 160, id="fp32-match-bias-g2"),
        pytest.param(_BF16, True, False, 2, 160, id="bf16-fp32w-nobias-g2"),
        pytest.param(_BF16, False, True, 4, 3072, id="bf16-match-bias-g4"),
        pytest.param(_BF16, True, False, 4, 3072, id="bf16-fp32w-nobias-g4"),
        pytest.param(_FP16, False, False, 4, 3072, id="fp16-match-nobias-g4"),
        pytest.param(_FP32, True, True, 4, 3072, id="fp32-fp32w-bias-g4"),
        pytest.param(_BF16, True, True, 6, 128, id="bf16-fp32w-bias-g6"),
        pytest.param(_FP16, False, False, 6, 128, id="fp16-match-nobias-g6"),
        pytest.param(_FP32, False, True, 8, 64, id="fp32-match-bias-g8-fb"),
        pytest.param(_BF16, True, False, 8, 64, id="bf16-fp32w-nobias-g8-fb"),
    ],
)
def test_mhc_prepare_matches_reference(
    device: str,
    dtype: torch.dtype,
    fp32_weight: bool,
    with_bias: bool,
    num_streams: int,
    hidden_dim: int,
) -> None:
    torch.manual_seed(1200 + num_streams * 31 + hidden_dim)
    batch, seq = 2, 17
    flat_dim, out_dim = num_streams * hidden_dim, num_streams * (num_streams + 2)
    x = torch.randn(batch, seq, num_streams, hidden_dim, device=device, dtype=dtype) * 0.25
    w_dtype = _FP32 if fp32_weight else dtype
    w = torch.randn(out_dim, flat_dim, device=device, dtype=w_dtype) * (0.25 / math.sqrt(flat_dim))
    bias = (torch.randn(out_dim, device=device, dtype=w_dtype) * 0.1) if with_bias else None

    with torch.inference_mode():
        (branch_in, h_res, h_post), launches = record_triton_launches(
            partial(mhc_prepare, x, w, bias)
        )
        ref_in, ref_res, ref_post = mhc_prepare_reference(x, w, bias)

    if num_streams <= 6:
        assert {"mhc_rms_proj_kernel", "mhc_sinkhorn_kernel", "stream_combine_kernel"}.issubset(
            launches
        )
    else:
        assert not launches

    rtol, atol = standard_dtype_tolerance(dtype)
    torch.testing.assert_close(branch_in, ref_in, rtol=rtol, atol=atol)
    _assert_close((h_res, h_post), (ref_res, ref_post), rtol=1e-3, atol=1e-3)
    ones = torch.ones((batch, seq, num_streams), device=device, dtype=_FP32)
    torch.testing.assert_close(h_res.sum(dim=-1), ones, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(h_res.sum(dim=-2), ones, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    ("dtype", "branch_fp32", "num_streams", "hidden_dim"),
    [
        pytest.param(_BF16, False, 1, 96, id="bf16-match-g1"),
        pytest.param(_FP16, True, 1, 96, id="fp16-fp32br-g1"),
        pytest.param(_FP32, False, 2, 160, id="fp32-match-g2"),
        pytest.param(_BF16, True, 2, 160, id="bf16-fp32br-g2"),
        pytest.param(_BF16, False, 4, 3072, id="bf16-match-g4"),
        pytest.param(_FP16, False, 4, 3072, id="fp16-match-g4"),
        pytest.param(_FP32, True, 4, 3072, id="fp32-fp32br-g4"),
        pytest.param(_BF16, True, 8, 512, id="bf16-fp32br-g8"),
        pytest.param(_FP16, False, 8, 512, id="fp16-match-g8"),
        pytest.param(_BF16, False, 10, 128, id="bf16-match-g10-fb"),
    ],
)
def test_stream_step_full_matrix_matches_reference_and_inplace(
    device: str, dtype: torch.dtype, branch_fp32: bool, num_streams: int, hidden_dim: int
) -> None:
    torch.manual_seed(1400 + num_streams * 29 + hidden_dim)
    batch, seq = 2, 19
    x = torch.randn(batch, seq, num_streams, hidden_dim, device=device, dtype=dtype) * 0.25
    br = (
        torch.randn(batch, seq, hidden_dim, device=device, dtype=_FP32 if branch_fp32 else dtype)
        * 0.25
    )
    h_res = torch.softmax(
        torch.randn(batch, seq, num_streams, num_streams, device=device, dtype=_FP32), dim=-1
    )
    h_post = 2.0 * torch.sigmoid(torch.randn(batch, seq, num_streams, device=device, dtype=_FP32))

    with torch.inference_mode():
        y_oop, launches = record_triton_launches(partial(stream_step, x, br, h_res, h_post))
        y_ref = stream_step_reference(x, br, h_res, h_post)

        backing = torch.full(
            (batch, seq, num_streams, hidden_dim + 16), float("nan"), device=device, dtype=dtype
        )
        out_view = backing[..., :hidden_dim]
        y_disjoint = stream_step(x, br, h_res, h_post, out=out_view)
        x_inplace = x.clone()
        y_inplace = stream_step(x_inplace, br, h_res, h_post, out=x_inplace)

    assert launches == (["stream_step_kernel"] if num_streams <= 8 else [])
    rtol, atol = standard_dtype_tolerance(dtype)
    torch.testing.assert_close(y_oop, y_ref, rtol=rtol, atol=atol)
    assert y_disjoint is out_view
    assert torch.isnan(backing[..., hidden_dim:]).all()
    assert torch.equal(y_disjoint, y_oop)
    assert y_inplace is x_inplace
    assert torch.equal(y_inplace, y_oop)


@pytest.mark.gpu
@_gpu
def test_mhc_exceeds_65535_tokens() -> None:
    """Verify mhc_prepare + in-place stream_step handle >65,535 tokens with int64 offsets."""
    torch.manual_seed(1600)
    device = torch.device("cuda")
    rows, num_streams, hidden_dim = 70_000, 4, 64
    sample = [0, 1, 32_767, 65_534, 65_535, 65_536, 69_998, 69_999]
    x = torch.randn(rows, num_streams, hidden_dim, device=device, dtype=_BF16) * 0.25
    w = torch.randn(24, num_streams * hidden_dim, device=device, dtype=_FP32) * 0.02
    branch = torch.randn(rows, hidden_dim, device=device, dtype=_BF16) * 0.25

    with torch.inference_mode():
        (branch_in, h_res, h_post), prep_launches = record_triton_launches(
            partial(mhc_prepare, x, w)
        )
        x_mut = x.clone()
        combined, comb_launches = record_triton_launches(
            partial(stream_step, x_mut, branch, h_res, h_post, out=x_mut)
        )
        ref_in, ref_res, ref_post = mhc_prepare_reference(x[sample], w)
        ref_comb = stream_step_reference(x[sample], branch[sample], ref_res, ref_post)

    assert prep_launches == ["mhc_rms_proj_kernel", "mhc_sinkhorn_kernel", "stream_combine_kernel"]
    assert comb_launches == ["stream_step_kernel"]
    _assert_close((branch_in[sample], combined[sample]), (ref_in, ref_comb), rtol=1e-2, atol=1e-2)
    _assert_close((h_res[sample], h_post[sample]), (ref_res, ref_post), rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("device", _DEVICES)
def test_mhc_strided_and_folded(device: str) -> None:
    torch.manual_seed(1700)
    g, h = 4, 256
    flat_dim, out_dim = g * h, g * (g + 2)
    w_raw = torch.randn(out_dim, flat_dim, device=device, dtype=_FP32) * 0.02
    nw = torch.randn(flat_dim, device=device, dtype=_FP32) * 0.1 + 1.0
    alphas = torch.cat(
        [
            torch.full((g,), 0.05, device=device),
            torch.full((g,), 0.07, device=device),
            torch.full((g * g,), 0.1, device=device),
        ]
    )
    w_folded = w_raw * alphas[:, None] * nw[None, :]
    bias = torch.randn(out_dim, device=device, dtype=_FP32) * 0.1

    x_s = torch.randn(2, 8, g, h, device=device, dtype=_BF16)[:, ::2]
    b_s = torch.randn(2, 8, h, device=device, dtype=_BF16)[:, ::2]
    with torch.inference_mode():
        bi_s, hr_s, hp_s = mhc_prepare(x_s, w_folded, bias)
        x_f = x_s.float().reshape(2, 4, flat_dim)
        x_norm = x_f * torch.rsqrt(x_f.square().mean(dim=-1, keepdim=True) + 1e-6) * nw
        phi = torch.matmul(x_norm, w_raw.T) * alphas + bias
        ref_pre = torch.sigmoid(phi[..., :g])
        ref_hp_s = 2.0 * torch.sigmoid(phi[..., g : 2 * g])
        res_logits = phi[..., 2 * g :].reshape(2, 4, g, g)
        ref_hr_s = torch.softmax(res_logits, dim=-1) + 1e-6
        ref_hr_s = ref_hr_s / (ref_hr_s.sum(dim=-2, keepdim=True) + 1e-6)
        for _ in range(19):
            ref_hr_s = ref_hr_s / (ref_hr_s.sum(dim=-1, keepdim=True) + 1e-6)
            ref_hr_s = ref_hr_s / (ref_hr_s.sum(dim=-2, keepdim=True) + 1e-6)
        ref_bi_s = (ref_pre.unsqueeze(-1) * x_s.float()).sum(dim=-2).to(x_s.dtype)
        torch.testing.assert_close(bi_s, ref_bi_s, rtol=1e-2, atol=1e-2)
        _assert_close((hr_s, hp_s), (ref_hr_s, ref_hp_s), rtol=1e-3, atol=1e-3)
        x_s_clone = x_s.clone()
        torch.testing.assert_close(
            stream_step(x_s_clone, b_s, hr_s, hp_s, out=x_s_clone),
            stream_step_reference(x_s, b_s, hr_s, hp_s),
            rtol=1e-2,
            atol=1e-2,
        )

        # 2-D single-token input with sinkhorn_eps=0.0 and zeroed res weights.
        x_2d, b_1d = x_s[0, 0].contiguous(), b_s[0, 0].contiguous()
        w_zero = w_folded.clone()
        w_zero[2 * g :] = 0.0
        got_2d = mhc_prepare(x_2d, w_zero, sinkhorn_eps=0.0)
        ref_2d = mhc_prepare_reference(x_2d, w_zero, sinkhorn_eps=0.0)
        torch.testing.assert_close(got_2d[0], ref_2d[0], rtol=1e-2, atol=1e-2)
        _assert_close(got_2d[1:], ref_2d[1:], rtol=1e-3, atol=1e-3)
        x_2d_mut = x_2d.clone()
        torch.testing.assert_close(
            stream_step(x_2d_mut, b_1d, got_2d[1], got_2d[2], out=x_2d_mut),
            stream_step_reference(x_2d, b_1d, got_2d[1], got_2d[2]),
            rtol=1e-2,
            atol=1e-2,
        )


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    ("sinkhorn_mode", "sinkhorn_eps", "sinkhorn_iters"),
    [
        pytest.param("softmax_row_col", 1e-6, 20, id="row-col-1e-6-k20"),
        pytest.param("softmax_row_col", 1e-12, 20, id="row-col-1e-12-k20"),
        pytest.param("softmax_col_row", 1e-12, 20, id="col-row-1e-12-k20"),
        pytest.param("softmax_col_row", 1e-6, 20, id="col-row-1e-6-k20"),
        pytest.param("softmax_row_col", 1e-12, 1, id="row-col-k1"),
        pytest.param("softmax_col_row", 1e-12, 1, id="col-row-k1"),
        pytest.param("softmax_row_col", 0.0, 20, id="row-col-eps0-k20"),
        pytest.param("softmax_col_row", 0.0, 20, id="col-row-eps0-k20"),
    ],
)
@pytest.mark.parametrize("num_streams", [3, 4, 5], ids=["g3", "g4", "g5"])
def test_mhc_prepare_sinkhorn_modes_and_extreme_logits(
    device: str,
    sinkhorn_mode: SinkhornMode,
    sinkhorn_eps: float,
    sinkhorn_iters: int,
    num_streams: int,
) -> None:
    """Verify both Sinkhorn modes against upstream formulas on peaked and non-pow2 inputs."""
    torch.manual_seed(1705 + num_streams * 17 + sinkhorn_iters)
    hidden_dim = 64
    flat_dim, out_dim = num_streams * hidden_dim, num_streams * (num_streams + 2)
    rows = 37  # non-power-of-2 batch exercises tail s_mask lanes alongside padded g_mask lanes

    # Construct exact per-token logits via controlled FP32 projection + bias across four regimes:
    # moderate spread (std=3), column-collapsed (col0+=30), row-shifted (row0+=30), large (std=15).
    x = torch.randn(rows, num_streams, hidden_dim, device=device, dtype=_FP32)
    w = torch.randn(out_dim, flat_dim, device=device, dtype=_FP32) * (3.0 / math.sqrt(flat_dim))
    regimes: list[tuple[torch.Tensor, torch.Tensor]] = [
        (w, torch.randn(out_dim, device=device, dtype=_FP32) * 0.5),  # std ~ 3
        (w * 5.0, torch.randn(out_dim, device=device, dtype=_FP32) * 2.0),  # std ~ 15
    ]
    col0_bias = torch.zeros(num_streams, num_streams, device=device, dtype=_FP32)
    col0_bias[:, 0] = 30.0
    row0_bias = torch.zeros(num_streams, num_streams, device=device, dtype=_FP32)
    row0_bias[0, :] = 30.0
    for mat_bias in (col0_bias, row0_bias):
        b = torch.zeros(out_dim, device=device, dtype=_FP32)
        b[2 * num_streams :] = mat_bias.reshape(-1)
        regimes.append((w * 0.3, b))

    # Zero-eps Sinkhorn divides by raw column/row sums (which can vanish on std=15 / col0+=30),
    # so for eps=0.0 exercise well-conditioned logits (std=3) + row-shifted (row0+=30) to verify
    # masked-lane NaN hygiene on non-power-of-2 num_streams (G=3, 5).
    active_regimes = (regimes[0], regimes[3]) if sinkhorn_eps == 0.0 else regimes
    for w_case, b_case in active_regimes:
        with torch.inference_mode():
            (got_in, got_res, got_post), launches = record_triton_launches(
                partial(
                    mhc_prepare,
                    x,
                    w_case,
                    b_case,
                    sinkhorn_iters=sinkhorn_iters,
                    sinkhorn_eps=sinkhorn_eps,
                    sinkhorn_mode=sinkhorn_mode,
                )
            )
            ref_in, ref_res, ref_post = mhc_prepare_reference(
                x,
                w_case,
                b_case,
                sinkhorn_iters=sinkhorn_iters,
                sinkhorn_eps=sinkhorn_eps,
                sinkhorn_mode=sinkhorn_mode,
            )

        assert launches == ["mhc_rms_proj_kernel", "mhc_sinkhorn_kernel", "stream_combine_kernel"]
        assert torch.isfinite(got_res).all()
        torch.testing.assert_close(got_in, ref_in, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(got_post, ref_post, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(got_res, ref_res, rtol=2e-4, atol=2e-4)

        # Cross-check verbatim upstream Sinkhorn definitions (DeepSeek-V4/GLM-5 vs MAGI-2).
        x_flat = x.reshape(rows, flat_dim)
        phi = (x_flat * torch.rsqrt(x_flat.square().mean(dim=-1, keepdim=True) + 1e-6)) @ w_case.T
        res_logits = (phi + b_case)[:, 2 * num_streams :].reshape(rows, num_streams, num_streams)
        if sinkhorn_mode == "softmax_col_row":
            expected = torch.softmax(res_logits, dim=-1) + sinkhorn_eps
            for _ in range(sinkhorn_iters):
                expected = expected / (expected.sum(dim=-2, keepdim=True) + sinkhorn_eps)
                expected = expected / (expected.sum(dim=-1, keepdim=True) + sinkhorn_eps)
        else:
            expected = torch.softmax(res_logits, dim=-1) + sinkhorn_eps
            expected = expected / (expected.sum(dim=-2, keepdim=True) + sinkhorn_eps)
            for _ in range(sinkhorn_iters - 1):
                expected = expected / (expected.sum(dim=-1, keepdim=True) + sinkhorn_eps)
                expected = expected / (expected.sum(dim=-2, keepdim=True) + sinkhorn_eps)
        torch.testing.assert_close(got_res, expected, rtol=2e-4, atol=2e-4)

        # Exact terminal marginal invariant holds once all columns/rows lift above O(eps)
        # (for k=1 softmax_row_col, an extreme std=15 column with sum ~ G*eps normalizes to
        # G/(G+1) before iteration 2 lifts it to O(1)).
        if sinkhorn_iters > 1 or sinkhorn_mode == "softmax_col_row":
            last_dim = -1 if sinkhorn_mode == "softmax_col_row" else -2
            ones = torch.ones((rows, num_streams), device=device, dtype=_FP32)
            torch.testing.assert_close(got_res.sum(dim=last_dim), ones, rtol=1e-4, atol=1e-4)

    # Confirm the two modes are genuinely distinct on moderate-spread inputs (std ~ 3).
    if sinkhorn_iters == 20 and num_streams == 4 and sinkhorn_eps == 1e-12:
        w_mod, b_mod = regimes[0]
        with torch.inference_mode():
            _, hr_rc, _ = mhc_prepare(
                x, w_mod, b_mod, sinkhorn_eps=1e-12, sinkhorn_mode="softmax_row_col"
            )
            _, hr_cr, _ = mhc_prepare(
                x, w_mod, b_mod, sinkhorn_eps=1e-12, sinkhorn_mode="softmax_col_row"
            )
        assert (hr_rc - hr_cr).abs().max().item() > 1e-3


@pytest.mark.parametrize("device", _DEVICES)
def test_mhc_fp16_large_fp32_weights_and_autograd(device: str) -> None:
    """Verify FP16 inputs with >65,504 FP32 weights stay finite and mHC autograd works."""
    x = torch.ones((2, 4, 64), device=device, dtype=_FP16)
    w = torch.full((24, 256), 100_000.0, device=device, dtype=_FP32)
    with torch.inference_mode():
        bi, hr, hp = mhc_prepare(x, w)
        ref_bi, ref_hr, ref_hp = mhc_prepare_reference(x, w)
    torch.testing.assert_close(bi, ref_bi, rtol=2e-3, atol=2e-3)
    _assert_close((hr, hp), (ref_hr, ref_hp), rtol=1e-4, atol=1e-4)

    for mode in ("softmax_row_col", "softmax_col_row"):
        torch.manual_seed(1710)
        xg = torch.randn(3, 4, 64, device=device, dtype=_FP32, requires_grad=True)
        wg = (torch.randn(24, 256, device=device, dtype=_FP32) * 0.02).requires_grad_(True)
        bias_g = torch.randn(24, device=device, dtype=_FP32, requires_grad=True)
        bg = torch.randn(3, 64, device=device, dtype=_FP32, requires_grad=True)
        bi_g, hr_g, hp_g = mhc_prepare(xg, wg, bias_g, sinkhorn_mode=mode)
        stream_step(xg, bg + bi_g, hr_g, hp_g).sum().backward()
        _assert_grads_finite(xg, wg, bias_g, bg)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("sinkhorn_mode", ["softmax_row_col", "softmax_col_row"])
def test_mhc_compile_and_cudagraph(device: str, sinkhorn_mode: SinkhornMode) -> None:
    torch.manual_seed(1750)
    g, h = 4, 256
    w = torch.randn(g * (g + 2), g * h, device=device, dtype=_FP32) * 0.02
    bias = torch.randn(g * (g + 2), device=device, dtype=_FP32) * 0.1

    def _step_fn(
        x_in: torch.Tensor, br_in: torch.Tensor, w_in: torch.Tensor, bias_in: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bi, hr, hp = mhc_prepare(x_in, w_in, bias_in, sinkhorn_mode=sinkhorn_mode)
        oop = stream_step(x_in, br_in, hr, hp)
        stream_step(x_in, br_in, hr, hp, out=x_in)
        return bi, oop

    with _single_frame_compile(_step_fn) as compiled, torch.inference_mode():
        for rows in (3, 19):
            xc = torch.randn(rows, g, h, device=device, dtype=_BF16)
            xc_orig = xc.clone()
            brc = torch.randn(rows, h, device=device, dtype=_BF16)
            bi_c, oop_c = compiled(xc, brc, w, bias)
            ref_bi, ref_hr, ref_hp = mhc_prepare_reference(
                xc_orig, w, bias, sinkhorn_mode=sinkhorn_mode
            )
            ref_comb = stream_step_reference(xc_orig, brc, ref_hr, ref_hp)
            _assert_close((bi_c, oop_c, xc), (ref_bi, ref_comb, ref_comb), rtol=1e-2, atol=1e-2)

    with torch.inference_mode():
        gx = torch.randn(8, g, h, device=device, dtype=_BF16)
        gb = torch.randn(8, h, device=device, dtype=_BF16)
        nx, nb = torch.randn_like(gx), torch.randn_like(gb)

        def _cap() -> torch.Tensor:
            g_bi, g_hr, g_hp = mhc_prepare(gx, w, bias, sinkhorn_mode=sinkhorn_mode)
            stream_step(gx, gb, g_hr, g_hp, out=gx)
            return g_bi

        g_bi = _graph_replay(
            _cap,
            [(gx, nx), (gb, nb)],
            warmup=partial(mhc_prepare, gx.clone(), w, bias, sinkhorn_mode=sinkhorn_mode),
        )
        ref_bi_g, ref_hr_g, ref_hp_g = mhc_prepare_reference(
            nx, w, bias, sinkhorn_mode=sinkhorn_mode
        )
        _assert_close(
            (g_bi, gx),
            (ref_bi_g, stream_step_reference(nx, nb, ref_hr_g, ref_hp_g)),
            rtol=1e-2,
            atol=1e-2,
        )


@pytest.mark.gpu
@_gpu
@_multi_gpu
def test_mhc_non_current_gpu_device() -> None:
    """Verify mhc_prepare, stream_combine, and stream_step run on cuda:1 while cuda:0 is active."""
    torch.cuda.set_device(0)
    dev1 = torch.device("cuda:1")
    x = torch.randn(8, 4, 128, device=dev1, dtype=_BF16)
    w = torch.randn(24, 512, device=dev1, dtype=_FP32) * 0.02
    br = torch.randn(8, 128, device=dev1, dtype=_BF16)
    h_pre = torch.full((4,), 0.25, device=dev1, dtype=_FP32)
    with torch.inference_mode():
        bi, hr, hp = mhc_prepare(x, w)
        y, rc = stream_step(x, br, hr, hp), stream_combine(x, h_pre)
        ref_bi, ref_hr, ref_hp = mhc_prepare_reference(x, w)
        ref_y = stream_step_reference(x, br, ref_hr, ref_hp)
        ref_rc = stream_combine_reference(x, h_pre)
    assert bi.device == y.device == rc.device == dev1
    _assert_close((bi, y, rc), (ref_bi, ref_y, ref_rc), rtol=1e-2, atol=1e-2)


def test_mhc_meta_fake_and_empty() -> None:
    def _trace(dev: str, lead: tuple[int, ...]) -> None:
        mx = torch.empty((*lead, 4, 128), device=dev, dtype=_BF16)
        mw = torch.empty((24, 512), device=dev, dtype=_FP32)
        mb = torch.empty((*lead, 128), device=dev, dtype=_BF16)
        m_pre = torch.empty((4,), device=dev, dtype=_FP32)
        m_nw = torch.empty((128,), device=dev, dtype=_BF16)
        m_in, m_res, m_post = mhc_prepare(mx, mw)
        assert (m_in.shape, m_in.dtype, m_in.device.type) == ((*lead, 128), _BF16, dev)
        assert (m_res.shape, m_res.dtype, m_post.shape, m_post.dtype) == (
            (*lead, 4, 4),
            _FP32,
            (*lead, 4),
            _FP32,
        )
        m_sc = stream_combine(mx, m_pre, norm=Norm.rms(m_nw, eps=1e-5))
        assert (m_sc.shape, m_sc.dtype, m_sc.device.type) == ((*lead, 128), _BF16, dev)
        assert stream_step(mx, mb, m_res, m_post, out=mx) is mx
        m_u, m_r, m_a = stream_step(
            mx,
            mb,
            m_res if dev == "cuda" else m_pre,
            m_post,
            m_pre,
            norm=Norm.rms(m_nw, eps=1e-5),
            h_pre_aux=m_pre,
            norm_aux=Norm.rms(m_nw, eps=1e-5),
            out=mx,
        )
        assert m_u is mx
        assert m_r.shape == m_a.shape == (*lead, 128)

    _trace("meta", (2, 5))
    with FakeTensorMode():
        _trace("cuda", (3,))

    xe = torch.empty((0, 4, 64), dtype=_FP32, requires_grad=True)
    we = torch.randn((24, 256), dtype=_FP32, requires_grad=True)
    be = torch.empty((0, 64), dtype=_FP32, requires_grad=True)
    hpre_e = torch.randn((4,), dtype=_FP32, requires_grad=True)
    nw_e = torch.randn((64,), dtype=_FP32, requires_grad=True)
    bi_e, hr_e, hp_e = mhc_prepare_reference(xe, we)
    out_e, r_e = stream_step_reference(xe, be + bi_e, hr_e, hp_e, hpre_e, norm=Norm.rms(nw_e))
    assert (out_e.shape, r_e.shape) == ((0, 4, 64), (0, 64))
    (out_e.sum() + r_e.sum()).backward()
    for t in (xe, we, be, hpre_e, nw_e):
        assert t.grad is not None


def test_mhc_and_stream_validation_aliasing_and_cpu_rejection() -> None:
    cx, cw, cb = (
        torch.randn(4, 4, 64, dtype=_BF16),
        torch.randn(24, 256),
        torch.randn(4, 64, dtype=_BF16),
    )
    chr_, chp, chpre = torch.randn(4, 4, 4), torch.randn(4, 4), torch.randn(4)
    cnw = torch.randn(64, dtype=_BF16)
    cout, buf = torch.full_like(cx, 7.0), torch.randn(6, 4, 64, dtype=_BF16)
    cout_orig, buf_orig = cout.clone(), buf.clone()
    bcast = torch.randn(1, 4, 64, dtype=_BF16).expand(4, 4, 64)
    overlap = torch.randn(256, dtype=_BF16).as_strided((4, 4, 64), (1, 1, 1))
    cpu_msg = "requires a supported CUDA or ROCm GPU"

    for match, fn in (
        (cpu_msg, partial(mhc_prepare, cx, cw)),
        (cpu_msg, partial(stream_combine, cx, chpre, norm=Norm.rms(cnw))),
        (cpu_msg, partial(stream_step, cx, cb, chr_, chp, out=cout)),
        ("weight shape", partial(mhc_prepare, cx, torch.randn(23, 256))),
        ("bias shape", partial(mhc_prepare, cx, cw, torch.randn(23))),
        ("bias dtype must match", partial(mhc_prepare, cx, cw, torch.randn(24, dtype=_FP16))),
        ("norm_eps must be finite and positive", partial(mhc_prepare, cx, cw, norm_eps=0.0)),
        ("sinkhorn_iters must be >= 1", partial(mhc_prepare, cx, cw, sinkhorn_iters=0)),
        ("sinkhorn_eps must be non-negative", partial(mhc_prepare, cx, cw, sinkhorn_eps=-1e-6)),
        (
            "sinkhorn_mode must be one of",
            partial(mhc_prepare, cx, cw, sinkhorn_mode="exp_row_col"),  # type: ignore[arg-type]
        ),
        (
            "sinkhorn_mode must be one of",
            partial(mhc_prepare, cx, cw, sinkhorn_mode=[]),  # type: ignore[arg-type]
        ),
        ("post_scale must be a finite float", partial(mhc_prepare, cx, cw, post_scale=math.nan)),
        ("h_pre shape", partial(stream_combine, cx, torch.randn(3))),
        (r"does not support Norm\.layer", partial(stream_combine, cx, chpre, norm=Norm.layer(cnw))),
        (
            "does not support gated Norm",
            partial(stream_combine, cx, chpre, norm=Norm.rms(cnw, gate=cb)),
        ),
        (
            r"norm\.weight must have shape",
            partial(stream_combine, cx, chpre, norm=Norm.rms(torch.randn(4, 64, dtype=_BF16))),
        ),
        (
            "stream_step norm requires h_pre",
            partial(stream_step, cx, cb, None, chp, norm=Norm.rms(cnw)),
        ),
        (
            "stream_step h_pre_aux requires h_pre",
            partial(stream_step, cx, cb, None, chp, h_pre_aux=chpre),
        ),
        (
            "stream_step norm_aux requires h_pre_aux",
            partial(stream_step, cx, cb, None, chp, chpre, norm_aux=Norm.rms(cnw)),
        ),
        ("h_res shape", partial(stream_step, cx, cb, torch.randn(4, 3), chp)),
        (
            "disjoint from streams or an identical full alias",
            partial(stream_step, buf[:4], cb, chr_, chp, out=buf[1:5]),
        ),
        (
            "must not alias or overlap branch_out",
            partial(stream_step, cx, buf[:4, 0, :], chr_, chp, out=buf[:4]),
        ),
        (
            r"must not alias or overlap norm\.weight",
            partial(
                stream_step, cx, cb, None, chp, chpre, norm=Norm.rms(buf[0, 0, :]), out=buf[:4]
            ),
        ),
        ("internally overlapping strides", partial(stream_step, cx, cb, chr_, chp, out=bcast)),
        ("internally overlapping strides", partial(stream_step, cx, cb, chr_, chp, out=overlap)),
    ):
        _expect_err(match, fn)

    assert torch.equal(cout, cout_orig)
    assert torch.equal(buf, buf_orig)
    _expect_err(
        "autograd",
        partial(
            stream_step, cx.float().requires_grad_(True), cb.float(), chr_, chp, out=cout.float()
        ),
        RuntimeError,
    )


# ---------------------------------------------------------------------------
# stream_combine & stream_step: Wide Residual, Shortcut MoE, static/dynamic
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    ("dtype", "static_weights", "num_streams", "hidden_dim", "norm_mode"),
    [
        pytest.param(_BF16, True, 3, 3072, "none", id="bf16-static-g3-none"),
        pytest.param(_FP16, False, 3, 3072, "none", id="fp16-tok-g3-none"),
        pytest.param(_BF16, False, 3, 3072, "rms", id="bf16-tok-g3-rms"),
        pytest.param(_FP32, True, 3, 3072, "rms", id="fp32-static-g3-rms"),
        pytest.param(_BF16, True, 3, 3072, "rms-offset", id="bf16-static-g3-off"),
        pytest.param(_FP16, False, 3, 3072, "rms-offset", id="fp16-tok-g3-off"),
        pytest.param(_FP32, False, 3, 3072, "rms-weightless", id="fp32-tok-g3-wl"),
        pytest.param(_BF16, True, 3, 3072, "rms-weightless", id="bf16-static-g3-wl"),
        pytest.param(_FP16, True, 12, 256, "rms", id="fp16-static-g12-rms"),
        pytest.param(_FP32, False, 12, 256, "rms", id="fp32-tok-g12-rms"),
        pytest.param(_BF16, False, 3, 9216, "rms", id="bf16-tok-h9216-rms"),
        pytest.param(_FP16, True, 3, 9216, "rms", id="fp16-static-h9216-rms"),
    ],
)
def test_stream_combine_matches_reference(
    device: str,
    dtype: torch.dtype,
    static_weights: bool,
    num_streams: int,
    hidden_dim: int,
    norm_mode: str,
) -> None:
    torch.manual_seed(1800 + num_streams * 37 + hidden_dim)
    batch, seq = 2, 5
    streams = torch.randn(batch, seq, num_streams, hidden_dim, device=device, dtype=dtype) * 0.25
    h_pre = torch.sigmoid(
        torch.randn((num_streams,) if static_weights else (batch, seq, num_streams), device=device)
    )
    if norm_mode == "none":
        norm_cfg: Norm | None = None
    elif norm_mode == "rms-weightless":
        norm_cfg = Norm.rms(eps=1e-5)
    elif norm_mode == "rms-offset":
        norm_cfg = Norm.rms(
            torch.randn(hidden_dim, device=device, dtype=dtype) * 0.1, eps=1e-5, weight_offset=1.0
        )
    else:
        norm_cfg = Norm.rms(
            torch.randn(hidden_dim, device=device, dtype=dtype) * 0.1 + 1.0, eps=1e-5
        )

    with torch.inference_mode():
        y, launches = record_triton_launches(partial(stream_combine, streams, h_pre, norm=norm_cfg))
        y_ref = stream_combine_reference(streams, h_pre, norm=norm_cfg)

    expected = (
        ["stream_combine_kernel"]
        if norm_cfg is None
        else ["stream_combine_norm_kernel"]
        if hidden_dim <= 8192
        else ["stream_combine_kernel", "rms_norm_kernel"]
    )
    assert launches == expected
    rtol, atol = standard_dtype_tolerance(dtype)
    torch.testing.assert_close(y, y_ref, rtol=rtol, atol=atol)


def _make_h_res(
    res_variant: str, tokens: int, num_streams: int, device: str
) -> torch.Tensor | None:
    if res_variant == "identity":
        return None
    if res_variant == "static-diag":
        return 1.0 - 0.1 * torch.sigmoid(torch.randn(num_streams, device=device))
    if res_variant == "token-diag":
        return 1.0 - 0.1 * torch.sigmoid(torch.randn(tokens, num_streams, 1, device=device))
    if res_variant == "static-full":
        return torch.softmax(torch.randn(num_streams, num_streams, device=device), dim=-1)
    return torch.softmax(torch.randn(tokens, num_streams, num_streams, device=device), dim=-1)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    ("dtype", "res_variant", "read_variant"),
    [
        pytest.param(_BF16, "identity", "none", id="bf16-id-none"),
        pytest.param(_FP16, "identity", "single-norm", id="fp16-id-snorm"),
        pytest.param(_FP32, "identity", "dual-mixed", id="fp32-id-dmixed"),
        pytest.param(_BF16, "static-diag", "single-raw", id="bf16-sdiag-sraw"),
        pytest.param(_FP16, "static-diag", "dual-norm", id="fp16-sdiag-dnorm"),
        pytest.param(_FP32, "static-diag", "none", id="fp32-sdiag-none"),
        pytest.param(_BF16, "token-diag", "single-norm", id="bf16-tdiag-snorm"),
        pytest.param(_FP16, "token-diag", "dual-mixed", id="fp16-tdiag-dmixed"),
        pytest.param(_FP32, "token-diag", "single-raw", id="fp32-tdiag-sraw"),
        pytest.param(_BF16, "static-full", "dual-norm", id="bf16-sfull-dnorm"),
        pytest.param(_FP16, "static-full", "none", id="fp16-sfull-none"),
        pytest.param(_FP32, "static-full", "single-norm", id="fp32-sfull-snorm"),
        pytest.param(_BF16, "token-full", "dual-mixed", id="bf16-tfull-dmixed"),
        pytest.param(_FP16, "token-full", "single-raw", id="fp16-tfull-sraw"),
        pytest.param(_FP32, "token-full", "dual-norm", id="fp32-tfull-dnorm"),
    ],
)
def test_stream_step_all_modes_and_shortcut_moe(
    device: str, dtype: torch.dtype, res_variant: str, read_variant: str
) -> None:
    """Verify all h_res modes (incl. T==G==3 MTP verify) and single/dual-read RMSNorm parity."""
    torch.manual_seed(1900 + hash((res_variant, read_variant)) % 1000)
    tokens, g, h = 3, 3, 3072
    streams = torch.randn(tokens, g, h, device=device, dtype=dtype) * 0.25
    branch_out = torch.randn(tokens, h, device=device, dtype=dtype) * 0.25
    h_res = _make_h_res(res_variant, tokens, g, device)
    h_post_shape = (
        (g,) if res_variant in ("identity", "static-diag", "static-full") else (tokens, g)
    )
    h_post = 2.0 * torch.sigmoid(torch.randn(h_post_shape, device=device))
    h_pre = None if read_variant == "none" else torch.sigmoid(torch.randn(g, device=device))
    h_pre_aux = (
        torch.sigmoid(torch.randn(g, device=device))
        if read_variant in ("dual-norm", "dual-mixed")
        else None
    )
    norm_main = (
        Norm.rms(torch.randn(h, device=device, dtype=dtype) * 0.1 + 1.0, eps=1e-5)
        if read_variant in ("single-norm", "dual-norm")
        else None
    )
    norm_aux = (
        Norm.rms(
            torch.randn(h, device=device, dtype=dtype) * 0.1 + 1.0, eps=1e-5, weight_offset=1.0
        )
        if read_variant in ("dual-norm", "dual-mixed")
        else None
    )
    kw: dict[str, Any] = {"norm": norm_main, "h_pre_aux": h_pre_aux, "norm_aux": norm_aux}

    with torch.inference_mode():
        streams_in = streams.clone()
        res_out, launches = record_triton_launches(
            partial(stream_step, streams_in, branch_out, h_res, h_post, h_pre, out=streams_in, **kw)
        )
        ref_out = stream_step_reference(streams, branch_out, h_res, h_post, h_pre, **kw)

    norm_count = int(norm_main is not None) + int(norm_aux is not None)
    expected = (
        ["stream_step_kernel"]
        if norm_count == 0
        else ["stream_step_kernel"] + ["rms_norm_kernel"] * norm_count
        if res_variant in ("static-full", "token-full")
        else ["stream_step_norm_kernel"]
    )
    assert launches == expected
    rtol, atol = standard_dtype_tolerance(dtype)
    _assert_close(res_out, ref_out, rtol=rtol, atol=atol)
    updated = res_out if isinstance(res_out, torch.Tensor) else res_out[0]
    assert updated is streams_in
    if read_variant in ("single-raw", "single-norm"):
        assert isinstance(res_out, tuple)
        assert h_pre is not None
        torch.testing.assert_close(
            res_out[1], stream_combine(updated, h_pre, norm=norm_main), rtol=rtol, atol=atol
        )


@pytest.mark.parametrize("device", _DEVICES)
def test_stream_step_wide_two_pass_and_autograd(device: str) -> None:
    torch.manual_seed(1950)
    streams = torch.randn(2, 3, 9216, device=device, dtype=_BF16) * 0.25
    branch = torch.randn(2, 9216, device=device, dtype=_BF16) * 0.25
    h_res = torch.tensor([0.95, 0.98, 0.99], device=device)
    h_post = torch.tensor([0.5, 0.3, 0.2], device=device)
    h_pre = torch.tensor([0.4, 0.35, 0.25], device=device)
    h_aux = torch.tensor([0.2, 0.5, 0.3], device=device)
    kw: dict[str, Any] = {
        "norm": Norm.rms(torch.randn(9216, device=device, dtype=_BF16) * 0.1 + 1.0, eps=1e-5),
        "h_pre_aux": h_aux,
        "norm_aux": Norm.rms(eps=1e-5),
    }
    with torch.inference_mode():
        s_in = streams.clone()
        res_9k, launches = record_triton_launches(
            partial(stream_step, s_in, branch, h_res, h_post, h_pre, out=s_in, **kw)
        )
        ref_9k = stream_step_reference(streams, branch, h_res, h_post, h_pre, **kw)
    assert launches == ["stream_step_kernel", "rms_norm_kernel", "rms_norm_kernel"]
    _assert_close(res_9k, ref_9k, rtol=1e-2, atol=1e-2)

    h_full = torch.softmax(torch.randn(3, 3, device=device), dim=-1)
    norm_256 = Norm.rms(torch.randn(256, device=device, dtype=_BF16) * 0.1 + 1.0, eps=1e-5)

    def _composed(s_in_: torch.Tensor, b_in_: torch.Tensor) -> torch.Tensor:
        return stream_step(s_in_, b_in_, h_full, h_post, h_pre, norm=norm_256, out=s_in_)[1]

    with _single_frame_compile(_composed) as compiled_composed, torch.inference_mode():
        for comp_rows in (5, 11, 3):
            cs = torch.randn(comp_rows, 3, 256, device=device, dtype=_BF16) * 0.25
            cs_ref = cs.clone()
            cb = torch.randn(comp_rows, 256, device=device, dtype=_BF16) * 0.25
            cr = compiled_composed(cs, cb)
            _assert_close(
                (cs, cr),
                stream_step_reference(cs_ref, cb, h_full, h_post, h_pre, norm=norm_256),
                rtol=1e-2,
                atol=1e-2,
            )

    xs = torch.randn(3, 3, 128, device=device, dtype=_FP32, requires_grad=True)
    br = torch.randn(3, 128, device=device, dtype=_FP32, requires_grad=True)
    hr = torch.tensor([0.95, 0.97, 0.99], device=device, requires_grad=True)
    hp = torch.tensor([0.5, 0.3, 0.2], device=device, requires_grad=True)
    hpr = torch.tensor([0.3, 0.4, 0.3], device=device, requires_grad=True)
    hax = torch.tensor([0.2, 0.3, 0.5], device=device, requires_grad=True)
    w1 = torch.randn(128, device=device, dtype=_FP32, requires_grad=True)
    w2 = torch.randn(128, device=device, dtype=_FP32, requires_grad=True)
    c0 = stream_combine(xs, hpr, norm=Norm.rms(w1, eps=1e-5))
    su, sr, sa = stream_step(
        xs,
        br + c0,
        hr,
        hp,
        hpr,
        norm=Norm.rms(w1, eps=1e-5),
        h_pre_aux=hax,
        norm_aux=Norm.rms(w2, eps=1e-5),
    )
    (su.sum() + sr.sum() + sa.sum()).backward()
    _assert_grads_finite(xs, br, hr, hp, hpr, hax, w1, w2)


@pytest.mark.parametrize("device", _DEVICES)
def test_stream_step_2d_and_single_stream_fused_launches(device: str) -> None:
    """Verify 2-D [G, H] diag h_res and G==1 [..., 1, 1] h_res hit fused stream_step_norm_kernel."""
    torch.manual_seed(1970)
    norm_cfg = Norm.rms(torch.randn(256, device=device, dtype=_BF16) * 0.1 + 1.0, eps=1e-5)
    hr2 = torch.tensor([0.95, 0.97, 0.99], device=device)
    hp2 = torch.tensor([0.4, 0.3, 0.3], device=device)
    hpre2 = torch.tensor([0.3, 0.4, 0.3], device=device)

    s2 = torch.randn(3, 256, device=device, dtype=_BF16) * 0.25
    with torch.inference_mode():
        c2, c2_launches = record_triton_launches(partial(stream_combine, s2, hpre2, norm=norm_cfg))
    assert c2_launches == ["stream_combine_norm_kernel"]
    torch.testing.assert_close(
        c2, stream_combine_reference(s2, hpre2, norm=norm_cfg), rtol=1e-2, atol=1e-2
    )

    hp1, hpre1 = torch.tensor([0.5], device=device), torch.tensor([1.0], device=device)
    for s_shape, b_shape, hr, hp, hpr in (
        ((3, 256), (256,), hr2, hp2, hpre2),
        ((4, 1, 256), (4, 256), torch.full((4, 1, 1), 0.98, device=device), hp1, hpre1),
        ((1, 256), (256,), torch.full((1, 1), 0.98, device=device), hp1, hpre1),
    ):
        sg = torch.randn(s_shape, device=device, dtype=_BF16) * 0.25
        bg = torch.randn(b_shape, device=device, dtype=_BF16) * 0.25
        with torch.inference_mode():
            sg_in = sg.clone()
            res_g, launches = record_triton_launches(
                partial(stream_step, sg_in, bg, hr, hp, hpr, norm=norm_cfg, out=sg_in)
            )
            ref_g = stream_step_reference(sg, bg, hr, hp, hpr, norm=norm_cfg)
        assert launches == ["stream_step_norm_kernel"]
        assert isinstance(res_g, tuple)
        assert res_g[0] is sg_in
        _assert_close(res_g, ref_g, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("device", _DEVICES)
def test_stream_step_mistral5_compile_and_cudagraph(device: str) -> None:
    """Verify 1-frame dynamic compile and CUDA Graph replay for Mistral 5 Wide Residual + MoE."""
    torch.manual_seed(1980)
    g, h = 3, 3072
    h_ret = torch.tensor([0.97, 0.98, 0.99], device=device)
    h_post = torch.tensor([0.4, 0.5, 0.6], device=device)
    h_attn = torch.tensor([0.3, 0.4, 0.3], device=device)
    h_sc = torch.tensor([0.2, 0.3, 0.5], device=device)
    attn_norm = Norm.rms(torch.randn(h, device=device, dtype=_BF16) * 0.1 + 1.0, eps=1e-5)
    sc_norm = Norm.rms(torch.randn(h, device=device, dtype=_BF16) * 0.1 + 1.0, eps=1e-5)

    def _boundary(s_in: torch.Tensor, b_in: torch.Tensor) -> tuple[torch.Tensor, ...]:
        init_read = stream_combine(s_in, h_attn, norm=attn_norm)
        _, next_attn, next_sc = stream_step(
            s_in,
            b_in,
            h_ret,
            h_post,
            h_attn,
            norm=attn_norm,
            h_pre_aux=h_sc,
            norm_aux=sc_norm,
            out=s_in,
        )
        return init_read, next_attn, next_sc

    with _single_frame_compile(_boundary) as compiled, torch.inference_mode():
        for rows in (5, 17, 3):
            s = torch.randn(rows, g, h, device=device, dtype=_BF16)
            s_ref = s.clone()
            b = torch.randn(rows, h, device=device, dtype=_BF16) * 0.1
            r0_c, r1_c, r2_c = compiled(s, b)
            r0_e = stream_combine_reference(s_ref, h_attn, norm=attn_norm)
            s_u, r1_e, r2_e = stream_step_reference(
                s_ref, b, h_ret, h_post, h_attn, norm=attn_norm, h_pre_aux=h_sc, norm_aux=sc_norm
            )
            _assert_close((r0_c, s, r1_c, r2_c), (r0_e, s_u, r1_e, r2_e), rtol=1e-2, atol=1e-2)

    for graph_rows in (1, 4):
        with torch.inference_mode():
            gs = torch.randn(graph_rows, g, h, device=device, dtype=_BF16)
            gb = torch.randn(graph_rows, h, device=device, dtype=_BF16) * 0.1
            ns, nb = torch.randn_like(gs), torch.randn_like(gb)
            gr = _graph_replay(
                partial(_boundary, gs, gb),
                [(gs, ns), (gb, nb)],
                warmup=partial(_boundary, gs.clone(), gb),
            )
            ns_ref = ns.clone()
            er = _boundary(ns_ref, nb)
            _assert_close((*gr, gs), (*er, ns_ref), rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("scale_mode", ["identity", "hc_sigmoid"])
@pytest.mark.parametrize("hidden_dim", [2048, 9216], ids=["single-pass", "two-pass"])
def test_hc_prologue_standalone_parity(
    device: str, scale_mode: ResidualScaleMode, hidden_dim: int
) -> None:
    """Verify relocated standalone HC prologue (norm & residual-only) parity."""
    torch.manual_seed(1990 + hidden_dim)
    x = torch.randn(2, hidden_dim, device=device, dtype=_BF16) * 0.5
    res = torch.randn(2, 4, hidden_dim, device=device, dtype=_BF16) * 0.5
    res_ref = res.clone()
    rs = torch.randn(2, 4, device=device, dtype=_BF16) * 0.5
    norm = Norm.rms(
        torch.randn(4, hidden_dim, device=device, dtype=_BF16) * 0.1, eps=1e-6, weight_offset=1.0
    )

    with torch.inference_mode():
        y, launches = record_triton_launches(
            partial(
                apply_hc_prologue_standalone,
                x,
                HcPrologue(
                    residual=res, residual_scale=rs, residual_scale_mode=scale_mode, norm=norm
                ),
            )
        )
        y_ref = hc_prologue_reference(
            x, residual=res_ref, residual_scale=rs, residual_scale_mode=scale_mode, norm=norm
        )
    assert launches == ["hc_prologue_kernel"]
    _assert_close((y, res), (y_ref, res_ref), rtol=1e-2, atol=1e-2)

    res2, res2_ref = res.clone(), res.clone()
    with torch.inference_mode():
        ret = apply_hc_prologue_standalone(
            x,
            HcPrologue(residual=res2, residual_scale=rs, residual_scale_mode=scale_mode, norm=None),
        )
        apply_hc_residual_combine_reference(
            x, res2_ref, residual_scale=rs, residual_scale_mode=scale_mode
        )
    assert ret is res2
    torch.testing.assert_close(res2, res2_ref, rtol=1e-2, atol=1e-2)


# ---------------------------------------------------------------------------
# hc_prepare (dense): parity, down_scale, splitk1, numeric boundaries, compile
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    ("shape", "dtype", "with_inj", "with_bias", "act", "dscale"),
    [
        pytest.param((1, 4, 2048, 256), _BF16, True, False, "silu", None, id="qwen4-m1-inj"),
        pytest.param((4, 4, 2048, 256), _BF16, True, True, "silu", None, id="qwen4-m4-bias"),
        pytest.param((16, 4, 2560, 256), _BF16, False, False, None, None, id="qwen4-27b-m16"),
        pytest.param((32, 4, 512, 128), _FP16, True, True, "silu", None, id="m32-fp16"),
        pytest.param((64, 4, 512, 128), _BF16, True, True, "silu", None, id="prefill-m64"),
        pytest.param((128, 4, 512, 128), _BF16, True, True, "silu", None, id="prefill-m128"),
        pytest.param((1, 4, 256, 384), _BF16, True, True, "silu", None, id="m1-rank384"),
        pytest.param((5, 4, 256, 384), _BF16, True, True, "silu", None, id="m5-rank384"),
        pytest.param((1, 3, 192, 96), _FP16, True, True, "silu", None, id="m1-g3-fp16"),
        pytest.param((7, 3, 192, 96), _BF16, True, False, "silu", None, id="m7-g3"),
        pytest.param((1, 1, 128, 64), _BF16, True, True, "silu", None, id="m1-g1"),
        pytest.param((3, 6, 128, 48), _BF16, False, True, "silu", None, id="m3-g6"),
        pytest.param((1, 4, 256, 64), _FP32, True, True, "silu", None, id="m1-fp32"),
        pytest.param((4, 4, 256, 64), _FP32, True, False, None, None, id="m4-fp32-ref"),
        pytest.param((1, 4, 256, 64), _BF16, True, True, "silu", 0.25, id="dscale-bf16-m1-q"),
        pytest.param((1, 4, 256, 64), _FP16, True, True, "silu", 0.0, id="dscale-fp16-m1-0"),
        pytest.param((1, 4, 256, 64), _BF16, True, True, "silu", -0.5, id="dscale-bf16-m1-neg"),
        pytest.param((4, 4, 256, 64), _BF16, True, True, "silu", 0.25, id="dscale-bf16-tc-q"),
        pytest.param((4, 4, 256, 64), _FP16, True, True, "silu", -0.5, id="dscale-fp16-tc-neg"),
        pytest.param((512, 4, 256, 64), _BF16, True, True, "silu", 0.0, id="dscale-bf16-pf-0"),
        pytest.param((512, 4, 256, 64), _FP16, True, True, "silu", 0.25, id="dscale-fp16-pf-q"),
        pytest.param((544, 4, 256, 64), _BF16, True, True, "silu", None, id="prefill-m544-bf16"),
        pytest.param((4, 2, 32, 16), _BF16, True, True, "silu", 0.25, id="splitk1-bf16-silu"),
        pytest.param((4, 2, 32, 16), _BF16, True, True, None, 0.25, id="splitk1-bf16-noact"),
        pytest.param((4, 2, 32, 16), _FP16, True, True, "silu", 0.25, id="splitk1-fp16-silu"),
        pytest.param((4, 2, 32, 16), _FP16, True, True, None, 0.25, id="splitk1-fp16-noact"),
        pytest.param((6, 4, 256, 20), _BF16, True, True, "silu", 0.25, id="unaligned-bf16-silu"),
        pytest.param((6, 4, 256, 20), _BF16, True, True, None, 0.25, id="unaligned-bf16-noact"),
        pytest.param((6, 4, 256, 20), _FP16, True, True, "silu", 0.25, id="unaligned-fp16-silu"),
        pytest.param((6, 4, 256, 20), _FP16, True, True, None, 0.25, id="unaligned-fp16-noact"),
    ],
)
def test_hc_prepare_parity_and_launch_paths(
    device: str,
    shape: tuple[int, int, int, int],
    dtype: torch.dtype,
    with_inj: bool,
    with_bias: bool,
    act: str | None,
    dscale: float | None,
) -> None:
    """Verify dense hc_prepare parity, down_scale, splitk1/unaligned TC tiles, and launch routes."""
    rows, g, h, rank = shape
    torch.manual_seed(2000 + rows * 17 + g * 3 + rank + (1 if act == "silu" else 0))
    x = torch.randn(rows, g, h, device=device, dtype=dtype) * (0.5 if dscale is not None else 1.0)
    weights = _make_hc_weights(
        (g, h, rank),
        device=device,
        dtype=dtype,
        inject_mode="dense" if with_inj else "none",
        with_bias=with_bias,
        std=0.15 if dscale is not None else None,
    )
    kw = _hc_kw(weights, activation=act, down_scale=dscale)
    rtol, atol = standard_dtype_tolerance(dtype)
    with torch.inference_mode():
        result, launches = _check_hc_parity(
            x, weights[0], weights[1], rtol=rtol, atol=atol, record_launches=True, **kw
        )
        if dscale is not None and with_inj:
            _, inj_u = hc_prepare(
                x, weights[0], weights[1], **{**kw, "down_scale": 1.0, "activation": None}
            )
            assert torch.equal(result[1], inj_u)

    expected = _expected_dense_hc_launches(device, rows, dtype)
    if expected is not None:
        assert launches == expected


@pytest.mark.parametrize("device", _DEVICES)
def test_hc_prepare_strided_mixed_dtype_and_nd_shapes(device: str) -> None:
    torch.manual_seed(2100)
    g, h, rank = 4, 256, 64
    flat = g * h
    x_backing = torch.randn(2, 6, g, h, device=device, dtype=_BF16)
    wd = (torch.randn(rank, flat + 32, device=device, dtype=_BF16) * 0.02)[:, :flat]
    wu = (torch.randn(flat, rank + 16, device=device, dtype=_BF16) * 0.02)[:, :rank]
    wi = (torch.randn(g, flat + 32, device=device, dtype=_BF16) * 0.02)[:, :flat]

    with torch.inference_mode():
        out_s, _ = _check_hc_parity(
            x_backing[:, ::2], wd, wu, rtol=1e-2, atol=1e-2, inject_weight=wi
        )
        assert (out_s[0].shape, out_s[1].shape) == ((2, 3, h), (2, 3, g))
        res_2d, launches = _check_hc_parity(
            x_backing[0, 0].contiguous(),
            wd.float(),
            wu.float(),
            rtol=1e-2,
            atol=1e-2,
            record_launches=True,
            inject_weight=wi.float(),
        )
        assert launches == ["hc_down_m1_kernel", "hc_up_mix_m1_kernel"]
        assert (res_2d[0].shape, res_2d[1].shape) == ((h,), (g,))


@pytest.mark.parametrize("device", _DEVICES)
def test_hc_prepare_fp16_large_bottleneck_no_overflow(device: str) -> None:
    """Verify FP16 bottleneck values above 65,504 stay finite across M=1, TC, and BLAS prefill."""
    for rows in (1, 2, 128):
        x = torch.ones((rows, 1, 128), device=device, dtype=_FP16)
        wd = torch.full((1, 128), 1000.0, device=device, dtype=_FP16)
        wu = torch.full((128, 1), 1e-6, device=device, dtype=_FP16)
        with torch.inference_mode():
            out, launches = _check_hc_parity(x, wd, wu, rtol=2e-3, atol=2e-3, record_launches=True)
        assert launches == _expected_dense_hc_launches(device, rows, _FP16)
        assert torch.isfinite(out).all()

    torch.manual_seed(2125)
    for rows, rank, strided in ((4, 384, False), (64, 64, False), (40, 64, True)):
        g, h = 4, 128
        flat = g * h
        x = (
            torch.ones((2, rows, g, h), device=device, dtype=_FP16)[:, ::2]
            if strided
            else torch.ones((rows, g, h), device=device, dtype=_FP16)
        )
        wd = torch.full((rank, flat), 200.0, device=device, dtype=_FP16)
        wd[0] = 500.0  # > FP16 max 65,504
        wu = torch.full((flat, rank), 2e-7, device=device, dtype=_FP16)
        with torch.inference_mode():
            got, _ = _check_hc_parity(
                x,
                wd,
                wu,
                rtol=2e-3,
                atol=2e-3,
                down_bias=torch.randn(rank, device=device, dtype=_FP16) * 0.1,
                up_bias=torch.randn(flat, device=device, dtype=_FP16) * 0.1,
                inject_weight=torch.randn(g, flat, device=device, dtype=_FP16) * 0.01,
                inject_bias=torch.randn(g, device=device, dtype=_FP16) * 0.1,
            )
        assert torch.isfinite(got[0]).all()
        assert torch.isfinite(got[1]).all()


@pytest.mark.parametrize("device", _DEVICES)
def test_hc_prepare_ignores_ambient_autocast_and_fp32_bias_precision(device: str) -> None:
    """Verify ambient autocast isolation and FP32 down/up/inject bias precision across all paths."""
    torch.manual_seed(2130)
    max_fused = _tc_max_fused_rows(device)
    for input_dtype, autocast_dtype in ((_BF16, _FP16), (_FP16, _BF16)):
        w = _make_hc_weights(
            (4, 256, 64), device=device, dtype=input_dtype, with_bias=True, std=0.02
        )
        rtol, atol = standard_dtype_tolerance(input_dtype)
        kw = _hc_kw(w)
        for rows in (1, 4, 128):
            x = torch.randn(rows, 4, 256, device=device, dtype=input_dtype)
            with torch.inference_mode(), torch.autocast("cuda", dtype=autocast_dtype):
                pair, launches = record_triton_launches(partial(hc_prepare, x, w[0], w[1], **kw))
                out_only = hc_prepare(x, w[0], w[1], down_bias=w[2], up_bias=w[3])
            if not max_fused.allows(rows):
                assert launches == ["hc_gate_mix_kernel"]
            with torch.inference_mode():
                ref_pair = hc_prepare_reference(x, w[0], w[1], **kw)
            _assert_close(pair, ref_pair, rtol=rtol, atol=atol, expected_dtype=input_dtype)
            _assert_close(out_only, ref_pair[0], rtol=rtol, atol=atol, expected_dtype=input_dtype)

    for shape in ((1, 1, 128), (4, 1, 128), (128, 1, 128), (2, 64, 1, 128)):
        with torch.inference_mode():
            _, launches = _check_hc_parity(
                torch.ones(shape, device=device, dtype=_BF16),
                torch.full((1, 128), -2.0, device=device, dtype=_BF16),
                torch.ones((128, 1), device=device, dtype=_BF16),
                rtol=1e-2,
                atol=1e-2,
                expected_dtype=_BF16,
                record_launches=True,
                down_bias=torch.full((1,), 256.5, device=device, dtype=_FP32),
            )
        if not max_fused.allows(math.prod(shape[:-2])):
            assert launches == ["hc_gate_mix_kernel"]

    for rows in (1, 4, 128):
        with torch.inference_mode():
            _, launches = _check_hc_parity(
                torch.ones((rows, 1, 128), device=device, dtype=_BF16),
                torch.full((1, 128), 1.0, device=device, dtype=_BF16),
                torch.full((128, 1), -2.0, device=device, dtype=_BF16),
                rtol=1e-2,
                atol=1e-2,
                expected_dtype=_BF16,
                record_launches=True,
                up_bias=torch.full((128,), 256.5, device=device, dtype=_FP32),
                inject_weight=torch.full((1, 128), -2.0, device=device, dtype=_BF16),
                inject_bias=torch.full((1,), 256.5, device=device, dtype=_FP32),
                activation=None,
            )
        if not max_fused.allows(rows):
            assert launches == ["hc_gate_mix_kernel"]


@pytest.mark.parametrize("device", _DEVICES)
def test_hc_prepare_explicit_fallback_paths(device: str) -> None:
    """Verify dense BLAS and ConvRot INT8 linear fallback paths stay covered under any tuning."""
    target = AcceleratorTarget.from_device(torch.device(device))
    if target.is_amd_hip:
        arch = amd_tuning.resolve_arch_tuning(target)
        assert arch is not None
        fb_be: Any = amd_backend.make_backend(
            replace(arch, tc_max_rows=DispatchThreshold(0), int8_tc_max_rows=DispatchThreshold(0))
        )
    else:
        arch = nv_tuning.resolve_arch_tuning(target)
        assert arch is not None
        fb_be = nv_backend.make_backend(
            replace(arch, tc_max_rows=DispatchThreshold(0), int8_tc_max_rows=DispatchThreshold(0))
        )

    # 1. Dense BF16/FP16 BLAS prefill + hc_gate_mix fallback (with down_scale).
    torch.manual_seed(2140)
    for dtype, dscale in ((_BF16, 0.0), (_FP16, 0.25)):
        x = torch.randn(64, 4, 256, device=device, dtype=dtype) * 0.5
        w = _make_hc_weights((4, 256, 64), device=device, dtype=dtype, with_bias=True, std=0.15)
        rtol, atol = standard_dtype_tolerance(dtype)
        with torch.inference_mode():
            got, launches = record_triton_launches(
                partial(
                    hc_prepare_triton,
                    x,
                    w[0],
                    w[1],
                    down_bias=w[2],
                    up_bias=w[3],
                    inject_weight=w[4],
                    inject_bias=w[5],
                    use_silu=True,
                    down_scale=dscale,
                    gate_mix_fn=hc_gate_mix_triton,
                    backend=fb_be,
                )
            )
            ref = hc_prepare_reference(x, w[0], w[1], **_hc_kw(w, down_scale=dscale))
        assert launches == ["hc_gate_mix_kernel"]
        _assert_close(got, ref, rtol=rtol, atol=atol, expected_dtype=dtype)

    # 2. ConvRot INT8 linear + hc_gate_mix fallback for both dense and quantized inject_weight.
    for inj_mode in ("dense", "int8"):
        x = torch.randn(64, 4, 256, device=device, dtype=_BF16) * 0.5
        w = _make_hc_weights(
            (4, 256, 128),
            device=device,
            dtype=_BF16,
            quantized=True,
            group_sizes=(64, 64),
            with_bias=True,
            inject_mode=inj_mode,
        )
        rtol, atol = _int8_tol(_BF16)
        with torch.inference_mode():
            got, launches = record_triton_launches(
                partial(
                    hc_prepare_int8_triton,
                    x,
                    w[0],
                    w[1],
                    down_bias=w[2],
                    up_bias=w[3],
                    inject_weight=w[4],
                    inject_bias=w[5],
                    use_silu=True,
                    down_scale=0.25,
                    gate_mix_fn=hc_gate_mix_triton,
                    backend=fb_be,
                )
            )
            ref = hc_prepare_reference(x, w[0], w[1], **_hc_kw(w, down_scale=0.25))
        assert "hc_gate_mix_kernel" in launches
        assert "hc_down_int8_tc_kernel" not in launches
        _assert_close(got, ref, rtol=rtol, atol=atol, expected_dtype=_BF16)


@pytest.mark.parametrize("device", _DEVICES)
def test_hc_prepare_autograd_and_down_scale_gpu_non_mutation(device: str) -> None:
    torch.manual_seed(2150)
    x = torch.randn(3, 4, 64, device=device, dtype=_FP32, requires_grad=True)
    w = _make_hc_weights((4, 64, 32), device=device, dtype=_FP32, with_bias=True, std=0.05)
    for t in w:
        assert isinstance(t, torch.Tensor)
        t.requires_grad_(True)
    branch_in, inj = hc_prepare(x, w[0], w[1], **_hc_kw(w))
    (branch_in.sum() + inj.sum()).backward()
    _assert_grads_finite(x, *w)

    res = torch.randn(2, 4, 64, device=device, dtype=_BF16)
    res_snap = res.clone()
    _expect_err(
        "down_scale must be a finite float",
        lambda: hc_prepare(
            torch.randn(2, 64, device=device, dtype=_BF16),
            torch.randn(32, 256, device=device, dtype=_BF16),
            torch.randn(256, 32, device=device, dtype=_BF16),
            down_scale=math.nan,
            residual=res,
            residual_scale=torch.randn(2, 4, device=device, dtype=_BF16),
        ),
    )
    assert torch.equal(res, res_snap)

    torch.manual_seed(4401)
    xg = torch.randn(3, 4, 64, device=device, dtype=_FP32, requires_grad=True)
    wdg = torch.randn(32, 256, device=device, dtype=_FP32, requires_grad=True)
    wug = torch.randn(256, 32, device=device, dtype=_FP32, requires_grad=True)
    dbg = torch.randn(32, device=device, dtype=_FP32, requires_grad=True)
    xr, wdr, wur, dbr = (t.detach().clone().requires_grad_(True) for t in (xg, wdg, wug, dbg))
    og = hc_prepare(xg, wdg, wug, down_bias=dbg, down_scale=0.25)
    orr = hc_prepare_reference(xr, wdr, wur, down_bias=dbr, down_scale=0.25)
    torch.testing.assert_close(og, orr, rtol=1e-5, atol=1e-5)
    og.sum().backward()
    orr.sum().backward()
    for a, b in ((xg, xr), (wdg, wdr), (dbg, dbr)):
        assert a.grad is not None
        assert b.grad is not None
        torch.testing.assert_close(a.grad, b.grad, rtol=1e-5, atol=1e-5)


def _check_hc_compile_and_graph(
    device: str,
    weights: _HCWeights,
    *,
    dtype: torch.dtype = _BF16,
    dyn_backend: str = "inductor",
    dyn_rows: tuple[int, ...] = (3, 4, 19, 48),
    run_m1_and_graph: bool = True,
    ones_input: bool = False,
    tol: tuple[float, float] = (1e-2, 1e-2),
) -> None:
    wd, wu = weights[0], weights[1]
    kw = _hc_kw(weights)
    rtol, atol = tol

    def _fn(x_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return hc_prepare(x_in, wd, wu, **kw)

    runs = [(True, dyn_backend, dyn_rows)] + ([(False, "eager", (1,))] if run_m1_and_graph else [])
    for dynamic, backend, row_list in runs:
        with (
            _single_frame_compile(_fn, dynamic=dynamic, backend=backend) as comp,
            torch.inference_mode(),
        ):
            for rows in row_list:
                xc = (
                    torch.ones(rows, 4, 256, device=device, dtype=dtype)
                    if ones_input
                    else torch.randn(rows, 4, 256, device=device, dtype=dtype) * 0.5
                )
                got = comp(xc)
                if ones_input:
                    assert torch.isfinite(got[0]).all()
                _assert_close(got, hc_prepare_reference(xc, wd, wu, **kw), rtol=rtol, atol=atol)

    if run_m1_and_graph:
        for rows in (1, 4):
            with torch.inference_mode():
                gx = torch.randn(rows, 4, 256, device=device, dtype=dtype) * 0.5
                nx = torch.randn_like(gx)
                g_res = _graph_replay(partial(hc_prepare, gx, wd, wu, **kw), [(gx, nx)])
                _assert_close(g_res, hc_prepare_reference(nx, wd, wu, **kw), rtol=rtol, atol=atol)


@pytest.mark.parametrize("device", _DEVICES)
def test_hc_prepare_compile_and_cudagraph(device: str) -> None:
    """Verify fullgraph dynamic/static compile and CUDA Graph replay for dense & ConvRotInt8."""
    torch.manual_seed(2200)
    w_dense = _make_hc_weights((4, 256, 64), device=device, dtype=_BF16, with_bias=True, std=0.02)
    _check_hc_compile_and_graph(device, w_dense)

    torch.manual_seed(2210)
    w_fp16: _HCWeights = (
        torch.full((64, 1024), 200.0, device=device, dtype=_FP16),
        torch.full((1024, 64), 1e-6, device=device, dtype=_FP16),
        torch.randn(64, device=device, dtype=_FP16) * 0.05,
        torch.randn(1024, device=device, dtype=_FP16) * 0.05,
        torch.randn(4, 1024, device=device, dtype=_FP16) * 0.02,
        None,
    )
    _check_hc_compile_and_graph(
        device,
        w_fp16,
        dtype=_FP16,
        dyn_rows=(3, 19),
        run_m1_and_graph=False,
        ones_input=True,
        tol=(2e-3, 2e-3),
    )

    torch.manual_seed(3300)
    w_q = _make_hc_weights((4, 256, 64), device=device, dtype=_BF16, quantized=True, with_bias=True)
    qwi_q = _make_hc_weights(
        (4, 256, 64), device=device, dtype=_BF16, quantized=True, inject_mode="int8"
    )[4]
    w_q_int8_inj: _HCWeights = (w_q[0], w_q[1], w_q[2], w_q[3], qwi_q, w_q[5])
    for w_case, backend in ((w_q, "inductor"), (w_q_int8_inj, "eager")):
        _check_hc_compile_and_graph(device, w_case, dyn_backend=backend, tol=_int8_tol(_BF16))


def test_hc_prepare_meta_fake_and_empty() -> None:
    """Verify meta, FakeTensorMode, and empty M=0 tracing for all hc_prepare paths."""
    g, h, rank = 4, 128, 32
    flat = g * h

    def _trace(dev: str, lead: tuple[int, ...]) -> None:
        mx = torch.empty((*lead, g, h), device=dev, dtype=_BF16)
        mwd = torch.empty((rank, flat), device=dev, dtype=_BF16)
        mwu = torch.empty((flat, rank), device=dev, dtype=_BF16)
        mwi = torch.empty((g, flat), device=dev, dtype=_BF16)
        assert hc_prepare(mx, mwd, mwu, down_scale=0.25).shape == (*lead, h)
        mo, mi = hc_prepare(mx, mwd, mwu, inject_weight=mwi)
        assert (mo.shape, mo.dtype, mo.device.type) == ((*lead, h), _BF16, dev)
        assert (mi.shape, mi.dtype) == ((*lead, g), _BF16)

        qwd = _empty_int8(rank, flat, group_size=64, device=dev)
        qwu = _empty_int8(flat, rank, group_size=16, device=dev)
        qwi = _empty_int8(g, flat, group_size=64, device=dev)
        qo = hc_prepare(mx, qwd, qwu)
        assert (qo.shape, qo.dtype, qo.device.type) == ((*lead, h), _BF16, dev)
        qo2, qi2 = hc_prepare(mx, qwd, qwu, inject_weight=qwi if dev == "meta" else mwi)
        assert (qo2.shape, qi2.shape) == ((*lead, h), (*lead, g))

        pro_kw: dict[str, Any] = {
            "residual": torch.empty((*lead, g, h), device=dev, dtype=_BF16),
            "residual_scale": torch.empty((*lead, g), device=dev, dtype=_BF16),
            "residual_scale_mode": "hc_sigmoid",
            "norm": Norm.rms(torch.empty((h,), device=dev, dtype=_BF16), eps=1e-6),
        }
        pro_x = torch.empty((*lead, h), device=dev, dtype=_BF16)
        if dev == "meta":
            po, pi = hc_prepare(pro_x, qwd, qwu, inject_weight=mwi, **pro_kw)
            assert (po.shape, pi.shape, po.device.type) == ((*lead, h), (*lead, g), dev)
        else:
            po = hc_prepare(pro_x, qwd, qwu, **pro_kw)
            assert isinstance(po, torch.Tensor)
            assert po.shape == (*lead, h)

    _trace("meta", (2, 3))
    with FakeTensorMode():
        _trace("cuda", (4,))

    xe = torch.empty((0, g, h), dtype=_FP32, requires_grad=True)
    wde = torch.randn((rank, flat), dtype=_FP32, requires_grad=True)
    wue = torch.randn((flat, rank), dtype=_FP32, requires_grad=True)
    wie = torch.randn((g, flat), dtype=_FP32, requires_grad=True)
    oe, ie = hc_prepare_reference(xe, wde, wue, inject_weight=wie)
    assert (oe.shape, ie.shape) == ((0, h), (0, g))
    (oe.sum() + ie.sum()).backward()
    assert xe.grad is not None
    assert wde.grad is not None
    assert wue.grad is not None

    cwd_q = ConvRotInt8Tensor.from_hp(torch.randn(rank, flat, dtype=_BF16), group_size=64)
    cwu_q = ConvRotInt8Tensor.from_hp(torch.randn(flat, rank, dtype=_BF16), group_size=16)
    oq, iq = hc_prepare_reference(
        torch.empty((0, g, h), dtype=_BF16),
        cwd_q,
        cwu_q,
        inject_weight=torch.randn(g, flat, dtype=_BF16),
    )
    assert (oq.shape, iq.shape) == ((0, h), (0, g))


def test_hc_prepare_validation_and_cpu_rejection() -> None:
    """Verify dense, ConvRotInt8, fused prologue, and down_scale validation without mutation."""
    g, h, rank = 4, 128, 32
    flat = g * h
    cx, cx_b = torch.randn(2, g, h, dtype=_BF16), torch.randn(2, h, dtype=_BF16)
    cres = torch.randn(2, g, h, dtype=_BF16)
    cres_orig = cres.clone()
    crscale, cnw = torch.randn(2, g, dtype=_BF16), torch.ones(h, dtype=_BF16)
    cwd, cwu = torch.randn(rank, flat, dtype=_BF16), torch.randn(flat, rank, dtype=_BF16)
    cwi = torch.randn(g, flat, dtype=_BF16)
    cwd_q = ConvRotInt8Tensor.from_hp(cwd, group_size=64)
    cwu_q = ConvRotInt8Tensor.from_hp(cwu, group_size=16)
    cwi_q = ConvRotInt8Tensor.from_hp(cwi, group_size=64)
    blocks = flat // 64
    c_tr = ConvRotTrellisTensor.from_quantized(
        torch.zeros((rank * blocks * 8,), dtype=torch.uint8),
        torch.ones((rank, blocks), dtype=torch.uint8),
        torch.ones((rank,), dtype=_FP32),
        torch.arange(0, (rank + 1) * blocks * 8, blocks * 8, dtype=torch.int32),
        block_size=64,
        group_size=64,
        logical_dtype=_BF16,
    )
    cpu_msg = "requires a supported CUDA or ROCm GPU"
    bad_wd = ConvRotInt8Tensor.from_hp(torch.randn(rank, flat - 64, dtype=_BF16), group_size=64)
    bad_dt = ConvRotInt8Tensor.from_hp(torch.randn(rank, flat, dtype=_FP16), group_size=64)
    res_kw: dict[str, Any] = {"residual": cres, "residual_scale": crscale}
    pro_kw = {**res_kw, "residual_scale_mode": "hc_sigmoid", "norm": Norm.rms(cnw, eps=1e-6)}

    def _chk(
        match: str,
        x_i: Any = cx,
        wd_i: Any = cwd,
        wu_i: Any = cwu,
        exc: type[BaseException] = ValueError,
        **kw_i: Any,
    ) -> None:
        _expect_err(match, partial(hc_prepare, x_i, wd_i, wu_i, **kw_i), exc)

    cases: tuple[tuple[str, dict[str, Any]], ...] = (
        (cpu_msg, {}),
        (cpu_msg, {"inject_weight": cwi}),
        ("down_weight shape", {"wd_i": torch.randn(rank, flat - 1, dtype=_BF16)}),
        ("up_weight shape", {"wu_i": torch.randn(flat, rank - 1, dtype=_BF16)}),
        ("inject_bias requires inject_weight", {"inject_bias": torch.randn(g, dtype=_BF16)}),
        ("activation must be 'silu' or None", {"activation": "gelu"}),
        ("inject_weight shape", {"inject_weight": torch.randn(g + 1, flat, dtype=_BF16)}),
        ("down_bias dtype", {"down_bias": torch.randn(rank, dtype=_FP16)}),
        (cpu_msg, {"wd_i": cwd_q, "wu_i": cwu_q}),
        ("requires both down_weight and up_weight", {"wd_i": cwd_q}),
        ("requires both down_weight and up_weight", {"wu_i": cwu_q}),
        ("requires unquantized inject_weight", {"inject_weight": cwi_q}),
        ("transposed", {"wd_i": cwu_q.T, "wu_i": cwu_q, "exc": NotImplementedError}),
        ("transposed", {"wd_i": cwd_q, "wu_i": cwd_q.T, "exc": NotImplementedError}),
        ("requires both down_weight and up_weight", {"wd_i": c_tr, "wu_i": cwu_q}),
        (
            "unquantized tensor or ConvRotInt8",
            {"wd_i": cwd_q, "wu_i": cwu_q, "inject_weight": c_tr},
        ),
        ("down_weight shape", {"wd_i": bad_wd, "wu_i": cwu_q}),
        ("down_weight logical dtype", {"wd_i": bad_dt, "wu_i": cwu_q}),
        (cpu_msg, {"x_i": cx_b, **pro_kw}),
        ("residual_scale requires residual", {"x_i": cx_b, "residual_scale": crscale}),
        (r"does not support Norm\.layer", {"norm": Norm.layer(cnw)}),
        ("does not support gated Norm", {"norm": Norm.rms(cnw, gate=torch.ones_like(cx))}),
        ("residual_scale_mode", {"x_i": cx_b, **res_kw, "residual_scale_mode": "bad"}),
        ("autograd", {"x_i": cx_b.clone().requires_grad_(True), "exc": RuntimeError, **res_kw}),
        (
            "autograd",
            {"x_i": cx_b, "wd_i": cwd.clone().requires_grad_(True), "exc": RuntimeError, **res_kw},
        ),
        *(
            ("down_scale must be a finite float", {"down_scale": s})
            for s in (math.nan, math.inf, -math.inf)
        ),
        *(("down_scale", {"exc": TypeError, "down_scale": t}) for t in (True, torch.tensor(0.25))),
    )
    for match, spec in cases:
        _chk(match, **spec)
    _expect_err("weight_offset requires weight", partial(Norm.rms, weight_offset=1.0))
    _expect_err("finite", partial(Norm.rms, eps=float("nan")))
    _expect_err("non-negative", partial(Norm.rms, eps=-1e-5))
    torch.testing.assert_close(cres, cres_orig, rtol=0.0, atol=0.0)


# ---------------------------------------------------------------------------
# hc_prepare (ConvRotInt8Tensor): parity, down_scale, edge cases, autograd
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    ("shape", "dtype", "gs", "inj", "bias", "act", "dscale"),
    [
        _p((1, 4, 2048, 256), _BF16, (64, 64), "dense", False, "silu", None, id="qwen4-35b-m1"),
        _p((1, 4, 2560, 256), _BF16, (64, 64), "int8", True, "silu", None, id="qwen4-27b-qinj"),
        _p((1, 4, 256, 512), _BF16, (256, 64), "dense", True, "silu", None, id="m1-r512-gs256"),
        _p((1, 4, 256, 1024), _BF16, (64, 256), "int8", True, "silu", None, id="m1-r1024-gs256"),
        _p((1, 4, 256, 64), _BF16, (64, 16), "none", True, None, None, id="m1-mixed-gs-none"),
        _p((1, 3, 192, 96), _FP16, (16, 16), "dense", True, "silu", None, id="m1-g3-fp16"),
        _p((1, 1, 128, 64), _BF16, (64, 64), "int8", True, "silu", None, id="m1-g1-qinj"),
        _p((1, 6, 128, 48), _BF16, (16, 16), "dense", False, "silu", None, id="m1-g6"),
        _p((1, 4, 256, 64), _FP32, (64, 64), "dense", True, "silu", None, id="m1-fp32"),
        _p((4, 4, 2048, 256), _BF16, (64, 64), "dense", True, "silu", None, id="qwen4-m4-tc"),
        _p((4, 4, 2048, 144), _BF16, (256, 16), "dense", True, "silu", None, id="m4-h2048-r144"),
        _p((32, 4, 512, 128), _FP16, (64, 64), "int8", True, "silu", None, id="m32-fp16-qinj"),
        _p((32, 4, 256, 80), _BF16, (64, 16), "dense", True, "silu", None, id="m32-r80-inj"),
        _p((32, 4, 256, 80), _BF16, (64, 16), "int8", True, "silu", None, id="m32-r80-qinj"),
        _p((64, 4, 512, 128), _BF16, (64, 64), "dense", False, None, None, id="m64-bf16-tc"),
        _p((128, 4, 512, 256), _BF16, (64, 64), "dense", True, "silu", None, id="m128-bf16-tc"),
        _p((384, 4, 256, 128), _BF16, (64, 64), "dense", True, "silu", None, id="m384-bf16-tc"),
        _p((512, 4, 256, 128), _BF16, (64, 64), "dense", True, "silu", None, id="m512-bf16-tc"),
        _p((512, 4, 256, 128), _BF16, (64, 64), "int8", True, "silu", None, id="m512-qinj-tc"),
        _p((544, 4, 256, 128), _BF16, (64, 64), "dense", True, "silu", None, id="prefill-m544"),
        _p((544, 4, 256, 128), _BF16, (64, 64), "int8", False, "silu", None, id="prefill-qinj"),
        _p((4, 6, 4096, 128), _BF16, (256, 64), "dense", True, "silu", None, id="m4-g6-h4096-loop"),
        _p((4, 4, 256, 64), _FP32, (64, 64), "dense-fp32", True, "silu", None, id="m4-fp32-tc"),
        _p((4, 4, 192, 64), _BF16, (64, 64), "dense", True, "silu", None, id="m4-h192-stage1"),
        _p((1, 4, 256, 64), _BF16, (64, 64), "dense", False, "silu", 0.25, id="dscale-m1"),
        _p((4, 4, 256, 64), _FP16, (64, 64), "dense", False, "silu", 0.25, id="dscale-tc"),
        _p((256, 4, 256, 64), _BF16, (64, 64), "dense", False, "silu", 0.25, id="dscale-pf"),
    ],
)
def test_hc_prepare_convrot_int8_parity_and_launch_paths(
    device: str,
    shape: tuple[int, int, int, int],
    dtype: torch.dtype,
    gs: tuple[int, int],
    inj: str,
    bias: bool,
    act: str | None,
    dscale: float | None,
) -> None:
    rows, g, h, rank = shape
    torch.manual_seed(3000 + rows * 19 + g * 7 + rank + gs[0])
    x = torch.randn(rows, g, h, device=device, dtype=dtype) * 0.5
    w = _make_hc_weights(
        (g, h, rank),
        device=device,
        dtype=dtype,
        quantized=True,
        group_sizes=gs,
        with_bias=bias,
        inject_mode=inj,
    )
    kw = _hc_kw(w, activation=act, down_scale=dscale)
    rtol, atol = _int8_tol(dtype)
    with torch.inference_mode():
        result, launches = _check_hc_parity(
            x, w[0], w[1], rtol=rtol, atol=atol, expected_dtype=dtype, record_launches=True, **kw
        )
        if dscale is not None and w[4] is not None:
            _, inj_u = hc_prepare(x, w[0], w[1], **{**kw, "down_scale": 1.0})
            assert torch.equal(result[1], inj_u)

    _assert_int8_hc_launches(
        launches,
        device,
        shape,
        down_gs=gs[0],
        n_down=rank + (g if inj == "int8" else 0),
    )


@pytest.mark.parametrize("device", _DEVICES)
def test_hc_prepare_convrot_int8_scales_inject_zeros_and_autocast(device: str) -> None:
    """Verify static act scales, FP32 bias, inject variants, all-zero inputs, and autocast."""
    torch.manual_seed(3200)
    g, h, rank = 4, 256, 64
    flat = g * h
    rtol, atol = _int8_tol(_BF16)
    s_down = torch.tensor(0.015, device=device, dtype=_FP32)
    s_up = torch.tensor(0.012, device=device, dtype=_FP32)
    w = _make_hc_weights(
        (g, h, rank),
        device=device,
        dtype=_BF16,
        quantized=True,
        with_bias=True,
        bias_dtype=_FP32,
        inject_mode="int8",
        act_scales=(s_down, s_up, s_down),
    )
    wi_mis = ConvRotInt8Tensor.from_hp(
        torch.randn(g, flat, device=device, dtype=_BF16) * (flat**-0.5), group_size=16
    )
    wi_f32 = torch.randn(g, flat, device=device, dtype=_FP32) * (flat**-0.5)
    for rows in (1, 4, 160):
        x = torch.randn(rows, g, h, device=device, dtype=_BF16) * 0.5
        for wi_case in (w[4], wi_mis, wi_f32):
            with torch.inference_mode():
                _check_hc_parity(
                    x,
                    w[0],
                    w[1],
                    rtol=rtol,
                    atol=atol,
                    expected_dtype=_BF16,
                    **_hc_kw(w, inject_weight=wi_case),
                )

    torch.manual_seed(3210)
    w_d = _make_hc_weights((g, h, rank), device=device, dtype=_BF16, quantized=True, with_bias=True)
    for rows in (1, 4):
        with torch.inference_mode():
            got, _ = _check_hc_parity(
                torch.zeros(rows, g, h, device=device, dtype=_BF16),
                w_d[0],
                w_d[1],
                rtol=rtol,
                atol=atol,
                **_hc_kw(w_d),
            )
            assert torch.isfinite(got[0]).all()
            assert torch.isfinite(got[1]).all()

    x_back = torch.randn(2, 6, g, h, device=device, dtype=_BF16) * 0.5
    for x_in, exp_shapes in (
        (x_back[0, 0].contiguous(), ((h,), (g,))),
        (x_back[:, ::2], ((2, 3, h), (2, 3, g))),
    ):
        with torch.inference_mode(), torch.autocast("cuda", dtype=_FP16):
            got = hc_prepare(x_in, w_d[0], w_d[1], inject_weight=w_d[4])
        assert (got[0].shape, got[1].shape) == exp_shapes
        with torch.inference_mode():
            _assert_close(
                got,
                hc_prepare_reference(x_in, w_d[0], w_d[1], inject_weight=w_d[4]),
                rtol=rtol,
                atol=atol,
                expected_dtype=_BF16,
            )


@pytest.mark.parametrize("device", _DEVICES)
def test_hc_prepare_convrot_int8_strided_unaligned_fp16_and_m1_autocast(device: str) -> None:
    """Regression tests for strided last-dim, unaligned compile, M=1 autocast, and FP16 overflow."""
    torch.manual_seed(3400)
    g, h, rank = 4, 128, 32
    flat = g * h
    rtol, atol = _int8_tol(_BF16)
    wd, wu, _, _, wi_dense, _ = _make_hc_weights(
        (g, h, rank), device=device, dtype=_BF16, quantized=True, group_sizes=(64, 16)
    )

    with torch.inference_mode():
        _check_hc_parity(
            torch.randn(3, g, h * 2, device=device, dtype=_BF16)[..., ::2],
            wd,
            wu,
            rtol=rtol,
            atol=atol,
            inject_weight=wi_dense,
        )

    x1 = torch.randn(1, g, h, device=device, dtype=_BF16) * 0.5
    for offset in (1, 4):
        buf_d = torch.empty((rank * flat + offset,), device=device, dtype=torch.int8)
        buf_d[offset:].copy_(wd.qdata.reshape(-1))
        wd_u = ConvRotInt8Tensor.from_quantized(
            buf_d[offset:].view(rank, flat), wd.scale, group_size=64, logical_dtype=_BF16
        )
        torch.compiler.reset()
        compiled_m1 = torch.compile(hc_prepare, fullgraph=True, dynamic=False)
        with torch.inference_mode():
            ref_u = hc_prepare_reference(x1, wd_u, wu)
            _assert_close(hc_prepare(x1, wd_u, wu), ref_u, rtol=rtol, atol=atol)
            _assert_close(compiled_m1(x1, wd_u, wu), ref_u, rtol=rtol, atol=atol)

    wi_mis = ConvRotInt8Tensor.from_hp(
        torch.randn(g, flat, device=device, dtype=_BF16) * (flat**-0.5), group_size=16
    )
    with torch.inference_mode(), torch.autocast("cuda", dtype=_FP16):
        o_ac, i_ac = hc_prepare(x1, wd, wu, inject_weight=wi_mis)
    assert o_ac.dtype is _BF16
    assert i_ac.dtype is _BF16

    wd_big = ConvRotInt8Tensor.from_hp(
        torch.full((16, 512), 512.0, device=device, dtype=_FP16), group_size=64
    )
    wu_zero = ConvRotInt8Tensor.from_hp(
        torch.zeros((512, 16), device=device, dtype=_FP16), group_size=16
    )
    for rows in (1, 4, 160):
        with torch.inference_mode():
            o_f16, _ = _check_hc_parity(
                torch.ones((rows, 1, 512), device=device, dtype=_FP16),
                wd_big,
                wu_zero,
                rtol=2e-3,
                atol=2e-3,
                expected_dtype=_FP16,
            )
            assert torch.isfinite(o_f16).all()


@pytest.mark.parametrize("device", _DEVICES)
def test_hc_prepare_convrot_int8_autograd_rejected_and_empty_gpu(device: str) -> None:
    """Verify ConvRotInt8Tensor hc_prepare rejects autograd and handles empty M=0 on GPU."""
    g, h, rank = 4, 128, 32
    wd, wu, _, _, wi, _ = _make_hc_weights(
        (g, h, rank), device=device, dtype=_BF16, quantized=True, group_sizes=(64, 16)
    )
    xe = torch.empty((0, g, h), device=device, dtype=_BF16)
    with torch.inference_mode():
        oe, ie = hc_prepare(xe, wd, wu, inject_weight=wi)
    assert (oe.shape, ie.shape, oe.device, ie.device) == ((0, h), (0, g), xe.device, xe.device)

    x_ng = torch.randn(1, g, h, device=device, dtype=_BF16)
    xg = torch.randn(2, g, h, device=device, dtype=_BF16, requires_grad=True)
    wi_q = ConvRotInt8Tensor.from_hp(
        torch.randn(g, g * h, device=device, dtype=_BF16), group_size=64
    )

    def _sgrad(w: ConvRotInt8Tensor) -> ConvRotInt8Tensor:
        return ConvRotInt8Tensor.from_quantized(
            w.qdata,
            w.scale.clone().requires_grad_(True),
            group_size=w.group_size,
            logical_dtype=_BF16,
        )

    _expect_err("autograd", partial(hc_prepare, xg, wd, wu, inject_weight=wi), RuntimeError)
    _expect_err("autograd", partial(hc_prepare, x_ng, _sgrad(wd), wu), RuntimeError)
    _expect_err("autograd", partial(hc_prepare, x_ng, wd, _sgrad(wu)), RuntimeError)
    _expect_err(
        "autograd", partial(hc_prepare, x_ng, wd, wu, inject_weight=_sgrad(wi_q)), RuntimeError
    )


# ---------------------------------------------------------------------------
# hc_prepare fused residual/RMSNorm prologue: parity, compile, CUDA Graphs
# ---------------------------------------------------------------------------


def _make_prologue_inputs(
    mode: str, rows: int, g: int, h: int, *, device: str, dtype: torch.dtype
) -> tuple[torch.Tensor, dict[str, Any]]:
    if mode in ("qwen4", "qwen4_off", "grouped_off", "res_sig"):
        x = torch.randn(rows, h, device=device, dtype=dtype) * 0.5
        base: dict[str, Any] = {
            "residual": torch.randn(rows, g, h, device=device, dtype=dtype) * 0.5,
            "residual_scale": torch.randn(rows, g, device=device, dtype=dtype) * 0.5,
            "residual_scale_mode": "identity" if mode == "grouped_off" else "hc_sigmoid",
        }
        if mode == "qwen4":
            base["norm"] = Norm.rms(1.0 + 0.1 * torch.randn(h, device=device, dtype=dtype))
        elif mode in ("qwen4_off", "grouped_off"):
            w_raw = (1.0 if mode == "qwen4_off" else 0.0) + 0.1 * torch.randn(
                g, h, device=device, dtype=dtype
            )
            base["norm"] = Norm.rms(
                w_raw, eps=1e-6 if mode == "qwen4_off" else 1e-5, weight_offset=1.0
            )
        return x, base

    x = torch.randn(rows, g, h, device=device, dtype=dtype) * 0.5
    if mode == "res_only":
        return x, {"residual": torch.randn(rows, g, h, device=device, dtype=dtype) * 0.5}
    if mode == "norm_wl":
        return x, {"norm": Norm.rms()}
    assert mode == "norm_w"
    return x, {"norm": Norm.rms(1.0 + 0.1 * torch.randn(h, device=device, dtype=dtype))}


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    ("shape", "dtype", "down_gs", "inj", "mode", "dscale"),
    [
        pytest.param((1, 4, 2048, 256), _BF16, 256, "dense", "qwen4", None, id="m1-h2048-qwen4"),
        pytest.param((1, 4, 2048, 256), _BF16, 256, "dense", "res_sig", None, id="m1-h2048-res"),
        pytest.param((4, 4, 2048, 256), _BF16, 64, "dense", "qwen4", None, id="m4-h2048-qwen4"),
        pytest.param((6, 4, 2560, 256), _BF16, 256, "int8", "qwen4", None, id="m6-h2560-qinj"),
        pytest.param((3, 4, 512, 128), _FP16, 64, "dense", "grouped_off", None, id="m3-fp16-grp"),
        pytest.param((4, 4, 512, 128), _BF16, 64, "none", "res_only", None, id="m4-res-only"),
        pytest.param((4, 4, 512, 128), _BF16, 64, "dense", "norm_wl", None, id="m4-norm-only"),
        pytest.param((4, 4, 512, 128), _FP32, 64, "dense", "norm_w", None, id="m4-fp32-norm-w"),
        pytest.param((4, 4, 192, 64), _BF16, 64, "dense", "qwen4", None, id="m4-h192-bk64"),
        pytest.param((4, 4, 80, 64), _BF16, 16, "dense", "qwen4", None, id="m4-h80-fallback"),
        pytest.param((140, 4, 256, 64), _BF16, 64, "dense", "qwen4", None, id="prefill-m140"),
        pytest.param((1, 4, 256, 64), _FP16, 64, "dense", "qwen4_off", 0.25, id="dscale-fp16-m1"),
        pytest.param((4, 4, 256, 64), _BF16, 64, "dense", "qwen4_off", 0.25, id="dscale-bf16-tc"),
        pytest.param((256, 4, 256, 64), _FP16, 64, "dense", "qwen4_off", 0.25, id="dscale-fp16-pf"),
    ],
)
def test_hc_prepare_fused_prologue_convrot_int8_parity_and_launches(
    device: str,
    shape: tuple[int, int, int, int],
    dtype: torch.dtype,
    down_gs: int,
    inj: str,
    mode: str,
    dscale: float | None,
) -> None:
    """Verify fused residual/RMSNorm prologue parity, mutation, down_scale, and launches."""
    rows, g, h, rank = shape
    torch.manual_seed(4100 + rows * 13 + h + down_gs)
    w = _make_hc_weights(
        (g, h, rank),
        device=device,
        dtype=dtype,
        quantized=True,
        group_sizes=(down_gs, 64),
        with_bias=(mode in ("grouped_off", "norm_w")),
        inject_mode=inj,
    )
    x, prologue = _make_prologue_inputs(mode, rows, g, h, device=device, dtype=dtype)
    res_orig = prologue.get("residual")
    res_gpu = res_orig.clone() if isinstance(res_orig, torch.Tensor) else None
    res_ref = res_orig.clone() if isinstance(res_orig, torch.Tensor) else None
    res_aux = res_orig.clone() if isinstance(res_orig, torch.Tensor) else None
    base_kw = _hc_kw(w, down_scale=dscale)

    with torch.inference_mode():
        result, launches = record_triton_launches(
            partial(hc_prepare, x, w[0], w[1], **base_kw, **{**prologue, "residual": res_gpu})
        )
        ref = hc_prepare_reference(x, w[0], w[1], **base_kw, **{**prologue, "residual": res_ref})

    _assert_int8_hc_launches(
        launches,
        device,
        shape,
        down_gs=down_gs,
        n_down=rank + (g if w[4] is not None else 0),
        with_prologue=True,
    )
    rtol, atol = _int8_tol(dtype)
    _assert_close(result, ref, rtol=rtol, atol=atol)
    if res_gpu is not None:
        assert res_ref is not None
        r_rtol, r_atol = standard_dtype_tolerance(dtype)
        torch.testing.assert_close(res_gpu, res_ref, rtol=r_rtol, atol=r_atol)

    if dscale is not None and w[4] is not None:
        with torch.inference_mode():
            _, inj_u = hc_prepare(
                x, w[0], w[1], **{**base_kw, "down_scale": 1.0}, **{**prologue, "residual": res_aux}
            )
        assert torch.equal(result[1], inj_u)
    elif mode == "qwen4" and rows <= 6:
        assert res_aux is not None
        assert res_gpu is not None
        with torch.inference_mode():
            normed = apply_hc_prologue_standalone(
                x,
                HcPrologue(
                    residual=res_aux,
                    residual_scale=prologue["residual_scale"],
                    residual_scale_mode="hc_sigmoid",
                    norm=prologue["norm"],
                ),
            )
            two_op = hc_prepare(normed, w[0], w[1], inject_weight=w[4])
        torch.testing.assert_close(res_gpu, res_aux, rtol=0.0, atol=0.0)
        _assert_close(result, two_op, rtol=rtol, atol=atol)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", [_BF16, _FP16, _FP32])
def test_hc_prepare_fused_prologue_dense_parity_and_autograd(
    device: str, dtype: torch.dtype
) -> None:
    """Verify dense-weight hc_prepare prologue parity (with residual) and norm-only autograd."""
    torch.manual_seed(4200 + (0 if dtype is _BF16 else 1))
    rows, g, h, rank = 4, 4, 256, 64
    wd, wu, _, _, wi, _ = _make_hc_weights((g, h, rank), device=device, dtype=dtype)
    nw = 1.0 + 0.1 * torch.randn(g, h, device=device, dtype=dtype)
    x = torch.randn(rows, h, device=device, dtype=dtype) * 0.5
    res_gpu = torch.randn(rows, g, h, device=device, dtype=dtype) * 0.5
    res_ref = res_gpu.clone()
    rscale = torch.randn(rows, g, device=device, dtype=dtype) * 0.5
    rtol, atol = standard_dtype_tolerance(dtype)
    common: dict[str, Any] = {
        "inject_weight": wi,
        "residual_scale": rscale,
        "residual_scale_mode": "hc_sigmoid",
    }

    with torch.inference_mode():
        got_ro, launches = record_triton_launches(
            partial(hc_prepare, x, wd, wu, residual=res_gpu.clone(), **common)
        )
        assert launches[0] == "hc_prologue_kernel"
        _assert_close(
            got_ro,
            hc_prepare_reference(x, wd, wu, residual=res_ref.clone(), **common),
            rtol=rtol,
            atol=atol,
        )
        norm_cfg = Norm.rms(nw, eps=1e-6, weight_offset=0.5)
        _assert_close(
            hc_prepare(x, wd, wu, residual=res_gpu, norm=norm_cfg, **common),
            hc_prepare_reference(x, wd, wu, residual=res_ref, norm=norm_cfg, **common),
            rtol=rtol,
            atol=atol,
        )
        torch.testing.assert_close(res_gpu, res_ref, rtol=rtol, atol=atol)

    if dtype is _FP32:
        xg = torch.randn(2, g, h, device=device, dtype=dtype, requires_grad=True)
        nwg, wdg, wug = (t.detach().clone().requires_grad_(True) for t in (nw, wd, wu))
        hc_prepare(xg, wdg, wug, norm=Norm.rms(nwg, eps=1e-6)).sum().backward()
        _assert_grads_finite(xg, nwg, wdg, wug)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    ("weight_kind", "with_norm", "dyn_rows"),
    [
        pytest.param("int8", True, (3, 4, 19, 48), id="int8-norm"),
        pytest.param("int8", False, (3, 4, 7), id="int8-res-only"),
        pytest.param("dense", False, (3, 4, 7), id="dense-res-only"),
    ],
)
def test_hc_prepare_fused_prologue_compile(
    device: str, weight_kind: str, with_norm: bool, dyn_rows: tuple[int, ...]
) -> None:
    """Verify fullgraph dynamic and static compile with fused prologue (norm & residual-only)."""
    torch.manual_seed(4300 if with_norm else 4302)
    g, h, rank = 4, 256, 64
    is_int8 = weight_kind == "int8"
    wd, wu, _, _, wi, _ = _make_hc_weights(
        (g, h, rank),
        device=device,
        dtype=_BF16,
        quantized=is_int8,
        inject_mode="dense" if is_int8 else "none",
        std=None if is_int8 else 0.02,
    )
    rtol, atol = _int8_tol(_BF16) if is_int8 else (1e-2, 1e-2)
    norm_cfg = (
        Norm.rms(1.0 + 0.1 * torch.randn(h, device=device, dtype=_BF16), eps=1e-6)
        if with_norm
        else None
    )
    kw: dict[str, Any] = {
        "inject_weight": wi,
        "residual_scale_mode": "hc_sigmoid",
        "norm": norm_cfg,
    }

    def _run(x_in: torch.Tensor, res_in: torch.Tensor, rscale_in: torch.Tensor) -> Any:
        return hc_prepare(x_in, wd, wu, residual=res_in, residual_scale=rscale_in, **kw)

    for dynamic, row_list in ((True, dyn_rows), (False, (1,))):
        with (
            _single_frame_compile(
                _run, dynamic=dynamic, backend="inductor" if dynamic else "eager"
            ) as compiled,
            torch.inference_mode(),
        ):
            for rows in row_list:
                xc = torch.randn(rows, h, device=device, dtype=_BF16) * 0.5
                rc = torch.randn(rows, g, h, device=device, dtype=_BF16) * 0.5
                rc_ref = rc.clone()
                sc = torch.randn(rows, g, device=device, dtype=_BF16) * 0.5
                out_c = compiled(xc, rc, sc)
                out_r = hc_prepare_reference(xc, wd, wu, residual=rc_ref, residual_scale=sc, **kw)
                torch.testing.assert_close(rc, rc_ref, rtol=1e-2, atol=1e-2)
                _assert_close(out_c, out_r, rtol=rtol, atol=atol)


@pytest.mark.parametrize("device", _DEVICES)
def test_hc_prepare_fused_prologue_cudagraph_and_strided_residual(device: str) -> None:
    """Verify CUDA/HIP Graph capture/replay and non-contiguous outer-dim residual with prologue."""
    torch.manual_seed(4301)
    g, h, rank = 4, 256, 64
    rtol, atol = _int8_tol(_BF16)
    wd, wu, _, _, wi, _ = _make_hc_weights((g, h, rank), device=device, dtype=_BF16, quantized=True)
    nw = 1.0 + 0.1 * torch.randn(h, device=device, dtype=_BF16)

    for rows in (1, 4):
        for with_norm in (True, False):
            common: dict[str, Any] = {
                "inject_weight": wi,
                "residual_scale_mode": "hc_sigmoid",
                **({"norm": Norm.rms(nw, eps=1e-6)} if with_norm else {}),
            }
            with torch.inference_mode():
                gx = torch.randn(rows, h, device=device, dtype=_BF16) * 0.5
                gr = torch.randn(rows, g, h, device=device, dtype=_BF16) * 0.5
                gs = torch.randn(rows, g, device=device, dtype=_BF16) * 0.5
                nx, nr, ns = torch.randn_like(gx), torch.randn_like(gr), torch.randn_like(gs)
                nr_ref = nr.clone()
                g_res = _graph_replay(
                    partial(hc_prepare, gx, wd, wu, residual=gr, residual_scale=gs, **common),
                    [(gx, nx), (gr, nr), (gs, ns)],
                    warmup=partial(
                        hc_prepare, gx, wd, wu, residual=gr.clone(), residual_scale=gs, **common
                    ),
                )
                ref = hc_prepare_reference(nx, wd, wu, residual=nr_ref, residual_scale=ns, **common)
                _assert_close(g_res, ref, rtol=rtol, atol=atol)
                torch.testing.assert_close(gr, nr_ref, rtol=1e-2, atol=1e-2)

    torch.manual_seed(4310)
    x_stream = torch.randn(2, 3, g, h, device=device, dtype=_BF16) * 0.5
    backing_gpu = torch.randn(2, 6, g, h, device=device, dtype=_BF16) * 0.5
    backing_ref = backing_gpu.clone()
    res_gpu, res_ref = backing_gpu[:, ::2], backing_ref[:, ::2]
    with torch.inference_mode():
        for norm_cfg in (None, Norm.rms(nw, eps=1e-6)):
            got = hc_prepare(x_stream, wd, wu, inject_weight=wi, residual=res_gpu, norm=norm_cfg)
            ref = hc_prepare_reference(
                x_stream, wd, wu, inject_weight=wi, residual=res_ref, norm=norm_cfg
            )
            _assert_close(got, ref, rtol=rtol, atol=atol)
            torch.testing.assert_close(backing_gpu, backing_ref, rtol=1e-2, atol=1e-2)


# ---------------------------------------------------------------------------
# hc_prepare: down_scale compile, GraphWorkspace, custom_op AOT/opcheck/AD
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _DEVICES)
def test_hc_prepare_down_scale_dynamic_compile(device: str) -> None:
    """Verify fullgraph=True, dynamic=True compiles down_scale in 1 frame across dynamic rows."""
    torch.manual_seed(4430)
    wd, wu, db, _, _, _ = _make_hc_weights(
        (4, 256, 64), device=device, dtype=_BF16, inject_mode="none", with_bias=True, std=0.2
    )

    with (
        _single_frame_compile(
            lambda inp: hc_prepare(inp, wd, wu, down_bias=db, down_scale=0.25)
        ) as compiled_const,
        torch.inference_mode(),
    ):
        for rows in (3, 4, 19, 48):
            x = torch.randn(rows, 4, 256, device=device, dtype=_BF16) * 0.5
            torch.testing.assert_close(
                compiled_const(x),
                hc_prepare_reference(x, wd, wu, down_bias=db, down_scale=0.25),
                rtol=1e-2,
                atol=1e-2,
            )

    torch.compiler.reset()
    compiled_var = torch.compile(
        lambda inp, scale: hc_prepare(inp, wd, wu, down_bias=db, down_scale=scale),
        backend="eager",
        fullgraph=True,
        dynamic=True,
    )
    x4 = torch.randn(4, 4, 256, device=device, dtype=_BF16) * 0.5
    with torch.inference_mode():
        for sc in (0.5, 0.25, 0.125):
            torch.testing.assert_close(
                compiled_var(x4, sc),
                hc_prepare_reference(x4, wd, wu, down_bias=db, down_scale=sc),
                rtol=1e-2,
                atol=1e-2,
            )
        for bad in (math.nan, math.inf, -math.inf):
            with pytest.raises((ValueError, RuntimeError)):
                compiled_var(x4, bad)

    # Compiled BF16 prefill with omitted down_scale=None stays on fused F.linear (no torch.mm).
    torch.compiler.reset()
    captured: list[torch.fx.GraphModule] = []
    compiled_prefill = torch.compile(
        lambda inp: hc_prepare(inp, wd, wu, down_bias=db),
        fullgraph=True,
        dynamic=False,
        backend=lambda gm, _in: (captured.append(gm), gm.forward)[1],
    )
    with torch.inference_mode():
        x256 = torch.randn(256, 4, 256, device=device, dtype=_BF16) * 0.5
        torch.testing.assert_close(
            compiled_prefill(x256),
            hc_prepare_reference(x256, wd, wu, down_bias=db),
            rtol=1e-2,
            atol=1e-2,
        )
    assert len(captured) == 1
    assert not any(
        n.op == "call_function" and n.target is torch.mm for n in captured[0].graph.nodes
    )


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", [_BF16, _FP16], ids=["bf16", "fp16"])
def test_hc_prepare_tc_graph_workspace_replays(
    device: str, dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify fused BF16 & FP16 TC hc_prepare uses GraphWorkspace with zero memsets."""
    torch.manual_seed(4500)
    rows, g, h, rank = 6, 4, 2048, 256
    x_buf = torch.randn(rows, g, h, device=device, dtype=dtype) * 0.5
    w = _make_hc_weights((g, h, rank), device=device, dtype=dtype, with_bias=True, std=0.02)
    kw = _hc_kw(w, down_scale=0.25)
    with torch.inference_mode():
        _ = hc_prepare(x_buf, w[0], w[1], **kw)
    torch.cuda.synchronize()

    workspace, graph = GraphWorkspace(device), torch.cuda.CUDAGraph()
    zeros_calls, real_zeros = 0, torch.zeros

    def _counting_zeros(*args: object, **kwargs: object) -> torch.Tensor:
        nonlocal zeros_calls
        zeros_calls += 1
        return real_zeros(*args, **kwargs)  # type: ignore[call-overload]

    # Capture 5 calls (> 4-slot ping-pong ring) to prove counter ring wraparound & self-reset.
    monkeypatch.setattr(torch, "zeros", _counting_zeros)
    try:
        with (
            torch.inference_mode(),
            workspace,
            torch.cuda.graph(graph),
            capture_triton_launches() as launched,
        ):
            outs = [hc_prepare(x_buf, w[0], w[1], **kw) for _ in range(5)]
    finally:
        monkeypatch.undo()
    torch.cuda.synchronize()

    assert zeros_calls == 0
    assert launched == ["hc_down_tc_kernel", "hc_up_mix_packed_tc_kernel"] * 5

    rtol, atol = standard_dtype_tolerance(dtype)
    with torch.inference_mode():
        for step in range(10):
            torch.manual_seed(4600 + step)
            x_step = torch.randn(rows, g, h, device=device, dtype=dtype) * 0.5
            x_buf.copy_(x_step)
            graph.replay()
            torch.cuda.synchronize()
            ref = hc_prepare_reference(x_step, w[0], w[1], **kw)
            for out_pair in outs:
                _assert_close(out_pair, ref, rtol=rtol, atol=atol)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", [_BF16, _FP16], ids=["bf16", "fp16"])
@pytest.mark.parametrize(
    ("rows", "g", "h", "rank"),
    [pytest.param(6, 4, 256, 64, id="splitk-gt1"), pytest.param(4, 2, 32, 16, id="splitk1")],
)
def test_hc_prepare_custom_op_aot_and_opcheck(
    device: str, dtype: torch.dtype, rows: int, g: int, h: int, rank: int
) -> None:
    """Verify piper_kernels::hc_prepare emits 1 non-mutating AOT node, 2 kernels, and opcheck."""
    torch.manual_seed(4800 + rank)
    x = torch.randn(rows, g, h, device=device, dtype=dtype) * 0.5
    wd, wu, db, _, wi, _ = _make_hc_weights(
        (g, h, rank), device=device, dtype=dtype, with_bias=True, std=0.05
    )

    captured_fw: list[torch.fx.GraphModule] = []
    torch.compiler.reset()
    compiled = torch.compile(
        hc_prepare,
        fullgraph=True,
        backend=aot_autograd(fw_compiler=lambda gm, _in: (captured_fw.append(gm), gm.forward)[1]),
    )
    with torch.inference_mode():
        got, launches = record_triton_launches(partial(compiled, x, wd, wu))
        ref = hc_prepare_reference(x, wd, wu)

    rtol, atol = standard_dtype_tolerance(dtype)
    _assert_close(got, ref, rtol=rtol, atol=atol)
    assert launches == ["hc_down_tc_kernel", "hc_up_mix_packed_tc_kernel"]
    assert len(captured_fw) == 1
    nodes = list(captured_fw[0].graph.nodes)
    assert (
        sum(
            n.op == "call_function" and n.target is torch.ops.piper_kernels.hc_prepare.default
            for n in nodes
        )
        == 1
    )
    assert not any(
        n.op == "call_function" and n.target is torch.ops.aten.zeros.default for n in nodes
    )
    output_args = next(n for n in nodes if n.op == "output").args[0]
    assert isinstance(output_args, tuple)
    assert len(output_args) == 1

    with torch.inference_mode():
        torch.library.opcheck(
            torch.ops.piper_kernels.hc_prepare.default,
            (x, wd, wu, db, None, wi, None, "silu", 0.25),
            test_utils=(
                "test_schema",
                "test_autograd_registration",
                "test_faketensor",
                "test_aot_dispatch_dynamic",
            ),
        )


def test_hc_prepare_custom_op_direct_validation_and_autograd() -> None:
    """Verify Tier-1 custom_op rejects reverse/forward AD, CPU, and invalid metadata directly."""
    op = torch.ops.piper_kernels.hc_prepare.default
    g, h, rank = 4, 64, 16
    flat = g * h
    cx, cwd, cwu = torch.randn(2, g, h), torch.randn(rank, flat), torch.randn(flat, rank)
    mx = torch.empty((2, g, h), device="meta", dtype=_BF16)
    mwd = torch.empty((rank, flat), device="meta", dtype=_BF16)
    mwu = torch.empty((flat, rank), device="meta", dtype=_BF16)

    mb, mi = op(mx, mwd, mwu)
    assert (mb.shape, mi.shape) == ((2, h), (0,))
    _expect_err("requires a supported CUDA or ROCm GPU", partial(op, cx, cwd, cwu))
    _expect_err(
        "inference-only", partial(op, cx.detach().requires_grad_(True), cwd, cwu), RuntimeError
    )
    _expect_err(
        "inference-only", partial(op, mx.detach().requires_grad_(True), mwd, mwu), RuntimeError
    )

    with forward_ad.dual_level():
        dual_mx = forward_ad.make_dual(mx, torch.empty_like(mx))
        _expect_err("inference-only", partial(op, dual_mx, mwd, mwu), RuntimeError)
        with torch.no_grad():
            _expect_err("inference-only", partial(op, dual_mx, mwd, mwu), RuntimeError)

    with FakeTensorMode():
        fx_c, fwd_c, fwu_c = (
            torch.empty((2, g, h), dtype=_BF16),
            torch.empty((rank, flat), dtype=_BF16),
            torch.empty((flat, rank), dtype=_BF16),
        )
        fx_g, fwd_g, fwu_g = (
            torch.empty((2, g, h), device="cuda", dtype=_BF16),
            torch.empty((rank, flat), device="cuda", dtype=_BF16),
            torch.empty((flat, rank), device="cuda", dtype=_BF16),
        )
        _expect_err("requires a supported CUDA or ROCm GPU", partial(op, fx_c, fwd_c, fwu_c))
        _expect_err(
            "inference-only",
            partial(op, fx_g.detach().requires_grad_(True), fwd_g, fwu_g),
            RuntimeError,
        )
        _expect_err(
            "activation", partial(op, fx_g, fwd_g, fwu_g, None, None, None, None, "gelu", None)
        )
        _expect_err(
            "down_scale", partial(op, fx_g, fwd_g, fwu_g, None, None, None, None, "silu", math.nan)
        )
        _expect_err(
            "inject_bias requires inject_weight",
            partial(
                op,
                fx_g,
                fwd_g,
                fwu_g,
                None,
                None,
                None,
                torch.empty((g,), device="cuda", dtype=_BF16),
            ),
        )
        with forward_ad.dual_level():
            dual_fg = forward_ad.make_dual(fx_g, torch.empty_like(fx_g))
            with torch.no_grad():
                _expect_err("inference-only", partial(op, dual_fg, fwd_g, fwu_g), RuntimeError)


def test_hc_prepare_forward_ad_preserves_jvp_and_direct_gpu_empty() -> None:
    """Verify public hc_prepare preserves forward-mode AD JVP and direct GPU empty/AD checks."""
    g, h, rank = 4, 64, 16
    flat = g * h
    mx = torch.empty((2, g, h), device="meta", dtype=_BF16)
    mwd = torch.empty((rank, flat), device="meta", dtype=_BF16)
    mwu = torch.empty((flat, rank), device="meta", dtype=_BF16)
    with forward_ad.dual_level():
        meta_out = hc_prepare(forward_ad.make_dual(mx, torch.empty_like(mx)), mwd, mwu)
        assert isinstance(meta_out, torch.Tensor)
        assert forward_ad.unpack_dual(meta_out).tangent is not None

    if not torch.cuda.is_available():
        return

    torch.manual_seed(4850)
    gx = torch.randn(4, g, h, device="cuda", dtype=_FP32) * 0.5
    gwd = torch.randn(rank, flat, device="cuda", dtype=_FP32) * 0.1
    gwu = torch.randn(flat, rank, device="cuda", dtype=_FP32) * 0.1
    with forward_ad.dual_level():
        dual_gx = forward_ad.make_dual(gx, torch.randn_like(gx))
        got, ref = hc_prepare(dual_gx, gwd, gwu), hc_prepare_reference(dual_gx, gwd, gwu)
        assert isinstance(got, torch.Tensor)
        assert isinstance(ref, torch.Tensor)
        got_p, got_t = forward_ad.unpack_dual(got)
        ref_p, ref_t = forward_ad.unpack_dual(ref)
        assert got_t is not None
        assert ref_t is not None
        _assert_close((got_p, got_t), (ref_p, ref_t), rtol=1e-4, atol=1e-4)

    op = torch.ops.piper_kernels.hc_prepare.default
    ex = torch.empty((0, g, h), device="cuda", dtype=_BF16)
    ewd = torch.randn(rank, flat, device="cuda", dtype=_BF16)
    ewu = torch.randn(flat, rank, device="cuda", dtype=_BF16)
    with torch.inference_mode():
        eb, ei = op(ex, ewd, ewu)
        assert (eb.shape, ei.shape) == ((0, h), (0,))
    _expect_err(
        "inference-only", partial(op, gx.to(_BF16).requires_grad_(True), ewd, ewu), RuntimeError
    )


@pytest.mark.gpu
@_gpu
def test_hyper_connections_empty_tensors_reject_unsupported_gpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    g, h, rank = 4, 64, 16
    flat = g * h
    x0 = torch.empty((0, g, h), device="cuda", dtype=_BF16)
    wd = torch.randn((rank, flat), device="cuda", dtype=_BF16)
    wu = torch.randn((flat, rank), device="cuda", dtype=_BF16)
    mhc_w = torch.randn((g * (g + 2), flat), device="cuda", dtype=_FP32)
    gate0 = torch.empty((0, g, h), device="cuda", dtype=_BF16)
    h_pre = torch.full((g,), 0.25, device="cuda", dtype=_FP32)
    br0 = torch.empty((0, h), device="cuda", dtype=_BF16)
    h_res0 = torch.empty((0, g, g), device="cuda", dtype=_FP32)
    h_post0 = torch.empty((0, g), device="cuda", dtype=_FP32)
    out0 = torch.zeros((0, g, h), device="cuda", dtype=_BF16)
    out_ver = out0._version

    mock_cuda_target(monkeypatch, (7, 5))
    for fn in (
        partial(hc_prepare, x0, wd, wu),
        partial(mhc_prepare, x0, mhc_w),
        partial(hc_gate_mix, gate0, x0),
        partial(stream_combine, x0, h_pre),
        partial(stream_step, x0, br0, h_res0, h_post0, out=out0),
    ):
        _expect_err("requires a supported CUDA or ROCm GPU", fn)
    assert out0._version == out_ver


@triton.jit
def _pdl_delayed_fill_bf16_kernel(out_ptr, numel, val, delay_ns, block: tl.constexpr) -> None:
    """Signal PDL dependents, sleep, then materialize ``out_ptr`` (Blackwell race probe)."""
    tl.extra.cuda.gdc_launch_dependents()
    tl.inline_asm_elementwise(
        asm="nanosleep.u32 $1;",
        constraints="=r,r",
        args=[delay_ns],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )
    offs = tl.program_id(0) * block + tl.arange(0, block)
    tl.store(out_ptr + offs, tl.full((block,), val, dtype=tl.bfloat16), mask=offs < numel)


@pytest.mark.gpu
@pytest.mark.skipif(not sm12x_available(), reason="requires NVIDIA SM120+ PDL hardware")
@pytest.mark.parametrize(
    ("batch", "quantized", "expected_entry_kernel"),
    [
        pytest.param(1, False, "hc_down_m1_kernel", id="bf16-m1"),
        pytest.param(4, False, "hc_down_tc_kernel", id="bf16-tc-m4"),
        pytest.param(1, True, "hc_down_int8_m1_nvidia_kernel", id="int8-m1"),
        pytest.param(4, True, "hc_prep_int8_streams_kernel", id="int8-tc-m4"),
    ],
)
def test_gpu_hc_prepare_pdl_waits_for_preceding_pdl_producer(
    batch: int, quantized: bool, expected_entry_kernel: str
) -> None:
    """Primary-only hc_prepare entry kernels must not launch early behind a PDL producer."""
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(9100 + batch * 17 + int(quantized))
    g, h, rank = 4, 256, 64
    w_down_hp = torch.randn((rank, g * h), device=dev, dtype=_BF16, generator=gen) * 0.1
    w_up_hp = torch.randn((g * h, rank), device=dev, dtype=_BF16, generator=gen) * 0.1
    if quantized:
        w_down: Any = ConvRotInt8Tensor.from_hp(w_down_hp, group_size=64)
        w_up: Any = ConvRotInt8Tensor.from_hp(w_up_hp, group_size=64)
    else:
        w_down, w_up = w_down_hp, w_up_hp

    x = torch.zeros((batch, g, h), device=dev, dtype=_BF16)
    with torch.inference_mode():
        ref = hc_prepare(torch.ones_like(x), w_down, w_up)
        zero_out = hc_prepare(torch.zeros_like(x), w_down, w_up)
        assert isinstance(ref, torch.Tensor)
        assert isinstance(zero_out, torch.Tensor)
        assert not torch.equal(ref, zero_out)

        block = 256
        grid = ((x.numel() + block - 1) // block,)
        _pdl_delayed_fill_bf16_kernel[grid](x, x.numel(), 1.0, 1, block=block)
        with capture_triton_launches() as launched:
            _ = hc_prepare(x, w_down, w_up)
        assert launched[:1] == [expected_entry_kernel], launched
        torch.cuda.synchronize()

        for step in range(6):
            x.zero_()
            _pdl_delayed_fill_bf16_kernel[grid](x, x.numel(), 1.0, 500_000, block=block)
            out = hc_prepare(x, w_down, w_up)
            torch.cuda.synchronize()
            assert isinstance(out, torch.Tensor)
            assert torch.equal(out, ref), f"eager PDL race at step {step}"

        graph_out = torch.empty_like(ref)
        workspace = GraphWorkspace(dev)
        graph = torch.cuda.CUDAGraph()
        with workspace, torch.cuda.graph(graph):
            x.zero_()
            _pdl_delayed_fill_bf16_kernel[grid](x, x.numel(), 1.0, 500_000, block=block)
            out_ = hc_prepare(x, w_down, w_up)
            assert isinstance(out_, torch.Tensor)
            graph_out.copy_(out_)
        for step in range(6):
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(graph_out, ref), f"CUDA Graph PDL race at step {step}"
