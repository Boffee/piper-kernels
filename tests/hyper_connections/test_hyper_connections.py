"""Contract, numerical, strided, and torch.compile tests for Hyper-Connections ops."""

from __future__ import annotations

import math
from collections.abc import Callable

import pytest
import torch
from _oracles import standard_dtype_tolerance
from _triton_inspection import capture_triton_launches
from torch._dynamo.backends.common import aot_autograd
from torch._dynamo.testing import CompileCounterWithBackend
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.autograd import forward_ad

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops import (
    GraphWorkspace,
    Norm,
    ResidualScaleMode,
    hc_gate_mix,
    hc_prepare,
    mhc_prepare,
    stream_combine,
    stream_step,
)
from piper_kernels.ops._hyper_connections._amd import backend as amd_backend
from piper_kernels.ops._hyper_connections._nvidia import backend as nv_backend
from piper_kernels.ops._hyper_connections.contracts import HcPrepareInputs, HcPrepareTcPlan
from piper_kernels.ops._hyper_connections.dispatch import apply_hc_prologue_standalone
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

_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm")
_multi_gpu = pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires >= 2 GPUs")

_DEVICES = [
    pytest.param("cuda", marks=[pytest.mark.gpu, _gpu]),
]


def _plan_int8_tc(
    target: AcceleratorTarget,
    inputs: HcPrepareInputs,
    *,
    num_sms: int,
) -> HcPrepareTcPlan:
    backend = amd_backend.BACKEND if target.is_amd_hip else nv_backend.BACKEND
    return backend.plan_int8_tc(target, inputs, num_sms=num_sms)


def _tc_max_fused_rows(device: str) -> int:
    target = AcceleratorTarget.from_device(torch.device(device))
    backend = amd_backend.BACKEND if target.is_amd_hip else nv_backend.BACKEND
    return backend.plan_tc(
        target,
        HcPrepareInputs(num_streams=4, hidden_dim=512, rank=128, n_down=132, total_rows=4),
        num_sms=32,
    ).max_fused_rows


def _record_triton_launches[T](fn: Callable[[], T]) -> tuple[T, list[str]]:
    with capture_triton_launches() as launched:
        result = fn()
    return result, launched


# ---------------------------------------------------------------------------
# hc_gate_mix GPU & contract tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    ("dtype", "flat_gate", "num_groups", "hidden_dim"),
    [
        pytest.param(torch.bfloat16, False, 1, 256, id="bf16-unflat-g1-h256"),
        pytest.param(torch.float16, True, 1, 256, id="fp16-flat-g1-h256"),
        pytest.param(torch.bfloat16, True, 4, 2048, id="bf16-flat-g4-h2048"),
        pytest.param(torch.float32, False, 4, 2048, id="fp32-unflat-g4-h2048"),
        pytest.param(torch.float16, False, 4, 5120, id="fp16-unflat-g4-h5120"),
        pytest.param(torch.float32, True, 4, 5120, id="fp32-flat-g4-h5120"),
        pytest.param(torch.bfloat16, False, 12, 512, id="bf16-unflat-g12-h512"),
        pytest.param(torch.float16, True, 12, 512, id="fp16-flat-g12-h512"),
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
    rtol, atol = standard_dtype_tolerance(dtype)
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


# ---------------------------------------------------------------------------
# mhc_prepare, stream_combine, and stream_step GPU & contract tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    ("dtype", "fp32_weight", "with_bias", "num_streams", "hidden_dim"),
    [
        pytest.param(torch.bfloat16, False, False, 1, 96, id="bf16-match-nobias-g1"),
        pytest.param(torch.float16, True, True, 1, 96, id="fp16-fp32w-bias-g1"),
        pytest.param(torch.float32, False, True, 2, 160, id="fp32-match-bias-g2"),
        pytest.param(torch.bfloat16, True, False, 2, 160, id="bf16-fp32w-nobias-g2"),
        pytest.param(torch.bfloat16, False, True, 4, 3072, id="bf16-match-bias-g4"),
        pytest.param(torch.bfloat16, True, False, 4, 3072, id="bf16-fp32w-nobias-g4"),
        pytest.param(torch.float16, False, False, 4, 3072, id="fp16-match-nobias-g4"),
        pytest.param(torch.float32, True, True, 4, 3072, id="fp32-fp32w-bias-g4"),
        pytest.param(torch.bfloat16, True, True, 6, 128, id="bf16-fp32w-bias-g6"),
        pytest.param(torch.float16, False, False, 6, 128, id="fp16-match-nobias-g6"),
        pytest.param(torch.float32, False, True, 8, 64, id="fp32-match-bias-g8-fb"),
        pytest.param(torch.bfloat16, True, False, 8, 64, id="bf16-fp32w-nobias-g8-fb"),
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
    flat_dim = num_streams * hidden_dim
    out_dim = num_streams * (num_streams + 2)
    x = torch.randn(batch, seq, num_streams, hidden_dim, device=device, dtype=dtype) * 0.25
    w_dtype = torch.float32 if fp32_weight else dtype
    w = torch.randn(out_dim, flat_dim, device=device, dtype=w_dtype) * (0.25 / math.sqrt(flat_dim))
    bias = (torch.randn(out_dim, device=device, dtype=w_dtype) * 0.1) if with_bias else None

    with torch.inference_mode():
        (branch_in, h_res, h_post), launches = _record_triton_launches(
            lambda: mhc_prepare(x, w, bias)
        )
        ref_in, ref_res, ref_post = mhc_prepare_reference(x, w, bias)

    if num_streams <= 6:
        assert "mhc_rms_proj_kernel" in launches
        assert "mhc_sinkhorn_kernel" in launches
        assert "stream_combine_kernel" in launches
    else:
        assert not launches

    rtol, atol = standard_dtype_tolerance(dtype)
    torch.testing.assert_close(branch_in, ref_in, rtol=rtol, atol=atol)
    torch.testing.assert_close(h_res, ref_res, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(h_post, ref_post, rtol=1e-3, atol=1e-3)
    # Doubly-stochastic Sinkhorn-Knopp invariant: every row and column sums to ~1.
    ones = torch.ones((batch, seq, num_streams), device=device, dtype=torch.float32)
    torch.testing.assert_close(h_res.sum(dim=-1), ones, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(h_res.sum(dim=-2), ones, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    ("dtype", "branch_fp32", "num_streams", "hidden_dim"),
    [
        pytest.param(torch.bfloat16, False, 1, 96, id="bf16-match-g1"),
        pytest.param(torch.float16, True, 1, 96, id="fp16-fp32br-g1"),
        pytest.param(torch.float32, False, 2, 160, id="fp32-match-g2"),
        pytest.param(torch.bfloat16, True, 2, 160, id="bf16-fp32br-g2"),
        pytest.param(torch.bfloat16, False, 4, 3072, id="bf16-match-g4"),
        pytest.param(torch.float16, False, 4, 3072, id="fp16-match-g4"),
        pytest.param(torch.float32, True, 4, 3072, id="fp32-fp32br-g4"),
        pytest.param(torch.bfloat16, True, 8, 512, id="bf16-fp32br-g8"),
        pytest.param(torch.float16, False, 8, 512, id="fp16-match-g8"),
        pytest.param(torch.bfloat16, False, 10, 128, id="bf16-match-g10-fb"),
    ],
)
def test_stream_step_full_matrix_matches_reference_and_inplace(
    device: str,
    dtype: torch.dtype,
    branch_fp32: bool,
    num_streams: int,
    hidden_dim: int,
) -> None:
    torch.manual_seed(1400 + num_streams * 29 + hidden_dim)
    batch, seq = 2, 19
    x = torch.randn(batch, seq, num_streams, hidden_dim, device=device, dtype=dtype) * 0.25
    br_dtype = torch.float32 if branch_fp32 else dtype
    branch = torch.randn(batch, seq, hidden_dim, device=device, dtype=br_dtype) * 0.25
    h_res = torch.softmax(
        torch.randn(batch, seq, num_streams, num_streams, device=device, dtype=torch.float32),
        dim=-1,
    )
    h_post = 2.0 * torch.sigmoid(
        torch.randn(batch, seq, num_streams, device=device, dtype=torch.float32)
    )

    with torch.inference_mode():
        y_oop, launches = _record_triton_launches(lambda: stream_step(x, branch, h_res, h_post))
        y_ref = stream_step_reference(x, branch, h_res, h_post)

        # Disjoint caller-owned out with NaN guard columns.
        backing = torch.full(
            (batch, seq, num_streams, hidden_dim + 16), float("nan"), device=device, dtype=dtype
        )
        out_view = backing[..., :hidden_dim]
        y_disjoint = stream_step(x, branch, h_res, h_post, out=out_view)

        # In-place zero-extra-VRAM update (out is x).
        x_inplace = x.clone()
        y_inplace = stream_step(x_inplace, branch, h_res, h_post, out=x_inplace)

    if num_streams <= 8:
        assert launches == ["stream_step_kernel"]
    else:
        assert not launches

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
    sample_rows = [0, 1, 32_767, 65_534, 65_535, 65_536, 69_998, 69_999]
    x = torch.randn(rows, num_streams, hidden_dim, device=device, dtype=torch.bfloat16) * 0.25
    w = (
        torch.randn(
            num_streams * (num_streams + 2),
            num_streams * hidden_dim,
            device=device,
            dtype=torch.float32,
        )
        * 0.02
    )
    branch = torch.randn(rows, hidden_dim, device=device, dtype=torch.bfloat16) * 0.25

    with torch.inference_mode():
        (branch_in, h_res, h_post), prep_launches = _record_triton_launches(
            lambda: mhc_prepare(x, w)
        )
        x_mut = x.clone()
        combined, comb_launches = _record_triton_launches(
            lambda: stream_step(x_mut, branch, h_res, h_post, out=x_mut)
        )
        ref_in, ref_res, ref_post = mhc_prepare_reference(x[sample_rows], w)
        ref_comb = stream_step_reference(x[sample_rows], branch[sample_rows], ref_res, ref_post)

    assert prep_launches == ["mhc_rms_proj_kernel", "mhc_sinkhorn_kernel", "stream_combine_kernel"]
    assert comb_launches == ["stream_step_kernel"]
    torch.testing.assert_close(branch_in[sample_rows], ref_in, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(h_res[sample_rows], ref_res, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(h_post[sample_rows], ref_post, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(combined[sample_rows], ref_comb, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("device", _DEVICES)
def test_mhc_strided_and_folded(device: str) -> None:
    torch.manual_seed(1700)
    num_streams, hidden_dim = 4, 256
    flat_dim = num_streams * hidden_dim
    out_dim = num_streams * (num_streams + 2)
    w_raw = torch.randn(out_dim, flat_dim, device=device, dtype=torch.float32) * 0.02
    nw = torch.randn(flat_dim, device=device, dtype=torch.float32) * 0.1 + 1.0
    alphas = torch.cat(
        [
            torch.full((num_streams,), 0.05, device=device),
            torch.full((num_streams,), 0.07, device=device),
            torch.full((num_streams * num_streams,), 0.1, device=device),
        ]
    )
    w_folded = w_raw * alphas[:, None] * nw[None, :]
    bias = torch.randn(out_dim, device=device, dtype=torch.float32) * 0.1

    # Strided leading dims + verify folded weight/bias matches explicit unpacked mHC math.
    x_backing = torch.randn(2, 8, num_streams, hidden_dim, device=device, dtype=torch.bfloat16)
    x_s = x_backing[:, ::2]
    b_s = torch.randn(2, 8, hidden_dim, device=device, dtype=torch.bfloat16)[:, ::2]
    with torch.inference_mode():
        bi_s, hr_s, hp_s = mhc_prepare(x_s, w_folded, bias)
        x_f = x_s.float().reshape(2, 4, flat_dim)
        x_norm = x_f * torch.rsqrt(x_f.square().mean(dim=-1, keepdim=True) + 1e-6) * nw
        phi_unpacked = torch.matmul(x_norm, w_raw.T) * alphas + bias
        ref_pre = torch.sigmoid(phi_unpacked[..., :num_streams])
        ref_hp_s = 2.0 * torch.sigmoid(phi_unpacked[..., num_streams : 2 * num_streams])
        res_logits = phi_unpacked[..., 2 * num_streams :].reshape(2, 4, num_streams, num_streams)
        ref_hr_s = torch.exp(res_logits - res_logits.amax(dim=(-2, -1), keepdim=True))
        for _ in range(20):
            ref_hr_s = ref_hr_s / (ref_hr_s.sum(dim=-1, keepdim=True) + 1e-6)
            ref_hr_s = ref_hr_s / (ref_hr_s.sum(dim=-2, keepdim=True) + 1e-6)
        ref_bi_s = (ref_pre.unsqueeze(-1) * x_s.float()).sum(dim=-2).to(x_s.dtype)
        torch.testing.assert_close(bi_s, ref_bi_s, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(hr_s, ref_hr_s, rtol=1e-3, atol=1e-3)
        torch.testing.assert_close(hp_s, ref_hp_s, rtol=1e-3, atol=1e-3)

        x_s_clone = x_s.clone()
        comb_s = stream_step(x_s_clone, b_s, hr_s, hp_s, out=x_s_clone)
        torch.testing.assert_close(
            comb_s, stream_step_reference(x_s, b_s, hr_s, hp_s), rtol=1e-2, atol=1e-2
        )

    # 2-D single-token input with zero sinkhorn_eps and zeroed res weights.
    with torch.inference_mode():
        x_2d = x_s[0, 0].contiguous()
        b_1d = b_s[0, 0].contiguous()
        w_zero_res = w_folded.clone()
        w_zero_res[2 * num_streams :] = 0.0
        bi_2d, hr_2d, hp_2d = mhc_prepare(x_2d, w_zero_res, sinkhorn_eps=0.0)
        ref_bi_2d, ref_hr_2d, ref_hp_2d = mhc_prepare_reference(x_2d, w_zero_res, sinkhorn_eps=0.0)
        torch.testing.assert_close(bi_2d, ref_bi_2d, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(hr_2d, ref_hr_2d, rtol=1e-3, atol=1e-3)
        torch.testing.assert_close(hp_2d, ref_hp_2d, rtol=1e-3, atol=1e-3)
        x_2d_mut = x_2d.clone()
        comb_2d = stream_step(x_2d_mut, b_1d, hr_2d, hp_2d, out=x_2d_mut)
        torch.testing.assert_close(
            comb_2d, stream_step_reference(x_2d, b_1d, hr_2d, hp_2d), rtol=1e-2, atol=1e-2
        )


@pytest.mark.parametrize("device", _DEVICES)
def test_mhc_prepare_fp16_large_fp32_weights(device: str) -> None:
    """Verify FP16 inputs with FP32 weights exceeding FP16 max (65504) stay finite and accurate."""
    x = torch.ones((2, 4, 64), device=device, dtype=torch.float16)
    w = torch.full((24, 256), 100_000.0, device=device, dtype=torch.float32)
    with torch.inference_mode():
        bi, hr, hp = mhc_prepare(x, w)
        ref_bi, ref_hr, ref_hp = mhc_prepare_reference(x, w)
    torch.testing.assert_close(bi, ref_bi, rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(hr, ref_hr, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(hp, ref_hp, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("device", _DEVICES)
def test_mhc_autograd(device: str) -> None:
    torch.manual_seed(1710)
    num_streams, hidden_dim = 4, 64
    out_dim = num_streams * (num_streams + 2)
    xg = torch.randn(
        3, num_streams, hidden_dim, device=device, dtype=torch.float32, requires_grad=True
    )
    wg = torch.randn(out_dim, num_streams * hidden_dim, device=device, dtype=torch.float32) * 0.02
    wg.requires_grad_(True)
    bias_g = torch.randn(out_dim, device=device, dtype=torch.float32, requires_grad=True)
    bg = torch.randn(3, hidden_dim, device=device, dtype=torch.float32, requires_grad=True)
    bi_g, hr_g, hp_g = mhc_prepare(xg, wg, bias_g)
    out_g = stream_step(xg, bg + bi_g, hr_g, hp_g)
    out_g.sum().backward()
    for t in (xg, wg, bias_g, bg):
        assert t.grad is not None
        assert torch.isfinite(t.grad).all()


@pytest.mark.parametrize("device", _DEVICES)
def test_mhc_compile_and_cudagraph(device: str) -> None:
    torch.manual_seed(1750)
    num_streams, hidden_dim = 4, 256
    flat_dim = num_streams * hidden_dim
    out_dim = num_streams * (num_streams + 2)
    w = torch.randn(out_dim, flat_dim, device=device, dtype=torch.float32) * 0.02
    bias = torch.randn(out_dim, device=device, dtype=torch.float32) * 0.1

    # Full-graph dynamic torch.compile for prepare, out-of-place step, and in-place step.
    def _step_fn(
        x_in: torch.Tensor,
        br_in: torch.Tensor,
        w_in: torch.Tensor,
        bias_in: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bi, hr, hp = mhc_prepare(x_in, w_in, bias_in)
        oop = stream_step(x_in, br_in, hr, hp)
        stream_step(x_in, br_in, hr, hp, out=x_in)
        return bi, oop

    torch.compiler.reset()
    counter = CompileCounterWithBackend("inductor")
    compiled = torch.compile(_step_fn, backend=counter, fullgraph=True, dynamic=True)
    with torch.inference_mode():
        for rows in (3, 19):
            xc = torch.randn(rows, num_streams, hidden_dim, device=device, dtype=torch.bfloat16)
            xc_orig = xc.clone()
            brc = torch.randn(rows, hidden_dim, device=device, dtype=torch.bfloat16)
            bi_c, oop_c = compiled(xc, brc, w, bias)
            ref_bi, ref_hr, ref_hp = mhc_prepare_reference(xc_orig, w, bias)
            ref_comb = stream_step_reference(xc_orig, brc, ref_hr, ref_hp)
            torch.testing.assert_close(bi_c, ref_bi, rtol=1e-2, atol=1e-2)
            torch.testing.assert_close(oop_c, ref_comb, rtol=1e-2, atol=1e-2)
            torch.testing.assert_close(xc, ref_comb, rtol=1e-2, atol=1e-2)
    assert counter.frame_count == 1

    # CUDA/HIP Graph capture and replay (prepare + in-place step).
    with torch.inference_mode():
        gx = torch.randn(8, num_streams, hidden_dim, device=device, dtype=torch.bfloat16)
        gb = torch.randn(8, hidden_dim, device=device, dtype=torch.bfloat16)
        g_in_buf = gx.clone()
        _ = mhc_prepare(g_in_buf, w, bias)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            g_bi, g_hr, g_hp = mhc_prepare(gx, w, bias)
            stream_step(gx, gb, g_hr, g_hp, out=gx)
        nx = torch.randn_like(gx)
        nb = torch.randn_like(gb)
        gx.copy_(nx)
        gb.copy_(nb)
        graph.replay()
        torch.cuda.synchronize()
        ref_bi_g, ref_hr_g, ref_hp_g = mhc_prepare_reference(nx, w, bias)
        torch.testing.assert_close(g_bi, ref_bi_g, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(
            gx, stream_step_reference(nx, nb, ref_hr_g, ref_hp_g), rtol=1e-2, atol=1e-2
        )


@pytest.mark.gpu
@_gpu
@_multi_gpu
def test_mhc_non_current_gpu_device() -> None:
    """Verify mhc_prepare, stream_combine, and stream_step run on cuda:1 while cuda:0 is active."""
    torch.cuda.set_device(0)
    dev1 = torch.device("cuda:1")
    x = torch.randn(8, 4, 128, device=dev1, dtype=torch.bfloat16)
    w = torch.randn(24, 512, device=dev1, dtype=torch.float32) * 0.02
    br = torch.randn(8, 128, device=dev1, dtype=torch.bfloat16)
    h_pre = torch.full((4,), 0.25, device=dev1, dtype=torch.float32)
    with torch.inference_mode():
        bi, hr, hp = mhc_prepare(x, w)
        y = stream_step(x, br, hr, hp)
        rc = stream_combine(x, h_pre)
        ref_bi, ref_hr, ref_hp = mhc_prepare_reference(x, w)
        ref_y = stream_step_reference(x, br, ref_hr, ref_hp)
        ref_rc = stream_combine_reference(x, h_pre)
    assert bi.device == dev1
    assert y.device == dev1
    assert rc.device == dev1
    torch.testing.assert_close(bi, ref_bi, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(y, ref_y, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(rc, ref_rc, rtol=1e-2, atol=1e-2)


def test_mhc_meta_fake_and_empty() -> None:
    # Meta device tracing (including in-place out=x and dual-read).
    mx = torch.empty((2, 5, 4, 128), device="meta", dtype=torch.bfloat16)
    mw = torch.empty((24, 512), device="meta", dtype=torch.float32)
    mb = torch.empty((2, 5, 128), device="meta", dtype=torch.bfloat16)
    m_pre = torch.empty((4,), device="meta", dtype=torch.float32)
    m_nw = torch.empty((128,), device="meta", dtype=torch.bfloat16)
    m_in, m_res, m_post = mhc_prepare(mx, mw)
    assert (m_in.shape, m_in.dtype, m_in.device.type) == ((2, 5, 128), torch.bfloat16, "meta")
    assert (m_res.shape, m_res.dtype) == ((2, 5, 4, 4), torch.float32)
    assert (m_post.shape, m_post.dtype) == ((2, 5, 4), torch.float32)
    m_comb_read = stream_combine(mx, m_pre, norm=Norm.rms(m_nw, eps=1e-5))
    assert (m_comb_read.shape, m_comb_read.dtype, m_comb_read.device.type) == (
        (2, 5, 128),
        torch.bfloat16,
        "meta",
    )
    m_comb = stream_step(mx, mb, m_res, m_post, out=mx)
    assert m_comb is mx
    m_u, m_r, m_a = stream_step(
        mx,
        mb,
        m_pre,
        m_post,
        m_pre,
        norm=Norm.rms(m_nw, eps=1e-5),
        h_pre_aux=m_pre,
        norm_aux=Norm.rms(m_nw, eps=1e-5),
        out=mx,
    )
    assert m_u is mx
    assert m_r.shape == (2, 5, 128)
    assert m_a.shape == (2, 5, 128)

    # FakeTensorMode tracing.
    with FakeTensorMode():
        fx = torch.empty((3, 4, 128), device="cuda", dtype=torch.bfloat16)
        fw = torch.empty((24, 512), device="cuda", dtype=torch.float32)
        fb = torch.empty((3, 128), device="cuda", dtype=torch.bfloat16)
        fpre = torch.empty((4,), device="cuda", dtype=torch.float32)
        fnw = torch.empty((128,), device="cuda", dtype=torch.bfloat16)
        fi, fr, fp = mhc_prepare(fx, fw)
        assert fi.shape == (3, 128)
        assert fr.shape == (3, 4, 4)
        assert fp.shape == (3, 4)
        f_sc = stream_combine(fx, fpre, norm=Norm.rms(fnw))
        assert f_sc.shape == (3, 128)
        fc, fr_out, fa_out = stream_step(
            fx, fb, fr, fp, fpre, norm=Norm.rms(fnw), h_pre_aux=fpre, norm_aux=Norm.rms(fnw), out=fx
        )
        assert fc is fx
        assert fr_out.shape == (3, 128)
        assert fa_out.shape == (3, 128)

    # Empty tensors on CPU reference (including autograd).
    xe = torch.empty((0, 4, 64), dtype=torch.float32, requires_grad=True)
    we = torch.randn((24, 256), dtype=torch.float32, requires_grad=True)
    be = torch.empty((0, 64), dtype=torch.float32, requires_grad=True)
    hpre_e = torch.randn((4,), dtype=torch.float32, requires_grad=True)
    nw_e = torch.randn((64,), dtype=torch.float32, requires_grad=True)
    bi_e, hr_e, hp_e = mhc_prepare_reference(xe, we)
    out_e, r_e = stream_step_reference(xe, be + bi_e, hr_e, hp_e, hpre_e, norm=Norm.rms(nw_e))
    assert out_e.shape == (0, 4, 64)
    assert r_e.shape == (0, 64)
    (out_e.sum() + r_e.sum()).backward()
    for t in (xe, we, be, hpre_e, nw_e):
        assert t.grad is not None


def test_mhc_validation_aliasing_and_cpu_rejection() -> None:
    # Validation error checks (CPU rejection before mutation, scalar bounds, shapes).
    cx = torch.randn(4, 4, 64, dtype=torch.bfloat16)
    cw = torch.randn(24, 256, dtype=torch.float32)
    cb = torch.randn(4, 64, dtype=torch.bfloat16)
    chr_ = torch.randn(4, 4, 4, dtype=torch.float32)
    chp = torch.randn(4, 4, dtype=torch.float32)
    chpre = torch.randn(4, dtype=torch.float32)
    cnw = torch.randn(64, dtype=torch.bfloat16)
    cout = torch.full_like(cx, 7.0)
    cout_orig = cout.clone()

    with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
        mhc_prepare(cx, cw)
    with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
        stream_combine(cx, chpre, norm=Norm.rms(cnw))
    with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
        stream_step(cx, cb, chr_, chp, out=cout)
    assert torch.equal(cout, cout_orig)

    with pytest.raises(ValueError, match="weight shape"):
        mhc_prepare(cx, torch.randn(23, 256, dtype=torch.float32))
    with pytest.raises(ValueError, match="bias shape"):
        mhc_prepare(cx, cw, torch.randn(23, dtype=torch.float32))
    with pytest.raises(ValueError, match="bias dtype must match"):
        mhc_prepare(cx, cw, torch.randn(24, dtype=torch.float16))
    with pytest.raises(ValueError, match="norm_eps must be finite and positive"):
        mhc_prepare(cx, cw, norm_eps=0.0)
    with pytest.raises(ValueError, match="sinkhorn_iters must be >= 1"):
        mhc_prepare(cx, cw, sinkhorn_iters=0)
    with pytest.raises(ValueError, match="sinkhorn_eps must be non-negative"):
        mhc_prepare(cx, cw, sinkhorn_eps=-1e-6)
    with pytest.raises(ValueError, match="post_scale must be a finite float"):
        mhc_prepare(cx, cw, post_scale=math.nan)


def test_stream_validation_and_aliasing() -> None:
    """Verify stream_combine / stream_step metadata, aliasing, and autograd validation."""
    cx = torch.randn(4, 4, 64, dtype=torch.bfloat16)
    cb = torch.randn(4, 64, dtype=torch.bfloat16)
    chr_ = torch.randn(4, 4, 4, dtype=torch.float32)
    chp = torch.randn(4, 4, dtype=torch.float32)
    chpre = torch.randn(4, dtype=torch.float32)
    cnw = torch.randn(64, dtype=torch.bfloat16)
    cout = torch.full_like(cx, 7.0)

    with pytest.raises(ValueError, match="h_pre shape"):
        stream_combine(cx, torch.randn(3, dtype=torch.float32))
    with pytest.raises(ValueError, match=r"does not support Norm\.layer"):
        stream_combine(cx, chpre, norm=Norm.layer(cnw))
    with pytest.raises(ValueError, match="does not support gated Norm"):
        stream_combine(cx, chpre, norm=Norm.rms(cnw, gate=cb))
    with pytest.raises(ValueError, match=r"norm\.weight must have shape"):
        stream_combine(cx, chpre, norm=Norm.rms(torch.randn(4, 64, dtype=torch.bfloat16)))
    with pytest.raises(ValueError, match="stream_step norm requires h_pre"):
        stream_step(cx, cb, None, chp, norm=Norm.rms(cnw))
    with pytest.raises(ValueError, match="stream_step h_pre_aux requires h_pre"):
        stream_step(cx, cb, None, chp, h_pre_aux=chpre)
    with pytest.raises(ValueError, match="stream_step norm_aux requires h_pre_aux"):
        stream_step(cx, cb, None, chp, chpre, norm_aux=Norm.rms(cnw))
    with pytest.raises(ValueError, match="h_res shape"):
        stream_step(cx, cb, torch.randn(4, 3, dtype=torch.float32), chp)

    # Aliasing and internal-overlap rejection before mutation.
    buf = torch.randn(6, 4, 64, dtype=torch.bfloat16)
    buf_orig = buf.clone()
    with pytest.raises(ValueError, match="disjoint from streams or an identical full alias"):
        stream_step(buf[:4], cb, chr_, chp, out=buf[1:5])
    assert torch.equal(buf, buf_orig)

    with pytest.raises(ValueError, match="must not alias or overlap branch_out"):
        stream_step(cx, buf[:4, 0, :], chr_, chp, out=buf[:4])
    assert torch.equal(buf, buf_orig)

    with pytest.raises(ValueError, match=r"must not alias or overlap norm\.weight"):
        stream_step(cx, cb, None, chp, chpre, norm=Norm.rms(buf[0, 0, :]), out=buf[:4])
    assert torch.equal(buf, buf_orig)

    bcast_out = torch.randn(1, 4, 64, dtype=torch.bfloat16).expand(4, 4, 64)
    with pytest.raises(ValueError, match="internally overlapping strides"):
        stream_step(cx, cb, chr_, chp, out=bcast_out)

    overlap_raw = torch.randn(256, dtype=torch.bfloat16)
    overlap_out = overlap_raw.as_strided((4, 4, 64), (1, 1, 1))
    with pytest.raises(ValueError, match="internally overlapping strides"):
        stream_step(cx, cb, chr_, chp, out=overlap_out)

    with pytest.raises(RuntimeError, match="autograd"):
        stream_step(cx.float().requires_grad_(True), cb.float(), chr_, chp, out=cout.float())


# ---------------------------------------------------------------------------
# stream_combine & stream_step: Wide Residual, Shortcut MoE, static/dynamic
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    ("dtype", "static_weights", "num_streams", "hidden_dim", "norm_mode"),
    [
        pytest.param(torch.bfloat16, True, 3, 3072, "none", id="bf16-static-g3-none"),
        pytest.param(torch.float16, False, 3, 3072, "none", id="fp16-tok-g3-none"),
        pytest.param(torch.bfloat16, False, 3, 3072, "rms", id="bf16-tok-g3-rms"),
        pytest.param(torch.float32, True, 3, 3072, "rms", id="fp32-static-g3-rms"),
        pytest.param(torch.bfloat16, True, 3, 3072, "rms-offset", id="bf16-static-g3-off"),
        pytest.param(torch.float16, False, 3, 3072, "rms-offset", id="fp16-tok-g3-off"),
        pytest.param(torch.float32, False, 3, 3072, "rms-weightless", id="fp32-tok-g3-wl"),
        pytest.param(torch.bfloat16, True, 3, 3072, "rms-weightless", id="bf16-static-g3-wl"),
        pytest.param(torch.float16, True, 12, 256, "rms", id="fp16-static-g12-rms"),
        pytest.param(torch.float32, False, 12, 256, "rms", id="fp32-tok-g12-rms"),
        pytest.param(torch.bfloat16, False, 3, 9216, "rms", id="bf16-tok-h9216-rms"),
        pytest.param(torch.float16, True, 3, 9216, "rms", id="fp16-static-h9216-rms"),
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
    h_pre_shape = (num_streams,) if static_weights else (batch, seq, num_streams)
    h_pre = torch.sigmoid(torch.randn(h_pre_shape, device=device, dtype=torch.float32))
    if norm_mode == "none":
        norm_cfg: Norm | None = None
    elif norm_mode == "rms-weightless":
        norm_cfg = Norm.rms(eps=1e-5)
    elif norm_mode == "rms-offset":
        norm_cfg = Norm.rms(
            torch.randn(hidden_dim, device=device, dtype=dtype) * 0.1,
            eps=1e-5,
            weight_offset=1.0,
        )
    else:
        norm_cfg = Norm.rms(
            torch.randn(hidden_dim, device=device, dtype=dtype) * 0.1 + 1.0,
            eps=1e-5,
        )

    with torch.inference_mode():
        y, launches = _record_triton_launches(lambda: stream_combine(streams, h_pre, norm=norm_cfg))
        y_ref = stream_combine_reference(streams, h_pre, norm=norm_cfg)

    if norm_cfg is None:
        expected_launches = ["stream_combine_kernel"]
    elif hidden_dim <= 8192:
        expected_launches = ["stream_combine_norm_kernel"]
    else:
        expected_launches = ["stream_combine_kernel", "rms_norm_kernel"]
    assert launches == expected_launches
    rtol, atol = standard_dtype_tolerance(dtype)
    torch.testing.assert_close(y, y_ref, rtol=rtol, atol=atol)


def _make_stream_step_h_res(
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
        pytest.param(torch.bfloat16, "identity", "none", id="bf16-id-none"),
        pytest.param(torch.float16, "identity", "single-norm", id="fp16-id-snorm"),
        pytest.param(torch.float32, "identity", "dual-mixed", id="fp32-id-dmixed"),
        pytest.param(torch.bfloat16, "static-diag", "single-raw", id="bf16-sdiag-sraw"),
        pytest.param(torch.float16, "static-diag", "dual-norm", id="fp16-sdiag-dnorm"),
        pytest.param(torch.float32, "static-diag", "none", id="fp32-sdiag-none"),
        pytest.param(torch.bfloat16, "token-diag", "single-norm", id="bf16-tdiag-snorm"),
        pytest.param(torch.float16, "token-diag", "dual-mixed", id="fp16-tdiag-dmixed"),
        pytest.param(torch.float32, "token-diag", "single-raw", id="fp32-tdiag-sraw"),
        pytest.param(torch.bfloat16, "static-full", "dual-norm", id="bf16-sfull-dnorm"),
        pytest.param(torch.float16, "static-full", "none", id="fp16-sfull-none"),
        pytest.param(torch.float32, "static-full", "single-norm", id="fp32-sfull-snorm"),
        pytest.param(torch.bfloat16, "token-full", "dual-mixed", id="bf16-tfull-dmixed"),
        pytest.param(torch.float16, "token-full", "single-raw", id="fp16-tfull-sraw"),
        pytest.param(torch.float32, "token-full", "dual-norm", id="fp32-tfull-dnorm"),
    ],
)
def test_stream_step_all_modes_and_shortcut_moe(
    device: str,
    dtype: torch.dtype,
    res_variant: str,
    read_variant: str,
) -> None:
    """Verify all h_res modes (incl. T==G==3 MTP verify) and single/dual-read RMSNorm parity."""
    torch.manual_seed(1900 + hash((res_variant, read_variant)) % 1000)
    # Use T=3 == G=3 so static [3, 3] vs per-token [3, 3, 3] vs [3, 3, 1] vs [3] are stress-tested.
    tokens, num_streams, hidden_dim = 3, 3, 3072
    streams = torch.randn(tokens, num_streams, hidden_dim, device=device, dtype=dtype) * 0.25
    branch_out = torch.randn(tokens, hidden_dim, device=device, dtype=dtype) * 0.25
    h_res = _make_stream_step_h_res(res_variant, tokens, num_streams, device)

    h_post = (
        2.0 * torch.sigmoid(torch.randn(num_streams, device=device))
        if res_variant in ("identity", "static-diag", "static-full")
        else 2.0 * torch.sigmoid(torch.randn(tokens, num_streams, device=device))
    )
    h_pre = (
        None if read_variant == "none" else torch.sigmoid(torch.randn(num_streams, device=device))
    )
    h_pre_aux = (
        torch.sigmoid(torch.randn(num_streams, device=device))
        if read_variant in ("dual-norm", "dual-mixed")
        else None
    )
    w_main = torch.randn(hidden_dim, device=device, dtype=dtype) * 0.1 + 1.0
    w_aux = torch.randn(hidden_dim, device=device, dtype=dtype) * 0.1 + 1.0
    norm_main = Norm.rms(w_main, eps=1e-5) if read_variant in ("single-norm", "dual-norm") else None
    norm_aux = (
        Norm.rms(w_aux, eps=1e-5, weight_offset=1.0)
        if read_variant in ("dual-norm", "dual-mixed")
        else None
    )

    with torch.inference_mode():
        streams_in = streams.clone()
        res_out, launches = _record_triton_launches(
            lambda: stream_step(
                streams_in,
                branch_out,
                h_res,
                h_post,
                h_pre,
                norm=norm_main,
                h_pre_aux=h_pre_aux,
                norm_aux=norm_aux,
                out=streams_in,
            )
        )
        ref_out = stream_step_reference(
            streams,
            branch_out,
            h_res,
            h_post,
            h_pre,
            norm=norm_main,
            h_pre_aux=h_pre_aux,
            norm_aux=norm_aux,
        )

    norm_count = int(norm_main is not None) + int(norm_aux is not None)
    if norm_count == 0:
        expected_launches = ["stream_step_kernel"]
    elif res_variant in ("static-full", "token-full"):
        expected_launches = ["stream_step_kernel"] + ["rms_norm_kernel"] * norm_count
    else:
        expected_launches = ["stream_step_norm_kernel"]
    assert launches == expected_launches
    rtol, atol = standard_dtype_tolerance(dtype)
    if read_variant == "none":
        assert isinstance(res_out, torch.Tensor)
        assert isinstance(ref_out, torch.Tensor)
        assert res_out is streams_in
        torch.testing.assert_close(res_out, ref_out, rtol=rtol, atol=atol)
    elif read_variant in ("single-raw", "single-norm"):
        assert isinstance(res_out, tuple)
        assert isinstance(ref_out, tuple)
        assert len(res_out) == 2
        assert res_out[0] is streams_in
        torch.testing.assert_close(res_out[0], ref_out[0], rtol=rtol, atol=atol)
        torch.testing.assert_close(res_out[1], ref_out[1], rtol=rtol, atol=atol)
        # Sequential equivalence: stream_step(update) -> stream_combine(read).
        seq_read = stream_combine(res_out[0], h_pre, norm=norm_main)  # type: ignore[arg-type]
        torch.testing.assert_close(res_out[1], seq_read, rtol=rtol, atol=atol)
    else:
        assert isinstance(res_out, tuple)
        assert isinstance(ref_out, tuple)
        assert len(res_out) == 3
        assert res_out[0] is streams_in
        for actual, expected in zip(res_out, ref_out, strict=True):
            torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)


@pytest.mark.parametrize("device", _DEVICES)
def test_stream_step_wide_two_pass_and_autograd(device: str) -> None:
    torch.manual_seed(1950)
    # Two-pass hidden_dim > 8192 with dual reads and weightless + weighted norms.
    streams = torch.randn(2, 3, 9216, device=device, dtype=torch.bfloat16) * 0.25
    branch = torch.randn(2, 9216, device=device, dtype=torch.bfloat16) * 0.25
    h_res = torch.tensor([0.95, 0.98, 0.99], device=device)
    h_post = torch.tensor([0.5, 0.3, 0.2], device=device)
    h_pre = torch.tensor([0.4, 0.35, 0.25], device=device)
    h_aux = torch.tensor([0.2, 0.5, 0.3], device=device)
    nw = torch.randn(9216, device=device, dtype=torch.bfloat16) * 0.1 + 1.0
    with torch.inference_mode():
        s_in = streams.clone()
        (u, r, a), launches = _record_triton_launches(
            lambda: stream_step(
                s_in,
                branch,
                h_res,
                h_post,
                h_pre,
                norm=Norm.rms(nw, eps=1e-5),
                h_pre_aux=h_aux,
                norm_aux=Norm.rms(eps=1e-5),
                out=s_in,
            )
        )
        u_ref, r_ref, a_ref = stream_step_reference(
            streams,
            branch,
            h_res,
            h_post,
            h_pre,
            norm=Norm.rms(nw, eps=1e-5),
            h_pre_aux=h_aux,
            norm_aux=Norm.rms(eps=1e-5),
        )
    assert launches == ["stream_step_kernel", "rms_norm_kernel", "rms_norm_kernel"]
    torch.testing.assert_close(u, u_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(r, r_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(a, a_ref, rtol=1e-2, atol=1e-2)

    # Dynamic compile parity on composed FP32 stream_step -> rms_norm_triton (full matrix + norm).
    h_full = torch.softmax(torch.randn(3, 3, device=device), dim=-1)
    nw_small = torch.randn(256, device=device, dtype=torch.bfloat16) * 0.1 + 1.0
    norm_small = Norm.rms(nw_small, eps=1e-5)

    def _composed_full_norm(s_in: torch.Tensor, b_in: torch.Tensor) -> torch.Tensor:
        _, read_val = stream_step(s_in, b_in, h_full, h_post, h_pre, norm=norm_small, out=s_in)
        return read_val

    torch.compiler.reset()
    counter = CompileCounterWithBackend("inductor")
    compiled_composed = torch.compile(
        _composed_full_norm, backend=counter, fullgraph=True, dynamic=True
    )
    with torch.inference_mode():
        for comp_rows in (5, 11, 3):
            cs = torch.randn(comp_rows, 3, 256, device=device, dtype=torch.bfloat16) * 0.25
            cs_ref = cs.clone()
            cb = torch.randn(comp_rows, 256, device=device, dtype=torch.bfloat16) * 0.25
            cr = compiled_composed(cs, cb)
            cu_ref, cr_ref = stream_step_reference(
                cs_ref, cb, h_full, h_post, h_pre, norm=norm_small
            )
            torch.testing.assert_close(cs, cu_ref, rtol=1e-2, atol=1e-2)
            torch.testing.assert_close(cr, cr_ref, rtol=1e-2, atol=1e-2)
    assert counter.frame_count == 1

    # Autograd parity for stream_combine + out-of-place dual-read stream_step.
    xs = torch.randn(3, 3, 128, device=device, dtype=torch.float32, requires_grad=True)
    br = torch.randn(3, 128, device=device, dtype=torch.float32, requires_grad=True)
    hr = torch.tensor([0.95, 0.97, 0.99], device=device, dtype=torch.float32, requires_grad=True)
    hp = torch.tensor([0.5, 0.3, 0.2], device=device, dtype=torch.float32, requires_grad=True)
    hpr = torch.tensor([0.3, 0.4, 0.3], device=device, dtype=torch.float32, requires_grad=True)
    hax = torch.tensor([0.2, 0.3, 0.5], device=device, dtype=torch.float32, requires_grad=True)
    w1 = torch.randn(128, device=device, dtype=torch.float32, requires_grad=True)
    w2 = torch.randn(128, device=device, dtype=torch.float32, requires_grad=True)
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
    for t in (xs, br, hr, hp, hpr, hax, w1, w2):
        assert t.grad is not None
        assert torch.isfinite(t.grad).all()


@pytest.mark.parametrize("device", _DEVICES)
def test_stream_step_2d_and_single_stream_fused_launches(device: str) -> None:
    """Verify 2-D [G, H] diag h_res and G==1 [..., 1, 1] h_res hit fused stream_step_norm_kernel."""
    torch.manual_seed(1970)
    hidden_dim = 256
    nw = torch.randn(hidden_dim, device=device, dtype=torch.bfloat16) * 0.1 + 1.0
    norm_cfg = Norm.rms(nw, eps=1e-5)

    # 2-D single-token streams [G, H] with 1-D diagonal h_res [G].
    s2 = torch.randn(3, hidden_dim, device=device, dtype=torch.bfloat16) * 0.25
    b2 = torch.randn(hidden_dim, device=device, dtype=torch.bfloat16) * 0.25
    hr2 = torch.tensor([0.95, 0.97, 0.99], device=device)
    hp2 = torch.tensor([0.4, 0.3, 0.3], device=device)
    hpre2 = torch.tensor([0.3, 0.4, 0.3], device=device)
    with torch.inference_mode():
        c2, c2_launches = _record_triton_launches(lambda: stream_combine(s2, hpre2, norm=norm_cfg))
        s2_in = s2.clone()
        (u2, r2), s2_launches = _record_triton_launches(
            lambda: stream_step(s2_in, b2, hr2, hp2, hpre2, norm=norm_cfg, out=s2_in)
        )
        c2_ref = stream_combine_reference(s2, hpre2, norm=norm_cfg)
        u2_ref, r2_ref = stream_step_reference(s2, b2, hr2, hp2, hpre2, norm=norm_cfg)
    assert c2_launches == ["stream_combine_norm_kernel"]
    assert s2_launches == ["stream_step_norm_kernel"]
    assert u2 is s2_in
    torch.testing.assert_close(c2, c2_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(u2, u2_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(r2, r2_ref, rtol=1e-2, atol=1e-2)

    # Degenerate G==1 with per-token [T, 1, 1] and 2-D [1, 1] h_res stays on fused diag path.
    for shape_streams, shape_branch, shape_hres in (
        ((4, 1, hidden_dim), (4, hidden_dim), (4, 1, 1)),
        ((1, hidden_dim), (hidden_dim,), (1, 1)),
    ):
        sg1 = torch.randn(shape_streams, device=device, dtype=torch.bfloat16) * 0.25
        bg1 = torch.randn(shape_branch, device=device, dtype=torch.bfloat16) * 0.25
        hr1 = torch.full(shape_hres, 0.98, device=device)
        hp1 = torch.tensor([0.5], device=device)
        hpre1 = torch.tensor([1.0], device=device)
        with torch.inference_mode():
            sg1_in = sg1.clone()
            (ug1, rg1), g1_launches = _record_triton_launches(
                lambda s_=sg1_in, b_=bg1, hr_=hr1, hp_=hp1, hpr_=hpre1: stream_step(
                    s_, b_, hr_, hp_, hpr_, norm=norm_cfg, out=s_
                )
            )
            ug1_ref, rg1_ref = stream_step_reference(sg1, bg1, hr1, hp1, hpre1, norm=norm_cfg)
        assert g1_launches == ["stream_step_norm_kernel"]
        assert ug1 is sg1_in
        torch.testing.assert_close(ug1, ug1_ref, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(rg1, rg1_ref, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("device", _DEVICES)
def test_stream_step_mistral5_compile_and_cudagraph(device: str) -> None:
    """Verify 1-frame dynamic compile and CUDA Graph replay for Mistral 5 Wide Residual + MoE."""
    torch.manual_seed(1980)
    num_streams, hidden_dim = 3, 3072
    h_ret = torch.tensor([0.97, 0.98, 0.99], device=device, dtype=torch.float32)
    h_post = torch.tensor([0.4, 0.5, 0.6], device=device, dtype=torch.float32)
    h_attn = torch.tensor([0.3, 0.4, 0.3], device=device, dtype=torch.float32)
    h_sc = torch.tensor([0.2, 0.3, 0.5], device=device, dtype=torch.float32)
    w_attn = torch.randn(hidden_dim, device=device, dtype=torch.bfloat16) * 0.1 + 1.0
    w_sc = torch.randn(hidden_dim, device=device, dtype=torch.bfloat16) * 0.1 + 1.0
    attn_norm = Norm.rms(w_attn, eps=1e-5)
    sc_norm = Norm.rms(w_sc, eps=1e-5)

    def _mistral5_boundary(
        streams_in: torch.Tensor, branch_in: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        init_read = stream_combine(streams_in, h_attn, norm=attn_norm)
        _, next_attn, next_sc = stream_step(
            streams_in,
            branch_in,
            h_ret,
            h_post,
            h_attn,
            norm=attn_norm,
            h_pre_aux=h_sc,
            norm_aux=sc_norm,
            out=streams_in,
        )
        return init_read, next_attn, next_sc

    torch.compiler.reset()
    counter = CompileCounterWithBackend("inductor")
    compiled = torch.compile(_mistral5_boundary, backend=counter, fullgraph=True, dynamic=True)
    with torch.inference_mode():
        # Start with rows != num_streams so Dynamo assigns distinct symbols, then include rows == G.
        for rows in (5, 17, 3):
            s = torch.randn(rows, num_streams, hidden_dim, device=device, dtype=torch.bfloat16)
            s_ref = s.clone()
            b = torch.randn(rows, hidden_dim, device=device, dtype=torch.bfloat16) * 0.1
            r0_c, r1_c, r2_c = compiled(s, b)
            r0_e = stream_combine_reference(s_ref, h_attn, norm=attn_norm)
            s_u, r1_e, r2_e = stream_step_reference(
                s_ref,
                b,
                h_ret,
                h_post,
                h_attn,
                norm=attn_norm,
                h_pre_aux=h_sc,
                norm_aux=sc_norm,
            )
            torch.testing.assert_close(r0_c, r0_e, rtol=1e-2, atol=1e-2)
            torch.testing.assert_close(s, s_u, rtol=1e-2, atol=1e-2)
            torch.testing.assert_close(r1_c, r1_e, rtol=1e-2, atol=1e-2)
            torch.testing.assert_close(r2_c, r2_e, rtol=1e-2, atol=1e-2)
    assert counter.frame_count == 1

    # CUDA Graph capture and replay (M=1 decode and M=4 verify).
    for graph_rows in (1, 4):
        with torch.inference_mode():
            gs = torch.randn(
                graph_rows, num_streams, hidden_dim, device=device, dtype=torch.bfloat16
            )
            gb = torch.randn(graph_rows, hidden_dim, device=device, dtype=torch.bfloat16) * 0.1
            _ = _mistral5_boundary(gs.clone(), gb)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                gr0, gr1, gr2 = _mistral5_boundary(gs, gb)
            ns = torch.randn_like(gs)
            nb = torch.randn_like(gb)
            gs.copy_(ns)
            gb.copy_(nb)
            graph.replay()
            torch.cuda.synchronize()
            ns_ref = ns.clone()
            er0, er1, er2 = _mistral5_boundary(ns_ref, nb)
            torch.testing.assert_close(gr0, er0, rtol=1e-2, atol=1e-2)
            torch.testing.assert_close(gr1, er1, rtol=1e-2, atol=1e-2)
            torch.testing.assert_close(gr2, er2, rtol=1e-2, atol=1e-2)
            torch.testing.assert_close(gs, ns_ref, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("scale_mode", ["identity", "hc_sigmoid"])
@pytest.mark.parametrize("hidden_dim", [2048, 9216], ids=["single-pass", "two-pass"])
def test_hc_prologue_standalone_parity(
    device: str,
    scale_mode: ResidualScaleMode,
    hidden_dim: int,
) -> None:
    """Verify relocated standalone HC prologue (norm & residual-only) parity."""
    torch.manual_seed(1990 + hidden_dim)
    dtype = torch.bfloat16
    x = torch.randn(2, hidden_dim, device=device, dtype=dtype) * 0.5
    res = torch.randn(2, 4, hidden_dim, device=device, dtype=dtype) * 0.5
    res_ref = res.clone()
    rs = torch.randn(2, 4, device=device, dtype=dtype) * 0.5
    w = torch.randn(4, hidden_dim, device=device, dtype=dtype) * 0.1

    with torch.inference_mode():
        # Norm + residual combine.
        y, launches = _record_triton_launches(
            lambda: apply_hc_prologue_standalone(
                x,
                HcPrologue(
                    residual=res,
                    residual_scale=rs,
                    residual_scale_mode=scale_mode,
                    norm=Norm.rms(w, eps=1e-6, weight_offset=1.0),
                ),
            )
        )
        y_ref = hc_prologue_reference(
            x,
            residual=res_ref,
            residual_scale=rs,
            residual_scale_mode=scale_mode,
            norm=Norm.rms(w, eps=1e-6, weight_offset=1.0),
        )
    assert launches == ["hc_prologue_kernel"]
    torch.testing.assert_close(y, y_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(res, res_ref, rtol=1e-2, atol=1e-2)

    # Residual-only (apply_norm=False).
    res2 = res.clone()
    res2_ref = res2.clone()
    with torch.inference_mode():
        ret = apply_hc_prologue_standalone(
            x,
            HcPrologue(
                residual=res2,
                residual_scale=rs,
                residual_scale_mode=scale_mode,
                norm=None,
            ),
        )
        apply_hc_residual_combine_reference(
            x,
            res2_ref,
            residual_scale=rs,
            residual_scale_mode=scale_mode,
        )
    assert ret is res2
    torch.testing.assert_close(res2, res2_ref, rtol=1e-2, atol=1e-2)


# ---------------------------------------------------------------------------
# hc_prepare: GPU numerical parity, dispatch paths, compile, graphs, contracts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    ("rows", "num_streams", "hidden_dim", "rank", "dtype", "with_inj", "with_bias", "activation"),
    [
        pytest.param(1, 4, 2048, 256, torch.bfloat16, True, False, "silu", id="qwen4-m1-bf16-inj"),
        pytest.param(4, 4, 2048, 256, torch.bfloat16, True, True, "silu", id="qwen4-m4-bf16-bias"),
        pytest.param(16, 4, 2560, 256, torch.bfloat16, False, False, None, id="qwen4-27b-m16-none"),
        pytest.param(32, 4, 512, 128, torch.float16, True, True, "silu", id="m32-fp16"),
        pytest.param(64, 4, 512, 128, torch.bfloat16, True, True, "silu", id="prefill-m64-bf16"),
        pytest.param(128, 4, 512, 128, torch.bfloat16, True, True, "silu", id="prefill-m128-bf16"),
        pytest.param(1, 4, 256, 384, torch.bfloat16, True, True, "silu", id="m1-wide-rank384"),
        pytest.param(5, 4, 256, 384, torch.bfloat16, True, True, "silu", id="m5-wide-rank384"),
        pytest.param(1, 3, 192, 96, torch.float16, True, True, "silu", id="m1-nonpow2-g3"),
        pytest.param(7, 3, 192, 96, torch.bfloat16, True, False, "silu", id="m7-nonpow2-g3"),
        pytest.param(1, 1, 128, 64, torch.bfloat16, True, True, "silu", id="m1-g1"),
        pytest.param(3, 6, 128, 48, torch.bfloat16, False, True, "silu", id="m3-g6"),
        pytest.param(1, 4, 256, 64, torch.float32, True, True, "silu", id="m1-fp32"),
        pytest.param(4, 4, 256, 64, torch.float32, True, False, None, id="m4-fp32-ref"),
    ],
)
def test_hc_prepare_parity_and_launch_paths(
    device: str,
    rows: int,
    num_streams: int,
    hidden_dim: int,
    rank: int,
    dtype: torch.dtype,
    with_inj: bool,
    with_bias: bool,
    activation: str,
) -> None:
    torch.manual_seed(2000 + rows * 17 + num_streams * 3 + rank)
    flat_dim = num_streams * hidden_dim
    x = torch.randn(rows, num_streams, hidden_dim, device=device, dtype=dtype)
    w_down = torch.randn(rank, flat_dim, device=device, dtype=dtype) * (flat_dim**-0.5)
    w_up = torch.randn(flat_dim, rank, device=device, dtype=dtype) * (rank**-0.5)
    b_down = torch.randn(rank, device=device, dtype=dtype) * 0.05 if with_bias else None
    b_up = torch.randn(flat_dim, device=device, dtype=dtype) * 0.05 if with_bias else None
    w_inj = (
        torch.randn(num_streams, flat_dim, device=device, dtype=dtype) * (flat_dim**-0.5)
        if with_inj
        else None
    )
    b_inj = (
        torch.randn(num_streams, device=device, dtype=dtype) * 0.05
        if (with_inj and with_bias)
        else None
    )

    with torch.inference_mode():
        result, launches = _record_triton_launches(
            lambda: hc_prepare(
                x,
                w_down,
                w_up,
                down_bias=b_down,
                up_bias=b_up,
                inject_weight=w_inj,
                inject_bias=b_inj,
                activation=activation,  # type: ignore[arg-type]
            )
        )
        ref = hc_prepare_reference(
            x,
            w_down,
            w_up,
            down_bias=b_down,
            up_bias=b_up,
            inject_weight=w_inj,
            inject_bias=b_inj,
            activation=activation,  # type: ignore[arg-type]
        )

    max_fused_rows = _tc_max_fused_rows(device)
    if rows == 1:
        assert launches == ["hc_down_m1_kernel", "hc_up_mix_m1_kernel"]
    elif dtype in (torch.float16, torch.bfloat16) and rows <= max_fused_rows:
        assert launches == [
            "hc_down_tc_kernel",
            "hc_up_mix_packed_tc_kernel",
        ]
    elif dtype in (torch.float16, torch.bfloat16) and rows > max_fused_rows:
        assert launches == ["hc_gate_mix_kernel"]

    rtol, atol = standard_dtype_tolerance(dtype)
    if with_inj:
        assert isinstance(result, tuple)
        assert isinstance(ref, tuple)
        torch.testing.assert_close(result[0], ref[0], rtol=rtol, atol=atol)
        torch.testing.assert_close(result[1], ref[1], rtol=rtol, atol=atol)
    else:
        assert isinstance(result, torch.Tensor)
        assert isinstance(ref, torch.Tensor)
        torch.testing.assert_close(result, ref, rtol=rtol, atol=atol)


@pytest.mark.parametrize("device", _DEVICES)
def test_hc_prepare_strided_mixed_dtype_and_nd_shapes(device: str) -> None:
    torch.manual_seed(2100)
    num_streams, hidden_dim, rank = 4, 256, 64
    flat_dim = num_streams * hidden_dim

    # Strided leading dims + 4-D [B, S, G, H] + strided weights (slice of larger matrix).
    x_backing = torch.randn(2, 6, num_streams, hidden_dim, device=device, dtype=torch.bfloat16)
    x_strided = x_backing[:, ::2]  # [2, 3, 4, 256]
    wd_big = torch.randn(rank, flat_dim + 32, device=device, dtype=torch.bfloat16) * 0.02
    wu_big = torch.randn(flat_dim, rank + 16, device=device, dtype=torch.bfloat16) * 0.02
    wi_big = torch.randn(num_streams, flat_dim + 32, device=device, dtype=torch.bfloat16) * 0.02
    w_down = wd_big[:, :flat_dim]
    w_up = wu_big[:, :rank]
    w_inj = wi_big[:, :flat_dim]

    with torch.inference_mode():
        out_s, inj_s = hc_prepare(x_strided, w_down, w_up, inject_weight=w_inj)
        ref_o, ref_i = hc_prepare_reference(x_strided, w_down, w_up, inject_weight=w_inj)
        assert out_s.shape == (2, 3, hidden_dim)
        assert inj_s.shape == (2, 3, num_streams)
        torch.testing.assert_close(out_s, ref_o, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(inj_s, ref_i, rtol=1e-2, atol=1e-2)

        # 2-D single token [G, H] with FP32 weights (M=1 mixed precision).
        x_2d = x_backing[0, 0].contiguous()
        wd_f32 = w_down.float()
        wu_f32 = w_up.float()
        wi_f32 = w_inj.float()
        (out_2d, inj_2d), launches_2d = _record_triton_launches(
            lambda: hc_prepare(x_2d, wd_f32, wu_f32, inject_weight=wi_f32)
        )
        ref_2d_o, ref_2d_i = hc_prepare_reference(x_2d, wd_f32, wu_f32, inject_weight=wi_f32)
        assert launches_2d == ["hc_down_m1_kernel", "hc_up_mix_m1_kernel"]
        assert out_2d.shape == (hidden_dim,)
        assert inj_2d.shape == (num_streams,)
        torch.testing.assert_close(out_2d, ref_2d_o, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(inj_2d, ref_2d_i, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("device", _DEVICES)
def test_hc_prepare_fp16_large_bottleneck_no_overflow(device: str) -> None:
    """Verify FP16 bottleneck values above 65,504 stay finite across M=1, TC, and BLAS prefill."""
    # Exact single-rank overflow case across M=1 (GEMV), M=2 (TC), and M=128 (BLAS prefill).
    max_fused_rows = _tc_max_fused_rows(device)
    for rows in (1, 2, 128):
        x = torch.ones((rows, 1, 128), device=device, dtype=torch.float16)
        w_down = torch.full((1, 128), 1000.0, device=device, dtype=torch.float16)
        w_up = torch.full((128, 1), 1e-6, device=device, dtype=torch.float16)
        with torch.inference_mode():
            out, launches = _record_triton_launches(
                lambda x=x, w_down=w_down, w_up=w_up: hc_prepare(x, w_down, w_up)
            )
            ref = hc_prepare_reference(x, w_down, w_up)
        assert isinstance(out, torch.Tensor)
        assert isinstance(ref, torch.Tensor)
        if rows == 1:
            assert launches == ["hc_down_m1_kernel", "hc_up_mix_m1_kernel"]
        elif rows <= max_fused_rows:
            assert launches == [
                "hc_down_tc_kernel",
                "hc_up_mix_packed_tc_kernel",
            ]
        else:
            assert launches == ["hc_gate_mix_kernel"]
        assert torch.isfinite(out).all()
        torch.testing.assert_close(out, ref, rtol=2e-3, atol=2e-3)

    # Wide rank (>block_r, chunked FP32 rescale in hc_up_mix_packed_tc_kernel) + biases + inject.
    torch.manual_seed(2125)
    for rows, rank, strided in ((4, 384, False), (64, 64, False), (40, 64, True)):
        num_streams, hidden_dim = 4, 128
        flat_dim = num_streams * hidden_dim
        if strided:
            x_full = torch.ones(
                (2, rows, num_streams, hidden_dim), device=device, dtype=torch.float16
            )
            x = x_full[:, ::2]
        else:
            x = torch.ones((rows, num_streams, hidden_dim), device=device, dtype=torch.float16)
        w_down = torch.full((rank, flat_dim), 200.0, device=device, dtype=torch.float16)
        w_down[0] = 500.0  # produces 256,000 (> FP16 max 65,504) in row 0
        w_up = torch.full((flat_dim, rank), 2e-7, device=device, dtype=torch.float16)
        b_down = torch.randn(rank, device=device, dtype=torch.float16) * 0.1
        b_up = torch.randn(flat_dim, device=device, dtype=torch.float16) * 0.1
        w_inj = torch.randn(num_streams, flat_dim, device=device, dtype=torch.float16) * 0.01
        b_inj = torch.randn(num_streams, device=device, dtype=torch.float16) * 0.1
        with torch.inference_mode():
            out_i, inj_i = hc_prepare(
                x,
                w_down,
                w_up,
                down_bias=b_down,
                up_bias=b_up,
                inject_weight=w_inj,
                inject_bias=b_inj,
            )
            ref_o, ref_i = hc_prepare_reference(
                x,
                w_down,
                w_up,
                down_bias=b_down,
                up_bias=b_up,
                inject_weight=w_inj,
                inject_bias=b_inj,
            )
        assert torch.isfinite(out_i).all()
        assert torch.isfinite(inj_i).all()
        torch.testing.assert_close(out_i, ref_o, rtol=2e-3, atol=2e-3)
        torch.testing.assert_close(inj_i, ref_i, rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("device", _DEVICES)
def test_hc_prepare_ignores_ambient_autocast(device: str) -> None:
    """Verify ambient torch.autocast never changes hc_prepare output dtype on any path."""
    torch.manual_seed(2130)
    num_streams, hidden_dim, rank = 4, 256, 64
    flat_dim = num_streams * hidden_dim
    for input_dtype, autocast_dtype in (
        (torch.bfloat16, torch.float16),
        (torch.float16, torch.bfloat16),
    ):
        w_down = torch.randn(rank, flat_dim, device=device, dtype=input_dtype) * 0.02
        w_up = torch.randn(flat_dim, rank, device=device, dtype=input_dtype) * 0.02
        w_inj = torch.randn(num_streams, flat_dim, device=device, dtype=input_dtype) * 0.02
        b_down = torch.randn(rank, device=device, dtype=input_dtype) * 0.05
        b_up = torch.randn(flat_dim, device=device, dtype=input_dtype) * 0.05
        b_inj = torch.randn(num_streams, device=device, dtype=input_dtype) * 0.05
        rtol, atol = standard_dtype_tolerance(input_dtype)

        max_fused_rows = _tc_max_fused_rows(device)
        for rows in (1, 4, 128):
            x = torch.randn(rows, num_streams, hidden_dim, device=device, dtype=input_dtype)
            with torch.inference_mode(), torch.autocast("cuda", dtype=autocast_dtype):
                (out_pair, inj_pair), launches = _record_triton_launches(
                    lambda x=x, wd=w_down, wu=w_up, bd=b_down, bu=b_up, wi=w_inj, bi=b_inj: (
                        hc_prepare(
                            x,
                            wd,
                            wu,
                            down_bias=bd,
                            up_bias=bu,
                            inject_weight=wi,
                            inject_bias=bi,
                        )
                    )
                )
                out_only = hc_prepare(x, w_down, w_up, down_bias=b_down, up_bias=b_up)
            if rows > max_fused_rows:
                assert launches == ["hc_gate_mix_kernel"]
            assert out_pair.dtype is input_dtype
            assert inj_pair.dtype is input_dtype
            assert out_only.dtype is input_dtype
            with torch.inference_mode():
                ref_o, ref_i = hc_prepare_reference(
                    x,
                    w_down,
                    w_up,
                    down_bias=b_down,
                    up_bias=b_up,
                    inject_weight=w_inj,
                    inject_bias=b_inj,
                )
            torch.testing.assert_close(out_pair, ref_o, rtol=rtol, atol=atol)
            torch.testing.assert_close(inj_pair, ref_i, rtol=rtol, atol=atol)
            torch.testing.assert_close(out_only, ref_o, rtol=rtol, atol=atol)


@pytest.mark.parametrize("device", _DEVICES)
def test_hc_prepare_bf16_fp32_bias_precision(device: str) -> None:
    """Verify FP32 down/up/inject biases preserve FP32 precision across M=1, TC, and prefill."""
    # 1. FP32 down_bias cancellation (256.5 rounds to 256.0 if cast to BF16 before addition).
    max_fused_rows = _tc_max_fused_rows(device)
    for shape in ((1, 1, 128), (4, 1, 128), (128, 1, 128), (2, 64, 1, 128)):
        x = torch.ones(shape, device=device, dtype=torch.bfloat16)
        w_down = torch.full((1, 128), -2.0, device=device, dtype=torch.bfloat16)
        b_down = torch.full((1,), 256.5, device=device, dtype=torch.float32)
        w_up = torch.ones((128, 1), device=device, dtype=torch.bfloat16)
        with torch.inference_mode():
            out, launches = _record_triton_launches(
                lambda x=x, wd=w_down, wu=w_up, bd=b_down: hc_prepare(x, wd, wu, down_bias=bd)
            )
            ref = hc_prepare_reference(x, w_down, w_up, down_bias=b_down)
        rows = math.prod(shape[:-2])
        if rows > max_fused_rows:
            assert launches == ["hc_gate_mix_kernel"]
        assert isinstance(out, torch.Tensor)
        assert isinstance(ref, torch.Tensor)
        assert out.dtype is torch.bfloat16
        torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)

    # 2. FP32 up_bias and inject_bias cancellation on M=1, M=4, and M=128 (prefill).
    for rows in (1, 4, 128):
        x = torch.ones((rows, 1, 128), device=device, dtype=torch.bfloat16)
        w_down = torch.full((1, 128), 1.0, device=device, dtype=torch.bfloat16)
        w_up = torch.full((128, 1), -2.0, device=device, dtype=torch.bfloat16)
        b_up = torch.full((128,), 256.5, device=device, dtype=torch.float32)
        w_inj = torch.full((1, 128), -2.0, device=device, dtype=torch.bfloat16)
        b_inj = torch.full((1,), 256.5, device=device, dtype=torch.float32)
        with torch.inference_mode():
            (out_u, inj_u), launches = _record_triton_launches(
                lambda x=x, wd=w_down, wu=w_up, bu=b_up, wi=w_inj, bi=b_inj: hc_prepare(
                    x,
                    wd,
                    wu,
                    up_bias=bu,
                    inject_weight=wi,
                    inject_bias=bi,
                    activation=None,
                )
            )
            ref_u, ref_i = hc_prepare_reference(
                x,
                w_down,
                w_up,
                up_bias=b_up,
                inject_weight=w_inj,
                inject_bias=b_inj,
                activation=None,
            )
        if rows > max_fused_rows:
            assert launches == ["hc_gate_mix_kernel"]
        assert out_u.dtype is torch.bfloat16
        assert inj_u.dtype is torch.bfloat16
        torch.testing.assert_close(out_u, ref_u, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(inj_u, ref_i, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("device", _DEVICES)
def test_hc_prepare_autograd(device: str) -> None:
    torch.manual_seed(2150)
    num_streams, hidden_dim, rank = 4, 64, 32
    flat_dim = num_streams * hidden_dim
    x = torch.randn(
        3, num_streams, hidden_dim, device=device, dtype=torch.float32, requires_grad=True
    )
    wd = (torch.randn(rank, flat_dim, device=device, dtype=torch.float32) * 0.05).requires_grad_(
        True
    )
    wu = (torch.randn(flat_dim, rank, device=device, dtype=torch.float32) * 0.05).requires_grad_(
        True
    )
    bd = (torch.randn(rank, device=device, dtype=torch.float32) * 0.05).requires_grad_(True)
    bu = (torch.randn(flat_dim, device=device, dtype=torch.float32) * 0.05).requires_grad_(True)
    wi = (
        torch.randn(num_streams, flat_dim, device=device, dtype=torch.float32) * 0.05
    ).requires_grad_(True)
    bi = (torch.randn(num_streams, device=device, dtype=torch.float32) * 0.05).requires_grad_(True)

    branch_in, inj = hc_prepare(
        x, wd, wu, down_bias=bd, up_bias=bu, inject_weight=wi, inject_bias=bi
    )
    (branch_in.sum() + inj.sum()).backward()
    for tensor in (x, wd, wu, bd, bu, wi, bi):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()


@pytest.mark.parametrize("device", _DEVICES)
def test_hc_prepare_compile_and_cudagraph(device: str) -> None:
    torch.manual_seed(2200)
    num_streams, hidden_dim, rank = 4, 256, 64
    flat_dim = num_streams * hidden_dim
    w_down = torch.randn(rank, flat_dim, device=device, dtype=torch.bfloat16) * 0.02
    w_up = torch.randn(flat_dim, rank, device=device, dtype=torch.bfloat16) * 0.02
    w_inj = torch.randn(num_streams, flat_dim, device=device, dtype=torch.bfloat16) * 0.02
    b_down = torch.randn(rank, device=device, dtype=torch.bfloat16) * 0.05
    b_up = torch.randn(flat_dim, device=device, dtype=torch.bfloat16) * 0.05

    def _fn(
        x_in: torch.Tensor,
        wd: torch.Tensor,
        wu: torch.Tensor,
        wi: torch.Tensor,
        bd: torch.Tensor,
        bu: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return hc_prepare(x_in, wd, wu, down_bias=bd, up_bias=bu, inject_weight=wi)

    torch.compiler.reset()
    counter = CompileCounterWithBackend("inductor")
    compiled = torch.compile(_fn, backend=counter, fullgraph=True, dynamic=True)
    with torch.inference_mode():
        # Start at rows >= 2 so Dynamo does not trigger built-in 0/1 dim specialization.
        for rows in (3, 4, 19, 48):
            xc = torch.randn(rows, num_streams, hidden_dim, device=device, dtype=torch.bfloat16)
            out_c, inj_c = compiled(xc, w_down, w_up, w_inj, b_down, b_up)
            ref_o, ref_i = hc_prepare_reference(
                xc, w_down, w_up, down_bias=b_down, up_bias=b_up, inject_weight=w_inj
            )
            torch.testing.assert_close(out_c, ref_o, rtol=1e-2, atol=1e-2)
            torch.testing.assert_close(inj_c, ref_i, rtol=1e-2, atol=1e-2)
    assert counter.frame_count == 1

    # Single-token static decode also compiles fullgraph cleanly.
    torch.compiler.reset()
    counter_m1 = CompileCounterWithBackend("eager")
    compiled_m1 = torch.compile(_fn, backend=counter_m1, fullgraph=True, dynamic=False)
    with torch.inference_mode():
        x1 = torch.randn(1, num_streams, hidden_dim, device=device, dtype=torch.bfloat16)
        out_1, inj_1 = compiled_m1(x1, w_down, w_up, w_inj, b_down, b_up)
        ref_1o, ref_1i = hc_prepare_reference(
            x1, w_down, w_up, down_bias=b_down, up_bias=b_up, inject_weight=w_inj
        )
        torch.testing.assert_close(out_1, ref_1o, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(inj_1, ref_1i, rtol=1e-2, atol=1e-2)
    assert counter_m1.frame_count == 1

    # CUDA/HIP Graph capture and replay for both M=1 and M=4 (2-kernel BF16).
    for rows in (1, 4):
        with torch.inference_mode():
            gx = torch.randn(rows, num_streams, hidden_dim, device=device, dtype=torch.bfloat16)
            _ = hc_prepare(gx, w_down, w_up, down_bias=b_down, up_bias=b_up, inject_weight=w_inj)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                g_out, g_inj = hc_prepare(
                    gx, w_down, w_up, down_bias=b_down, up_bias=b_up, inject_weight=w_inj
                )
            nx = torch.randn_like(gx)
            gx.copy_(nx)
            graph.replay()
            torch.cuda.synchronize()
            ref_go, ref_gi = hc_prepare_reference(
                nx, w_down, w_up, down_bias=b_down, up_bias=b_up, inject_weight=w_inj
            )
            torch.testing.assert_close(g_out, ref_go, rtol=1e-2, atol=1e-2)
            torch.testing.assert_close(g_inj, ref_gi, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("device", _DEVICES)
def test_hc_prepare_fp16_compile_dynamic(device: str) -> None:
    """Verify FP16 scaled bottleneck path compiles single-frame fullgraph dynamic=True."""
    torch.manual_seed(2210)
    num_streams, hidden_dim, rank = 4, 256, 64
    flat_dim = num_streams * hidden_dim
    wd_f16 = torch.full((rank, flat_dim), 200.0, device=device, dtype=torch.float16)
    wu_f16 = torch.full((flat_dim, rank), 1e-6, device=device, dtype=torch.float16)
    wi_f16 = torch.randn(num_streams, flat_dim, device=device, dtype=torch.float16) * 0.02
    bd_f16 = torch.randn(rank, device=device, dtype=torch.float16) * 0.05
    bu_f16 = torch.randn(flat_dim, device=device, dtype=torch.float16) * 0.05

    def _fn(
        x_in: torch.Tensor,
        wd: torch.Tensor,
        wu: torch.Tensor,
        wi: torch.Tensor,
        bd: torch.Tensor,
        bu: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return hc_prepare(x_in, wd, wu, down_bias=bd, up_bias=bu, inject_weight=wi)

    torch.compiler.reset()
    counter_fp16 = CompileCounterWithBackend("inductor")
    compiled_fp16 = torch.compile(_fn, backend=counter_fp16, fullgraph=True, dynamic=True)
    with torch.inference_mode():
        for rows in (3, 19):
            xc = torch.ones(rows, num_streams, hidden_dim, device=device, dtype=torch.float16)
            out_c, inj_c = compiled_fp16(xc, wd_f16, wu_f16, wi_f16, bd_f16, bu_f16)
            ref_o, ref_i = hc_prepare_reference(
                xc, wd_f16, wu_f16, down_bias=bd_f16, up_bias=bu_f16, inject_weight=wi_f16
            )
            assert torch.isfinite(out_c).all()
            torch.testing.assert_close(out_c, ref_o, rtol=2e-3, atol=2e-3)
            torch.testing.assert_close(inj_c, ref_i, rtol=2e-3, atol=2e-3)
    assert counter_fp16.frame_count == 1


def test_hc_prepare_meta_fake_empty_and_validation() -> None:
    num_streams, hidden_dim, rank = 4, 128, 32
    flat_dim = num_streams * hidden_dim

    # Meta device tracing.
    mx = torch.empty((2, 3, num_streams, hidden_dim), device="meta", dtype=torch.bfloat16)
    mwd = torch.empty((rank, flat_dim), device="meta", dtype=torch.bfloat16)
    mwu = torch.empty((flat_dim, rank), device="meta", dtype=torch.bfloat16)
    mwi = torch.empty((num_streams, flat_dim), device="meta", dtype=torch.bfloat16)
    m_out = hc_prepare(mx, mwd, mwu)
    assert (m_out.shape, m_out.dtype, m_out.device.type) == (
        (2, 3, hidden_dim),
        torch.bfloat16,
        "meta",
    )
    m_out2, m_inj = hc_prepare(mx, mwd, mwu, inject_weight=mwi)
    assert m_out2.shape == (2, 3, hidden_dim)
    assert (m_inj.shape, m_inj.dtype) == ((2, 3, num_streams), torch.bfloat16)

    # FakeTensorMode tracing.
    with FakeTensorMode():
        fx = torch.empty((4, num_streams, hidden_dim), device="cuda", dtype=torch.bfloat16)
        fwd = torch.empty((rank, flat_dim), device="cuda", dtype=torch.bfloat16)
        fwu = torch.empty((flat_dim, rank), device="cuda", dtype=torch.bfloat16)
        fwi = torch.empty((num_streams, flat_dim), device="cuda", dtype=torch.bfloat16)
        fo, fi = hc_prepare(fx, fwd, fwu, inject_weight=fwi)
        assert fo.shape == (4, hidden_dim)
        assert fi.shape == (4, num_streams)

    # Empty tensor reference + autograd.
    xe = torch.empty((0, num_streams, hidden_dim), dtype=torch.float32, requires_grad=True)
    wde = torch.randn((rank, flat_dim), dtype=torch.float32, requires_grad=True)
    wue = torch.randn((flat_dim, rank), dtype=torch.float32, requires_grad=True)
    wie = torch.randn((num_streams, flat_dim), dtype=torch.float32, requires_grad=True)
    oe, ie = hc_prepare_reference(xe, wde, wue, inject_weight=wie)
    assert oe.shape == (0, hidden_dim)
    assert ie.shape == (0, num_streams)
    (oe.sum() + ie.sum()).backward()
    assert xe.grad is not None
    assert wde.grad is not None
    assert wue.grad is not None

    # CPU rejection and metadata validation errors.
    cx = torch.randn(2, num_streams, hidden_dim, dtype=torch.bfloat16)
    cwd = torch.randn(rank, flat_dim, dtype=torch.bfloat16)
    cwu = torch.randn(flat_dim, rank, dtype=torch.bfloat16)
    cwi = torch.randn(num_streams, flat_dim, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
        hc_prepare(cx, cwd, cwu)
    with pytest.raises(ValueError, match="down_weight shape"):
        hc_prepare(cx, torch.randn(rank, flat_dim - 1, dtype=torch.bfloat16), cwu)
    with pytest.raises(ValueError, match="up_weight shape"):
        hc_prepare(cx, cwd, torch.randn(flat_dim, rank - 1, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="inject_bias requires inject_weight"):
        hc_prepare(cx, cwd, cwu, inject_bias=torch.randn(num_streams, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="activation must be 'silu' or None"):
        hc_prepare(cx, cwd, cwu, activation="gelu")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="inject_weight shape"):
        hc_prepare(
            cx, cwd, cwu, inject_weight=torch.randn(num_streams + 1, flat_dim, dtype=torch.bfloat16)
        )
    with pytest.raises(ValueError, match="down_bias dtype"):
        hc_prepare(cx, cwd, cwu, down_bias=torch.randn(rank, dtype=torch.float16))
    with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
        hc_prepare(cx, cwd, cwu, inject_weight=cwi)


# ---------------------------------------------------------------------------
# hc_prepare (ConvRotInt8Tensor): offline zero-spill, policies, GPU parity,
# torch.compile, CUDA Graphs, and validation contracts
# ---------------------------------------------------------------------------


def _int8_tolerance(dtype: torch.dtype) -> tuple[float, float]:
    """Tolerance for ConvRot INT8 activations/weights vs FP32 dequantized reference."""
    if dtype is torch.bfloat16:
        return 5e-2, 5e-2
    if dtype is torch.float16:
        return 3e-2, 3e-2
    return 3e-2, 3e-2


def _make_convrot_int8_hc_weights(
    num_streams: int,
    hidden_dim: int,
    rank: int,
    *,
    device: str | torch.device,
    dtype: torch.dtype,
    group_sizes: tuple[int, int] = (64, 64),
    with_bias: bool = False,
    bias_dtype: torch.dtype | None = None,
    inject_mode: str = "dense",
    act_scales: tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None] = (
        None,
        None,
        None,
    ),
) -> tuple[
    ConvRotInt8Tensor,
    ConvRotInt8Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | ConvRotInt8Tensor | None,
    torch.Tensor | None,
]:
    down_group_size, up_group_size = group_sizes
    down_act_scale, up_act_scale, inject_act_scale = act_scales
    flat_dim = num_streams * hidden_dim
    b_dtype = dtype if bias_dtype is None else bias_dtype
    wd_hp = torch.randn(rank, flat_dim, device=device, dtype=dtype) * (flat_dim**-0.5)
    wu_hp = torch.randn(flat_dim, rank, device=device, dtype=dtype) * (rank**-0.5)
    wd = ConvRotInt8Tensor.from_hp(
        wd_hp, group_size=down_group_size, act_per_tensor_scale=down_act_scale
    )
    wu = ConvRotInt8Tensor.from_hp(
        wu_hp, group_size=up_group_size, act_per_tensor_scale=up_act_scale
    )
    bd = torch.randn(rank, device=device, dtype=b_dtype) * 0.05 if with_bias else None
    bu = torch.randn(flat_dim, device=device, dtype=b_dtype) * 0.05 if with_bias else None
    wi: torch.Tensor | ConvRotInt8Tensor | None
    if inject_mode == "none":
        wi = None
    elif inject_mode == "dense":
        wi = torch.randn(num_streams, flat_dim, device=device, dtype=dtype) * (flat_dim**-0.5)
    elif inject_mode == "dense-fp32":
        wi = torch.randn(num_streams, flat_dim, device=device, dtype=torch.float32) * (
            flat_dim**-0.5
        )
    elif inject_mode == "int8":
        wi_hp = torch.randn(num_streams, flat_dim, device=device, dtype=dtype) * (flat_dim**-0.5)
        wi = ConvRotInt8Tensor.from_hp(
            wi_hp, group_size=down_group_size, act_per_tensor_scale=inject_act_scale
        )
    else:
        raise AssertionError(f"unexpected inject_mode={inject_mode!r}")
    bi = (
        torch.randn(num_streams, device=device, dtype=b_dtype) * 0.05
        if (wi is not None and with_bias)
        else None
    )
    return wd, wu, bd, bu, wi, bi


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    (
        "rows",
        "num_streams",
        "hidden_dim",
        "rank",
        "dtype",
        "group_sizes",
        "inject_mode",
        "with_bias",
        "activation",
    ),
    [
        pytest.param(
            1, 4, 2048, 256, torch.bfloat16, (64, 64), "dense", False, "silu", id="qwen4-35b-m1"
        ),
        pytest.param(
            1,
            4,
            2560,
            256,
            torch.bfloat16,
            (64, 64),
            "int8",
            True,
            "silu",
            id="qwen4-27b-m1-qinj",
        ),
        pytest.param(
            1,
            4,
            256,
            512,
            torch.bfloat16,
            (256, 64),
            "dense",
            True,
            "silu",
            id="m1-wide-r512-gs256",
        ),
        pytest.param(
            1,
            4,
            256,
            1024,
            torch.bfloat16,
            (64, 256),
            "int8",
            True,
            "silu",
            id="m1-max-r1024-gs256",
        ),
        pytest.param(
            1, 4, 256, 64, torch.bfloat16, (64, 16), "none", True, None, id="m1-mixed-gs-none"
        ),
        pytest.param(
            1, 3, 192, 96, torch.float16, (16, 16), "dense", True, "silu", id="m1-g3-fp16"
        ),
        pytest.param(
            1, 1, 128, 64, torch.bfloat16, (64, 64), "int8", True, "silu", id="m1-g1-qinj"
        ),
        pytest.param(1, 6, 128, 48, torch.bfloat16, (16, 16), "dense", False, "silu", id="m1-g6"),
        pytest.param(1, 4, 256, 64, torch.float32, (64, 64), "dense", True, "silu", id="m1-fp32"),
        pytest.param(
            4, 4, 2048, 256, torch.bfloat16, (64, 64), "dense", True, "silu", id="qwen4-m4-tc"
        ),
        pytest.param(
            4,
            4,
            2048,
            144,
            torch.bfloat16,
            (256, 16),
            "dense",
            True,
            "silu",
            id="m4-h2048-rank144-dense-inj",
        ),
        pytest.param(
            32, 4, 512, 128, torch.float16, (64, 64), "int8", True, "silu", id="m32-fp16-qinj"
        ),
        pytest.param(
            32,
            4,
            256,
            80,
            torch.bfloat16,
            (64, 16),
            "dense",
            True,
            "silu",
            id="m32-rank80-dense-inj",
        ),
        pytest.param(
            64, 4, 512, 128, torch.bfloat16, (64, 64), "dense", False, None, id="m64-bf16-tc"
        ),
        pytest.param(
            128, 4, 512, 256, torch.bfloat16, (64, 64), "dense", True, "silu", id="m128-bf16-tc"
        ),
        pytest.param(
            288,
            4,
            256,
            128,
            torch.bfloat16,
            (64, 64),
            "dense",
            True,
            "silu",
            id="prefill-m288-bf16",
        ),
        pytest.param(
            288,
            4,
            256,
            128,
            torch.bfloat16,
            (64, 64),
            "int8",
            False,
            "silu",
            id="prefill-m288-qinj",
        ),
        pytest.param(
            4, 4, 256, 64, torch.float32, (64, 64), "dense-fp32", True, "silu", id="m4-fp32-tc"
        ),
        pytest.param(
            4, 4, 192, 64, torch.bfloat16, (64, 64), "dense", True, "silu", id="m4-h192-rows-stage1"
        ),
    ],
)
def test_hc_prepare_convrot_int8_parity_and_launch_paths(
    device: str,
    rows: int,
    num_streams: int,
    hidden_dim: int,
    rank: int,
    dtype: torch.dtype,
    group_sizes: tuple[int, int],
    inject_mode: str,
    with_bias: bool,
    activation: str,
) -> None:
    down_gs, _ = group_sizes
    torch.manual_seed(3000 + rows * 19 + num_streams * 7 + rank + down_gs)
    x = torch.randn(rows, num_streams, hidden_dim, device=device, dtype=dtype) * 0.5
    wd, wu, bd, bu, wi, bi = _make_convrot_int8_hc_weights(
        num_streams,
        hidden_dim,
        rank,
        device=device,
        dtype=dtype,
        group_sizes=group_sizes,
        with_bias=with_bias,
        inject_mode=inject_mode,
    )

    with torch.inference_mode():
        result, launches = _record_triton_launches(
            lambda: hc_prepare(
                x,
                wd,
                wu,
                down_bias=bd,
                up_bias=bu,
                inject_weight=wi,
                inject_bias=bi,
                activation=activation,  # type: ignore[arg-type]
            )
        )
        ref = hc_prepare_reference(
            x,
            wd,
            wu,
            down_bias=bd,
            up_bias=bu,
            inject_weight=wi,
            inject_bias=bi,
            activation=activation,  # type: ignore[arg-type]
        )

    target = AcceleratorTarget.from_device(torch.device(device))
    if rows == 1 and target.is_nvidia_cuda and target.is_supported:
        assert launches == [
            "hc_down_int8_m1_nvidia_kernel",
            "hc_reduce_rot_quant_kernel",
            "hc_up_mix_int8_m1_nvidia_kernel",
        ]
    elif rows == 1 and target.is_amd_hip and target.is_supported:
        assert launches == [
            "hc_down_int8_m1_amd_kernel",
            "hc_up_mix_int8_m1_amd_kernel",
        ]
    elif rows > 1 or not target.is_supported:
        plan = _plan_int8_tc(
            target,
            HcPrepareInputs(
                num_streams=num_streams,
                hidden_dim=hidden_dim,
                rank=rank,
                n_down=rank
                + (num_streams if wi is not None and inject_mode != "dense-fp32" else 0),
                total_rows=rows,
            ),
            num_sms=torch.cuda.get_device_properties(torch.device(device)).multi_processor_count,
        )
        can_stream_s1 = (
            hidden_dim <= 4096 and hidden_dim % down_gs == 0 and hidden_dim % plan.down_block_k == 0
        )
        if rows <= plan.max_fused_rows and can_stream_s1:
            assert launches[:4] == [
                "hc_prep_int8_streams_kernel",
                "hc_down_int8_tc_kernel",
                "hc_reduce_rot_quant_kernel",
                "hc_up_mix_int8_tc_kernel",
            ]
        else:
            assert "hc_gate_mix_kernel" in launches

    rtol, atol = _int8_tolerance(dtype)
    if wi is not None:
        assert isinstance(result, tuple)
        assert isinstance(ref, tuple)
        assert result[0].dtype is dtype
        assert result[1].dtype is dtype
        torch.testing.assert_close(result[0], ref[0], rtol=rtol, atol=atol)
        torch.testing.assert_close(result[1], ref[1], rtol=rtol, atol=atol)
    else:
        assert isinstance(result, torch.Tensor)
        assert isinstance(ref, torch.Tensor)
        assert result.dtype is dtype
        torch.testing.assert_close(result, ref, rtol=rtol, atol=atol)


@pytest.mark.parametrize("device", _DEVICES)
def test_hc_prepare_convrot_int8_static_scales_and_inject_variants(device: str) -> None:
    """Verify static act scales, FP32 bias, mismatched INT8 inject, and FP32 dense inject."""
    torch.manual_seed(3200)
    num_streams, hidden_dim, rank = 4, 256, 64
    flat_dim = num_streams * hidden_dim
    dtype = torch.bfloat16
    rtol, atol = _int8_tolerance(dtype)

    s_down = torch.tensor(0.015, device=device, dtype=torch.float32)
    s_up = torch.tensor(0.012, device=device, dtype=torch.float32)
    wd, wu, bd, bu, wi, bi = _make_convrot_int8_hc_weights(
        num_streams,
        hidden_dim,
        rank,
        device=device,
        dtype=dtype,
        with_bias=True,
        bias_dtype=torch.float32,
        inject_mode="int8",
        act_scales=(s_down, s_up, s_down),
    )
    wi_mis = ConvRotInt8Tensor.from_hp(
        torch.randn(num_streams, flat_dim, device=device, dtype=dtype) * (flat_dim**-0.5),
        group_size=16,
    )
    wi_f32 = torch.randn(num_streams, flat_dim, device=device, dtype=torch.float32) * (
        flat_dim**-0.5
    )
    for rows in (1, 4, 160):
        x = torch.randn(rows, num_streams, hidden_dim, device=device, dtype=dtype) * 0.5
        for wi_case in (wi, wi_mis, wi_f32):
            with torch.inference_mode():
                out_c, inj_c = hc_prepare(
                    x, wd, wu, down_bias=bd, up_bias=bu, inject_weight=wi_case, inject_bias=bi
                )
                ref_co, ref_ci = hc_prepare_reference(
                    x, wd, wu, down_bias=bd, up_bias=bu, inject_weight=wi_case, inject_bias=bi
                )
            assert out_c.dtype is dtype
            assert inj_c.dtype is dtype
            torch.testing.assert_close(out_c, ref_co, rtol=rtol, atol=atol)
            torch.testing.assert_close(inj_c, ref_ci, rtol=rtol, atol=atol)


@pytest.mark.parametrize("device", _DEVICES)
def test_hc_prepare_convrot_int8_zeros_strided_and_autocast(device: str) -> None:
    """Verify all-zero input, 2-D/4-D strided inputs, and ambient torch.autocast isolation."""
    torch.manual_seed(3210)
    num_streams, hidden_dim, rank = 4, 256, 64
    dtype = torch.bfloat16
    rtol, atol = _int8_tolerance(dtype)
    wd_dyn, wu_dyn, bd_dyn, bu_dyn, wi_dyn, bi_dyn = _make_convrot_int8_hc_weights(
        num_streams, hidden_dim, rank, device=device, dtype=dtype, with_bias=True
    )
    for rows in (1, 4):
        xz = torch.zeros(rows, num_streams, hidden_dim, device=device, dtype=dtype)
        with torch.inference_mode():
            oz, iz = hc_prepare(
                xz,
                wd_dyn,
                wu_dyn,
                down_bias=bd_dyn,
                up_bias=bu_dyn,
                inject_weight=wi_dyn,
                inject_bias=bi_dyn,
            )
            ref_oz, ref_iz = hc_prepare_reference(
                xz,
                wd_dyn,
                wu_dyn,
                down_bias=bd_dyn,
                up_bias=bu_dyn,
                inject_weight=wi_dyn,
                inject_bias=bi_dyn,
            )
        assert torch.isfinite(oz).all()
        assert torch.isfinite(iz).all()
        torch.testing.assert_close(oz, ref_oz, rtol=rtol, atol=atol)
        torch.testing.assert_close(iz, ref_iz, rtol=rtol, atol=atol)

    x_backing = torch.randn(2, 6, num_streams, hidden_dim, device=device, dtype=dtype) * 0.5
    x_2d = x_backing[0, 0].contiguous()
    x_strided = x_backing[:, ::2]
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        o_2d, i_2d = hc_prepare(x_2d, wd_dyn, wu_dyn, inject_weight=wi_dyn)
        o_s, i_s = hc_prepare(x_strided, wd_dyn, wu_dyn, inject_weight=wi_dyn)
    assert (o_2d.shape, i_2d.shape, o_2d.dtype) == ((hidden_dim,), (num_streams,), dtype)
    assert (o_s.shape, i_s.shape, o_s.dtype) == ((2, 3, hidden_dim), (2, 3, num_streams), dtype)
    with torch.inference_mode():
        ref_2do, ref_2di = hc_prepare_reference(x_2d, wd_dyn, wu_dyn, inject_weight=wi_dyn)
        ref_so, ref_si = hc_prepare_reference(x_strided, wd_dyn, wu_dyn, inject_weight=wi_dyn)
    torch.testing.assert_close(o_2d, ref_2do, rtol=rtol, atol=atol)
    torch.testing.assert_close(i_2d, ref_2di, rtol=rtol, atol=atol)
    torch.testing.assert_close(o_s, ref_so, rtol=rtol, atol=atol)
    torch.testing.assert_close(i_s, ref_si, rtol=rtol, atol=atol)


@pytest.mark.parametrize("device", _DEVICES)
def test_hc_prepare_convrot_int8_compile_and_cudagraph(device: str) -> None:
    """Verify fullgraph dynamic/static torch.compile and CUDA/HIP Graph capture & replay."""
    torch.manual_seed(3300)
    num_streams, hidden_dim, rank = 4, 256, 64
    dtype = torch.bfloat16
    rtol, atol = _int8_tolerance(dtype)
    wd, wu, bd, bu, wi_dense, bi = _make_convrot_int8_hc_weights(
        num_streams, hidden_dim, rank, device=device, dtype=dtype, with_bias=True
    )
    _, _, _, _, wi_int8, _ = _make_convrot_int8_hc_weights(
        num_streams, hidden_dim, rank, device=device, dtype=dtype, inject_mode="int8"
    )
    assert wi_dense is not None
    assert wi_int8 is not None
    assert bd is not None
    assert bu is not None
    assert bi is not None

    def _fn(
        x_in: torch.Tensor,
        w_down: ConvRotInt8Tensor,
        w_up: ConvRotInt8Tensor,
        w_inj: torch.Tensor | ConvRotInt8Tensor,
        b_down: torch.Tensor,
        b_up: torch.Tensor,
        b_inj: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return hc_prepare(
            x_in,
            w_down,
            w_up,
            down_bias=b_down,
            up_bias=b_up,
            inject_weight=w_inj,
            inject_bias=b_inj,
        )

    for wi in (wi_dense, wi_int8):
        # Dynamic fullgraph torch.compile across multiple batch sizes.
        torch.compiler.reset()
        counter = CompileCounterWithBackend("inductor" if wi is wi_dense else "eager")
        compiled = torch.compile(_fn, backend=counter, fullgraph=True, dynamic=True)
        with torch.inference_mode():
            for rows in (3, 4, 19, 48):
                xc = torch.randn(rows, num_streams, hidden_dim, device=device, dtype=dtype) * 0.5
                out_c, inj_c = compiled(xc, wd, wu, wi, bd, bu, bi)
                ref_o, ref_i = hc_prepare_reference(
                    xc, wd, wu, down_bias=bd, up_bias=bu, inject_weight=wi, inject_bias=bi
                )
                torch.testing.assert_close(out_c, ref_o, rtol=rtol, atol=atol)
                torch.testing.assert_close(inj_c, ref_i, rtol=rtol, atol=atol)
        assert counter.frame_count == 1

        # Static M=1 fullgraph torch.compile.
        torch.compiler.reset()
        counter_m1 = CompileCounterWithBackend("eager")
        compiled_m1 = torch.compile(_fn, backend=counter_m1, fullgraph=True, dynamic=False)
        with torch.inference_mode():
            x1 = torch.randn(1, num_streams, hidden_dim, device=device, dtype=dtype) * 0.5
            out_1, inj_1 = compiled_m1(x1, wd, wu, wi, bd, bu, bi)
            ref_1o, ref_1i = hc_prepare_reference(
                x1, wd, wu, down_bias=bd, up_bias=bu, inject_weight=wi, inject_bias=bi
            )
            torch.testing.assert_close(out_1, ref_1o, rtol=rtol, atol=atol)
            torch.testing.assert_close(inj_1, ref_1i, rtol=rtol, atol=atol)
        assert counter_m1.frame_count == 1

        # CUDA/HIP Graph capture and replay at M=1 and M=4.
        for rows in (1, 4):
            with torch.inference_mode():
                gx = torch.randn(rows, num_streams, hidden_dim, device=device, dtype=dtype) * 0.5
                _ = hc_prepare(
                    gx, wd, wu, down_bias=bd, up_bias=bu, inject_weight=wi, inject_bias=bi
                )
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    g_out, g_inj = hc_prepare(
                        gx, wd, wu, down_bias=bd, up_bias=bu, inject_weight=wi, inject_bias=bi
                    )
                nx = torch.randn_like(gx)
                gx.copy_(nx)
                graph.replay()
                torch.cuda.synchronize()
                ref_go, ref_gi = hc_prepare_reference(
                    nx, wd, wu, down_bias=bd, up_bias=bu, inject_weight=wi, inject_bias=bi
                )
                torch.testing.assert_close(g_out, ref_go, rtol=rtol, atol=atol)
                torch.testing.assert_close(g_inj, ref_gi, rtol=rtol, atol=atol)


def test_hc_prepare_convrot_int8_meta_and_fake() -> None:
    """Verify meta device and FakeTensorMode tracing with ConvRotInt8Tensor weights."""
    num_streams, hidden_dim, rank = 4, 128, 32
    flat_dim = num_streams * hidden_dim

    mx = torch.empty((2, 3, num_streams, hidden_dim), device="meta", dtype=torch.bfloat16)
    mwd = ConvRotInt8Tensor.from_quantized(
        torch.empty((rank, flat_dim), device="meta", dtype=torch.int8),
        torch.empty((rank,), device="meta", dtype=torch.float32),
        group_size=64,
        logical_dtype=torch.bfloat16,
    )
    mwu = ConvRotInt8Tensor.from_quantized(
        torch.empty((flat_dim, rank), device="meta", dtype=torch.int8),
        torch.empty((flat_dim,), device="meta", dtype=torch.float32),
        group_size=16,
        logical_dtype=torch.bfloat16,
    )
    mwi = ConvRotInt8Tensor.from_quantized(
        torch.empty((num_streams, flat_dim), device="meta", dtype=torch.int8),
        torch.empty((num_streams,), device="meta", dtype=torch.float32),
        group_size=64,
        logical_dtype=torch.bfloat16,
    )
    m_out = hc_prepare(mx, mwd, mwu)
    assert (m_out.shape, m_out.dtype, m_out.device.type) == (
        (2, 3, hidden_dim),
        torch.bfloat16,
        "meta",
    )
    m_out2, m_inj = hc_prepare(mx, mwd, mwu, inject_weight=mwi)
    assert (m_out2.shape, m_inj.shape, m_inj.dtype) == (
        (2, 3, hidden_dim),
        (2, 3, num_streams),
        torch.bfloat16,
    )

    with FakeTensorMode():
        fx = torch.empty((4, num_streams, hidden_dim), device="cuda", dtype=torch.bfloat16)
        fwd = ConvRotInt8Tensor.from_quantized(
            torch.empty((rank, flat_dim), device="cuda", dtype=torch.int8),
            torch.empty((rank,), device="cuda", dtype=torch.float32),
            group_size=64,
            logical_dtype=torch.bfloat16,
        )
        fwu = ConvRotInt8Tensor.from_quantized(
            torch.empty((flat_dim, rank), device="cuda", dtype=torch.int8),
            torch.empty((flat_dim,), device="cuda", dtype=torch.float32),
            group_size=16,
            logical_dtype=torch.bfloat16,
        )
        fwi = torch.empty((num_streams, flat_dim), device="cuda", dtype=torch.bfloat16)
        fo, fi = hc_prepare(fx, fwd, fwu, inject_weight=fwi)
        assert fo.shape == (4, hidden_dim)
        assert fi.shape == (4, num_streams)


def test_hc_prepare_convrot_int8_validation_and_empty_cpu() -> None:
    """Verify CPU rejection, quantized metadata validation errors, and empty M=0 reference."""
    num_streams, hidden_dim, rank = 4, 128, 32
    flat_dim = num_streams * hidden_dim

    cx = torch.randn(2, num_streams, hidden_dim, dtype=torch.bfloat16)
    cwd_dense = torch.randn(rank, flat_dim, dtype=torch.bfloat16)
    cwu_dense = torch.randn(flat_dim, rank, dtype=torch.bfloat16)
    cwd_q = ConvRotInt8Tensor.from_hp(cwd_dense, group_size=64)
    cwu_q = ConvRotInt8Tensor.from_hp(cwu_dense, group_size=16)
    cwi_q = ConvRotInt8Tensor.from_hp(
        torch.randn(num_streams, flat_dim, dtype=torch.bfloat16), group_size=64
    )
    trellis_blocks = flat_dim // 64
    c_trellis = ConvRotTrellisTensor.from_quantized(
        torch.zeros((rank * trellis_blocks * 8,), dtype=torch.uint8),
        torch.ones((rank, trellis_blocks), dtype=torch.uint8),
        torch.ones((rank,), dtype=torch.float32),
        torch.arange(0, (rank + 1) * trellis_blocks * 8, trellis_blocks * 8, dtype=torch.int32),
        block_size=64,
        group_size=64,
        logical_dtype=torch.bfloat16,
    )
    bad_wd = ConvRotInt8Tensor.from_hp(
        torch.randn(rank, flat_dim - 64, dtype=torch.bfloat16), group_size=64
    )
    bad_dt = ConvRotInt8Tensor.from_hp(
        torch.randn(rank, flat_dim, dtype=torch.float16), group_size=64
    )

    with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
        hc_prepare(cx, cwd_q, cwu_q)
    with pytest.raises(ValueError, match="requires both down_weight and up_weight"):
        hc_prepare(cx, cwd_q, cwu_dense)
    with pytest.raises(ValueError, match="requires both down_weight and up_weight"):
        hc_prepare(cx, cwd_dense, cwu_q)
    with pytest.raises(ValueError, match="requires unquantized inject_weight"):
        hc_prepare(cx, cwd_dense, cwu_dense, inject_weight=cwi_q)
    with pytest.raises(NotImplementedError, match="transposed"):
        hc_prepare(cx, cwu_q.T, cwu_q)
    with pytest.raises(NotImplementedError, match="transposed"):
        hc_prepare(cx, cwd_q, cwd_q.T)
    with pytest.raises(ValueError, match="requires both down_weight and up_weight"):
        hc_prepare(cx, c_trellis, cwu_q)
    with pytest.raises(
        ValueError, match="inject_weight must be an unquantized tensor or ConvRotInt8"
    ):
        hc_prepare(cx, cwd_q, cwu_q, inject_weight=c_trellis)
    with pytest.raises(ValueError, match="down_weight shape"):
        hc_prepare(cx, bad_wd, cwu_q)
    with pytest.raises(ValueError, match="down_weight logical dtype"):
        hc_prepare(cx, bad_dt, cwu_q)

    xe = torch.empty((0, num_streams, hidden_dim), dtype=torch.bfloat16)
    oe, ie = hc_prepare_reference(
        xe, cwd_q, cwu_q, inject_weight=torch.randn(num_streams, flat_dim, dtype=torch.bfloat16)
    )
    assert oe.shape == (0, hidden_dim)
    assert ie.shape == (0, num_streams)


@pytest.mark.parametrize("device", _DEVICES)
def test_hc_prepare_convrot_int8_autograd_rejected_and_empty_gpu(device: str) -> None:
    """Verify ConvRotInt8Tensor hc_prepare rejects autograd and handles empty M=0 on GPU."""
    num_streams, hidden_dim, rank = 4, 128, 32
    wd, wu, _, _, wi, _ = _make_convrot_int8_hc_weights(
        num_streams, hidden_dim, rank, device=device, dtype=torch.bfloat16, group_sizes=(64, 16)
    )

    xg = torch.randn(2, num_streams, hidden_dim, device=device, dtype=torch.bfloat16)
    xg.requires_grad_(True)
    with pytest.raises(RuntimeError, match="autograd"):
        hc_prepare(xg, wd, wu, inject_weight=wi)

    xe = torch.empty((0, num_streams, hidden_dim), device=device, dtype=torch.bfloat16)
    with torch.inference_mode():
        oe, ie = hc_prepare(xe, wd, wu, inject_weight=wi)
    assert oe.shape == (0, hidden_dim)
    assert ie.shape == (0, num_streams)
    assert oe.device == xe.device
    assert ie.device == xe.device

    # Differentiable quantized weight scales must also be rejected across all paths.
    x_no_grad = torch.randn(1, num_streams, hidden_dim, device=device, dtype=torch.bfloat16)
    wd_sgrad = ConvRotInt8Tensor.from_quantized(
        wd.qdata, wd.scale.clone().requires_grad_(True), group_size=64, logical_dtype=torch.bfloat16
    )
    wu_sgrad = ConvRotInt8Tensor.from_quantized(
        wu.qdata, wu.scale.clone().requires_grad_(True), group_size=16, logical_dtype=torch.bfloat16
    )
    wi_q = ConvRotInt8Tensor.from_hp(
        torch.randn(num_streams, num_streams * hidden_dim, device=device, dtype=torch.bfloat16),
        group_size=64,
    )
    wi_sgrad = ConvRotInt8Tensor.from_quantized(
        wi_q.qdata,
        wi_q.scale.clone().requires_grad_(True),
        group_size=64,
        logical_dtype=torch.bfloat16,
    )
    with pytest.raises(RuntimeError, match="autograd"):
        hc_prepare(x_no_grad, wd_sgrad, wu)
    with pytest.raises(RuntimeError, match="autograd"):
        hc_prepare(x_no_grad, wd, wu_sgrad)
    with pytest.raises(RuntimeError, match="autograd"):
        hc_prepare(x_no_grad, wd, wu, inject_weight=wi_sgrad)


@pytest.mark.parametrize("device", _DEVICES)
def test_hc_prepare_convrot_int8_edge_cases_strided_unaligned_fp16_and_m1_autocast(
    device: str,
) -> None:
    """Regression tests for PR #567 P2 edge cases (strided, unaligned compile, FP16, autocast)."""
    torch.manual_seed(3400)
    num_streams, hidden_dim, rank = 4, 128, 32
    flat_dim = num_streams * hidden_dim
    rtol, atol = _int8_tolerance(torch.bfloat16)
    wd, wu, _, _, wi_dense, _ = _make_convrot_int8_hc_weights(
        num_streams, hidden_dim, rank, device=device, dtype=torch.bfloat16, group_sizes=(64, 16)
    )

    # 1. Non-unit last-dim stride (x = backing[..., ::2]) routes cleanly through fallback gate_mix.
    x_nonunit = torch.randn(3, num_streams, hidden_dim * 2, device=device, dtype=torch.bfloat16)[
        ..., ::2
    ]
    with torch.inference_mode():
        o_nu, i_nu = hc_prepare(x_nonunit, wd, wu, inject_weight=wi_dense)
        ref_o, ref_i = hc_prepare_reference(x_nonunit, wd, wu, inject_weight=wi_dense)
    torch.testing.assert_close(o_nu, ref_o, rtol=rtol, atol=atol)
    torch.testing.assert_close(i_nu, ref_i, rtol=rtol, atol=atol)

    # 2. Unaligned storage_offset={1, 4} ConvRotInt8Tensor at M=1 works under eager & compile.
    x1 = torch.randn(1, num_streams, hidden_dim, device=device, dtype=torch.bfloat16) * 0.5
    for offset in (1, 4):
        buf_d = torch.empty((rank * flat_dim + offset,), device=device, dtype=torch.int8)
        buf_d[offset:].copy_(wd.qdata.reshape(-1))
        wd_unaligned = ConvRotInt8Tensor.from_quantized(
            buf_d[offset:].view(rank, flat_dim),
            wd.scale,
            group_size=64,
            logical_dtype=torch.bfloat16,
        )
        torch.compiler.reset()
        compiled_m1 = torch.compile(hc_prepare, fullgraph=True, dynamic=False)
        with torch.inference_mode():
            o_eager = hc_prepare(x1, wd_unaligned, wu)
            o_comp = compiled_m1(x1, wd_unaligned, wu)
            ref_u = hc_prepare_reference(x1, wd_unaligned, wu)
        torch.testing.assert_close(o_eager, ref_u, rtol=rtol, atol=atol)
        torch.testing.assert_close(o_comp, ref_u, rtol=rtol, atol=atol)

    # 3. M=1 external ConvRotInt8 inject (mismatched group_size) ignores ambient FP16 autocast.
    wi_mis = ConvRotInt8Tensor.from_hp(
        torch.randn(num_streams, flat_dim, device=device, dtype=torch.bfloat16) * (flat_dim**-0.5),
        group_size=16,
    )
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        o_ac, i_ac = hc_prepare(x1, wd, wu, inject_weight=wi_mis)
    assert o_ac.dtype is torch.bfloat16
    assert i_ac.dtype is torch.bfloat16

    # 4. FP16 fallback preserves bottleneck values > 65,504 without inf/NaN across M=1, 4, 160.
    wd_big = ConvRotInt8Tensor.from_hp(
        torch.full((16, 512), 512.0, device=device, dtype=torch.float16), group_size=64
    )
    wu_zero = ConvRotInt8Tensor.from_hp(
        torch.zeros((512, 16), device=device, dtype=torch.float16), group_size=16
    )
    for rows in (1, 4, 160):
        x_f16 = torch.ones((rows, 1, 512), device=device, dtype=torch.float16)
        with torch.inference_mode():
            o_f16 = hc_prepare(x_f16, wd_big, wu_zero)
            ref_f16 = hc_prepare_reference(x_f16, wd_big, wu_zero)
        assert o_f16.dtype is torch.float16
        assert torch.isfinite(o_f16).all()
        torch.testing.assert_close(o_f16, ref_f16, rtol=2e-3, atol=2e-3)


def _make_prologue_inputs(
    mode: str,
    rows: int,
    num_streams: int,
    hidden_dim: int,
    *,
    device: str,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, dict[str, object]]:
    if mode == "qwen4_hc_sigmoid":
        x = torch.randn(rows, hidden_dim, device=device, dtype=dtype) * 0.5
        return x, {
            "residual": torch.randn(rows, num_streams, hidden_dim, device=device, dtype=dtype)
            * 0.5,
            "residual_scale": torch.randn(rows, num_streams, device=device, dtype=dtype) * 0.5,
            "residual_scale_mode": "hc_sigmoid",
            "norm": Norm.rms(1.0 + 0.1 * torch.randn(hidden_dim, device=device, dtype=dtype)),
        }
    if mode == "grouped_offset_identity_scale":
        x = torch.randn(rows, hidden_dim, device=device, dtype=dtype) * 0.5
        return x, {
            "residual": torch.randn(rows, num_streams, hidden_dim, device=device, dtype=dtype)
            * 0.5,
            "residual_scale": torch.randn(rows, num_streams, device=device, dtype=dtype) * 0.5,
            "residual_scale_mode": "identity",
            "norm": Norm.rms(
                0.1 * torch.randn(num_streams, hidden_dim, device=device, dtype=dtype),
                eps=1e-5,
                weight_offset=1.0,
            ),
        }
    if mode == "residual_hc_sigmoid_only":
        x = torch.randn(rows, hidden_dim, device=device, dtype=dtype) * 0.5
        return x, {
            "residual": torch.randn(rows, num_streams, hidden_dim, device=device, dtype=dtype)
            * 0.5,
            "residual_scale": torch.randn(rows, num_streams, device=device, dtype=dtype) * 0.5,
            "residual_scale_mode": "hc_sigmoid",
        }
    x = torch.randn(rows, num_streams, hidden_dim, device=device, dtype=dtype) * 0.5
    if mode == "residual_only":
        return x, {
            "residual": torch.randn(rows, num_streams, hidden_dim, device=device, dtype=dtype)
            * 0.5,
        }
    if mode == "norm_only_no_weight":
        return x, {"norm": Norm.rms()}
    assert mode == "norm_weight_only"
    return x, {"norm": Norm.rms(1.0 + 0.1 * torch.randn(hidden_dim, device=device, dtype=dtype))}


def _assert_fused_prologue_launches(
    launches: list[str],
    *,
    device: str,
    rows: int,
    num_streams: int,
    hidden_dim: int,
    rank: int,
    down_gs: int,
    has_inject: bool,
) -> None:
    target = AcceleratorTarget.from_device(torch.device(device))
    plan = _plan_int8_tc(
        target,
        HcPrepareInputs(
            num_streams=num_streams,
            hidden_dim=hidden_dim,
            rank=rank,
            n_down=rank + (num_streams if has_inject else 0),
            total_rows=rows,
        ),
        num_sms=torch.cuda.get_device_properties(torch.device(device)).multi_processor_count,
    )
    can_stream_s1 = (
        hidden_dim <= 4096 and hidden_dim % down_gs == 0 and hidden_dim % plan.down_block_k == 0
    )
    if rows <= 128 and can_stream_s1 and (rows > 1 or plan.use_pdl):
        assert launches[:4] == [
            "hc_prep_int8_streams_kernel",
            "hc_down_int8_tc_kernel",
            "hc_reduce_rot_quant_kernel",
            "hc_up_mix_int8_tc_kernel",
        ]
        assert "hc_prologue_kernel" not in launches
    elif rows == 1 and not plan.use_pdl:
        expected_m1 = (
            ["hc_prologue_kernel", "hc_down_int8_m1_amd_kernel", "hc_up_mix_int8_m1_amd_kernel"]
            if target.is_amd_hip
            else [
                "hc_prologue_kernel",
                "hc_down_int8_m1_nvidia_kernel",
                "hc_reduce_rot_quant_kernel",
                "hc_up_mix_int8_m1_nvidia_kernel",
            ]
        )
        assert launches[: len(expected_m1)] == expected_m1
    elif rows <= 128 and not can_stream_s1:
        assert "hc_gate_mix_kernel" in launches


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    (
        "rows",
        "num_streams",
        "hidden_dim",
        "rank",
        "dtype",
        "down_gs",
        "inject_mode",
        "mode",
    ),
    [
        pytest.param(
            1,
            4,
            2048,
            256,
            torch.bfloat16,
            256,
            "dense",
            "qwen4_hc_sigmoid",
            id="m1-h2048-gs256-qwen4",
        ),
        pytest.param(
            1,
            4,
            2048,
            256,
            torch.bfloat16,
            256,
            "dense",
            "residual_hc_sigmoid_only",
            id="m1-h2048-residual-only-fused",
        ),
        pytest.param(
            4,
            4,
            2048,
            256,
            torch.bfloat16,
            64,
            "dense",
            "qwen4_hc_sigmoid",
            id="m4-h2048-gs64-qwen4",
        ),
        pytest.param(
            6,
            4,
            2560,
            256,
            torch.bfloat16,
            256,
            "int8",
            "qwen4_hc_sigmoid",
            id="m6-h2560-gs256-qinj",
        ),
        pytest.param(
            3,
            4,
            512,
            128,
            torch.float16,
            64,
            "dense",
            "grouped_offset_identity_scale",
            id="m3-fp16-grouped-offset",
        ),
        pytest.param(
            4, 4, 512, 128, torch.bfloat16, 64, "none", "residual_only", id="m4-residual-only"
        ),
        pytest.param(
            4, 4, 512, 128, torch.bfloat16, 64, "dense", "norm_only_no_weight", id="m4-norm-only"
        ),
        pytest.param(
            4, 4, 512, 128, torch.float32, 64, "dense", "norm_weight_only", id="m4-fp32-norm-weight"
        ),
        pytest.param(
            4,
            4,
            192,
            64,
            torch.bfloat16,
            64,
            "dense",
            "qwen4_hc_sigmoid",
            id="m4-h192-bk64-fused",
        ),
        pytest.param(
            4,
            4,
            80,
            64,
            torch.bfloat16,
            16,
            "dense",
            "qwen4_hc_sigmoid",
            id="m4-h80-linear-fallback",
        ),
        pytest.param(
            140,
            4,
            256,
            64,
            torch.bfloat16,
            64,
            "dense",
            "qwen4_hc_sigmoid",
            id="prefill-m140-qwen4",
        ),
    ],
)
def test_hc_prepare_fused_prologue_convrot_int8_parity_and_launches(
    device: str,
    rows: int,
    num_streams: int,
    hidden_dim: int,
    rank: int,
    dtype: torch.dtype,
    down_gs: int,
    inject_mode: str,
    mode: str,
) -> None:
    """Verify fused residual/RMSNorm prologue parity, in-place mutation, and 4-launch fusion."""
    torch.manual_seed(4100 + rows * 13 + hidden_dim + down_gs)
    wd, wu, bd, bu, wi, bi = _make_convrot_int8_hc_weights(
        num_streams,
        hidden_dim,
        rank,
        device=device,
        dtype=dtype,
        group_sizes=(down_gs, 64),
        with_bias=(mode in ("grouped_offset_identity_scale", "norm_weight_only")),
        inject_mode=inject_mode,
    )
    x, prologue = _make_prologue_inputs(
        mode, rows, num_streams, hidden_dim, device=device, dtype=dtype
    )
    res_orig = prologue.get("residual")
    res_gpu = res_orig.clone() if isinstance(res_orig, torch.Tensor) else None
    res_ref = res_orig.clone() if isinstance(res_orig, torch.Tensor) else None
    res_2op = res_orig.clone() if isinstance(res_orig, torch.Tensor) else None
    kw_gpu: dict[str, object] = {**prologue, "residual": res_gpu}
    kw_ref: dict[str, object] = {**prologue, "residual": res_ref}

    with torch.inference_mode():
        result, launches = _record_triton_launches(
            lambda: hc_prepare(
                x,
                wd,
                wu,
                down_bias=bd,
                up_bias=bu,
                inject_weight=wi,
                inject_bias=bi,
                **kw_gpu,  # type: ignore[arg-type]
            )
        )
        ref = hc_prepare_reference(
            x,
            wd,
            wu,
            down_bias=bd,
            up_bias=bu,
            inject_weight=wi,
            inject_bias=bi,
            **kw_ref,  # type: ignore[arg-type]
        )

    _assert_fused_prologue_launches(
        launches,
        device=device,
        rows=rows,
        num_streams=num_streams,
        hidden_dim=hidden_dim,
        rank=rank,
        down_gs=down_gs,
        has_inject=wi is not None,
    )

    rtol, atol = _int8_tolerance(dtype)
    if wi is not None:
        assert isinstance(result, tuple)
        assert isinstance(ref, tuple)
        torch.testing.assert_close(result[0], ref[0], rtol=rtol, atol=atol)
        torch.testing.assert_close(result[1], ref[1], rtol=rtol, atol=atol)
    else:
        assert isinstance(result, torch.Tensor)
        assert isinstance(ref, torch.Tensor)
        torch.testing.assert_close(result, ref, rtol=rtol, atol=atol)

    if res_gpu is not None:
        assert res_ref is not None
        r_rtol, r_atol = standard_dtype_tolerance(dtype)
        torch.testing.assert_close(res_gpu, res_ref, rtol=r_rtol, atol=r_atol)

    if mode == "qwen4_hc_sigmoid" and rows <= 6:
        assert res_2op is not None
        assert res_gpu is not None
        norm_spec = prologue["norm"]
        rs = prologue["residual_scale"]
        assert isinstance(norm_spec, Norm)
        assert isinstance(norm_spec._weight, torch.Tensor)
        assert isinstance(rs, torch.Tensor)
        with torch.inference_mode():
            normed = apply_hc_prologue_standalone(
                x,
                HcPrologue(
                    residual=res_2op,
                    residual_scale=rs,
                    residual_scale_mode="hc_sigmoid",
                    norm=norm_spec,
                ),
            )
            two_op = hc_prepare(normed, wd, wu, inject_weight=wi)
        torch.testing.assert_close(res_gpu, res_2op, rtol=0.0, atol=0.0)
        assert isinstance(result, tuple)
        assert isinstance(two_op, tuple)
        torch.testing.assert_close(result[0], two_op[0], rtol=rtol, atol=atol)
        torch.testing.assert_close(result[1], two_op[1], rtol=rtol, atol=atol)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_hc_prepare_fused_prologue_dense_parity_and_autograd(
    device: str, dtype: torch.dtype
) -> None:
    """Verify dense-weight hc_prepare prologue parity (with residual) and norm-only autograd."""
    torch.manual_seed(4200 + (0 if dtype is torch.bfloat16 else 1))
    rows, num_streams, hidden_dim, rank = 4, 4, 256, 64
    flat_dim = num_streams * hidden_dim
    wd = torch.randn(rank, flat_dim, device=device, dtype=dtype) * (flat_dim**-0.5)
    wu = torch.randn(flat_dim, rank, device=device, dtype=dtype) * (rank**-0.5)
    wi = torch.randn(num_streams, flat_dim, device=device, dtype=dtype) * (flat_dim**-0.5)
    nw = 1.0 + 0.1 * torch.randn(num_streams, hidden_dim, device=device, dtype=dtype)

    x = torch.randn(rows, hidden_dim, device=device, dtype=dtype) * 0.5
    res_gpu = torch.randn(rows, num_streams, hidden_dim, device=device, dtype=dtype) * 0.5
    res_ref = res_gpu.clone()
    rscale = torch.randn(rows, num_streams, device=device, dtype=dtype) * 0.5

    with torch.inference_mode():
        (o_res_only, i_res_only), res_only_launches = _record_triton_launches(
            lambda: hc_prepare(
                x,
                wd,
                wu,
                inject_weight=wi,
                residual=res_gpu.clone(),
                residual_scale=rscale,
                residual_scale_mode="hc_sigmoid",
            )
        )
        assert res_only_launches[0] == "hc_prologue_kernel"
        ref_res_only_buf = res_ref.clone()
        o_res_ref, i_res_ref = hc_prepare_reference(
            x,
            wd,
            wu,
            inject_weight=wi,
            residual=ref_res_only_buf,
            residual_scale=rscale,
            residual_scale_mode="hc_sigmoid",
        )
        o_gpu, i_gpu = hc_prepare(
            x,
            wd,
            wu,
            inject_weight=wi,
            residual=res_gpu,
            residual_scale=rscale,
            residual_scale_mode="hc_sigmoid",
            norm=Norm.rms(nw, eps=1e-6, weight_offset=0.5),
        )
        o_ref, i_ref = hc_prepare_reference(
            x,
            wd,
            wu,
            inject_weight=wi,
            residual=res_ref,
            residual_scale=rscale,
            residual_scale_mode="hc_sigmoid",
            norm=Norm.rms(nw, eps=1e-6, weight_offset=0.5),
        )
    rtol, atol = standard_dtype_tolerance(dtype)
    torch.testing.assert_close(o_res_only, o_res_ref, rtol=rtol, atol=atol)
    torch.testing.assert_close(i_res_only, i_res_ref, rtol=rtol, atol=atol)
    torch.testing.assert_close(o_gpu, o_ref, rtol=rtol, atol=atol)
    torch.testing.assert_close(i_gpu, i_ref, rtol=rtol, atol=atol)
    torch.testing.assert_close(res_gpu, res_ref, rtol=rtol, atol=atol)

    # Dense weights + norm without residual supports autograd cleanly.
    if dtype is torch.float32:
        xg = torch.randn(2, num_streams, hidden_dim, device=device, dtype=dtype, requires_grad=True)
        nwg = nw.detach().clone().requires_grad_(True)
        wdg = wd.detach().clone().requires_grad_(True)
        wug = wu.detach().clone().requires_grad_(True)
        out = hc_prepare(xg, wdg, wug, norm=Norm.rms(nwg, eps=1e-6))
        out.sum().backward()
        for t in (xg, nwg, wdg, wug):
            assert t.grad is not None
            assert torch.isfinite(t.grad).all()


@pytest.mark.parametrize("device", _DEVICES)
def test_hc_prepare_fused_prologue_compile(device: str) -> None:
    """Verify fullgraph dynamic and static torch.compile with fused residual+RMSNorm prologue."""
    torch.manual_seed(4300)
    num_streams, hidden_dim, rank = 4, 256, 64
    dtype = torch.bfloat16
    rtol, atol = _int8_tolerance(dtype)
    wd, wu, _, _, wi, _ = _make_convrot_int8_hc_weights(
        num_streams, hidden_dim, rank, device=device, dtype=dtype, group_sizes=(64, 64)
    )
    assert wi is not None
    nw = 1.0 + 0.1 * torch.randn(hidden_dim, device=device, dtype=dtype)

    def _fused_fn(
        x_in: torch.Tensor,
        res_in: torch.Tensor,
        rscale_in: torch.Tensor,
        w_down: ConvRotInt8Tensor,
        w_up: ConvRotInt8Tensor,
        w_inj: torch.Tensor,
        w_norm: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return hc_prepare(
            x_in,
            w_down,
            w_up,
            inject_weight=w_inj,
            residual=res_in,
            residual_scale=rscale_in,
            residual_scale_mode="hc_sigmoid",
            norm=Norm.rms(w_norm, eps=1e-6),
        )

    for dynamic, row_list in ((True, (3, 4, 19, 48)), (False, (1,))):
        torch.compiler.reset()
        counter = CompileCounterWithBackend("inductor" if dynamic else "eager")
        compiled = torch.compile(_fused_fn, backend=counter, fullgraph=True, dynamic=dynamic)
        with torch.inference_mode():
            for rows in row_list:
                xc = torch.randn(rows, hidden_dim, device=device, dtype=dtype) * 0.5
                rc = torch.randn(rows, num_streams, hidden_dim, device=device, dtype=dtype) * 0.5
                rc_ref = rc.clone()
                sc = torch.randn(rows, num_streams, device=device, dtype=dtype) * 0.5
                out_c, inj_c = compiled(xc, rc, sc, wd, wu, wi, nw)
                ref_o, ref_i = hc_prepare_reference(
                    xc,
                    wd,
                    wu,
                    inject_weight=wi,
                    residual=rc_ref,
                    residual_scale=sc,
                    residual_scale_mode="hc_sigmoid",
                    norm=Norm.rms(nw, eps=1e-6),
                )
                torch.testing.assert_close(out_c, ref_o, rtol=rtol, atol=atol)
                torch.testing.assert_close(inj_c, ref_i, rtol=rtol, atol=atol)
                torch.testing.assert_close(rc, rc_ref, rtol=1e-2, atol=1e-2)
        assert counter.frame_count == 1


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("weight_kind", ["dense", "int8"])
def test_hc_prepare_residual_only_prologue_compile(device: str, weight_kind: str) -> None:
    """Verify residual-only (no norm) standalone Triton combine under dynamic & static compile."""
    torch.manual_seed(4302)
    num_streams, hidden_dim, rank = 4, 256, 64
    dtype = torch.bfloat16
    if weight_kind == "int8":
        wd, wu, _, _, wi, _ = _make_convrot_int8_hc_weights(
            num_streams, hidden_dim, rank, device=device, dtype=dtype, group_sizes=(64, 64)
        )
        rtol, atol = _int8_tolerance(dtype)
    else:
        wd = torch.randn(rank, num_streams * hidden_dim, device=device, dtype=dtype) * 0.02
        wu = torch.randn(num_streams * hidden_dim, rank, device=device, dtype=dtype) * 0.02
        wi = None
        rtol, atol = 1e-2, 1e-2

    def _run(
        x_in: torch.Tensor,
        res_in: torch.Tensor,
        rscale_in: torch.Tensor,
        w_down: torch.Tensor,
        w_up: torch.Tensor,
        w_inj: torch.Tensor | None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        return hc_prepare(
            x_in,
            w_down,
            w_up,
            inject_weight=w_inj,
            residual=res_in,
            residual_scale=rscale_in,
            residual_scale_mode="hc_sigmoid",
        )

    for dynamic, row_list in ((True, (3, 4, 7)), (False, (1,))):
        torch.compiler.reset()
        counter = CompileCounterWithBackend("inductor" if dynamic else "eager")
        compiled = torch.compile(_run, backend=counter, fullgraph=True, dynamic=dynamic)
        with torch.inference_mode():
            for rows in row_list:
                xc = torch.randn(rows, hidden_dim, device=device, dtype=dtype) * 0.5
                rc = torch.randn(rows, num_streams, hidden_dim, device=device, dtype=dtype) * 0.5
                rc_ref = rc.clone()
                sc = torch.randn(rows, num_streams, device=device, dtype=dtype) * 0.5
                out_c = compiled(xc, rc, sc, wd, wu, wi)
                out_r = hc_prepare_reference(
                    xc,
                    wd,
                    wu,
                    inject_weight=wi,
                    residual=rc_ref,
                    residual_scale=sc,
                    residual_scale_mode="hc_sigmoid",
                )
                torch.testing.assert_close(rc, rc_ref, rtol=1e-2, atol=1e-2)
                if isinstance(out_c, tuple):
                    assert isinstance(out_r, tuple)
                    torch.testing.assert_close(out_c[0], out_r[0], rtol=rtol, atol=atol)
                    torch.testing.assert_close(out_c[1], out_r[1], rtol=rtol, atol=atol)
                else:
                    assert isinstance(out_r, torch.Tensor)
                    torch.testing.assert_close(out_c, out_r, rtol=rtol, atol=atol)
        assert counter.frame_count == 1


@pytest.mark.parametrize("device", _DEVICES)
def test_hc_prepare_fused_prologue_cudagraph(device: str) -> None:
    """Verify CUDA/HIP Graph capture and replay with fused residual+RMSNorm prologue."""
    torch.manual_seed(4301)
    num_streams, hidden_dim, rank = 4, 256, 64
    dtype = torch.bfloat16
    rtol, atol = _int8_tolerance(dtype)
    wd, wu, _, _, wi, _ = _make_convrot_int8_hc_weights(
        num_streams, hidden_dim, rank, device=device, dtype=dtype, group_sizes=(64, 64)
    )
    assert wi is not None
    nw = 1.0 + 0.1 * torch.randn(hidden_dim, device=device, dtype=dtype)

    for rows in (1, 4):
        for with_norm in (True, False):
            norm_kw: dict[str, object] = {"norm": Norm.rms(nw, eps=1e-6)} if with_norm else {}
            with torch.inference_mode():
                gx = torch.randn(rows, hidden_dim, device=device, dtype=dtype) * 0.5
                gr = torch.randn(rows, num_streams, hidden_dim, device=device, dtype=dtype) * 0.5
                gs = torch.randn(rows, num_streams, device=device, dtype=dtype) * 0.5
                _ = hc_prepare(
                    gx,
                    wd,
                    wu,
                    inject_weight=wi,
                    residual=gr.clone(),
                    residual_scale=gs,
                    residual_scale_mode="hc_sigmoid",
                    **norm_kw,  # type: ignore[arg-type]
                )
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    g_out, g_inj = hc_prepare(
                        gx,
                        wd,
                        wu,
                        inject_weight=wi,
                        residual=gr,
                        residual_scale=gs,
                        residual_scale_mode="hc_sigmoid",
                        **norm_kw,  # type: ignore[arg-type]
                    )
                nx = torch.randn_like(gx)
                nr = torch.randn_like(gr)
                ns = torch.randn_like(gs)
                nr_ref = nr.clone()
                gx.copy_(nx)
                gr.copy_(nr)
                gs.copy_(ns)
                graph.replay()
                torch.cuda.synchronize()
                ref_go, ref_gi = hc_prepare_reference(
                    nx,
                    wd,
                    wu,
                    inject_weight=wi,
                    residual=nr_ref,
                    residual_scale=ns,
                    residual_scale_mode="hc_sigmoid",
                    **norm_kw,  # type: ignore[arg-type]
                )
                torch.testing.assert_close(g_out, ref_go, rtol=rtol, atol=atol)
                torch.testing.assert_close(g_inj, ref_gi, rtol=rtol, atol=atol)
                torch.testing.assert_close(gr, nr_ref, rtol=1e-2, atol=1e-2)


def test_hc_prepare_fused_prologue_validation_cpu_and_autograd() -> None:
    """Verify prologue validation and non-mutating CPU/autograd rejection."""
    num_streams, hidden_dim, rank = 4, 128, 32
    flat_dim = num_streams * hidden_dim
    cx_stream = torch.randn(2, num_streams, hidden_dim, dtype=torch.bfloat16)
    cx_branch = torch.randn(2, hidden_dim, dtype=torch.bfloat16)
    cres = torch.randn(2, num_streams, hidden_dim, dtype=torch.bfloat16)
    cres_orig = cres.clone()
    crscale = torch.randn(2, num_streams, dtype=torch.bfloat16)
    cnw = torch.ones(hidden_dim, dtype=torch.bfloat16)
    cwd = torch.randn(rank, flat_dim, dtype=torch.bfloat16)
    cwu = torch.randn(flat_dim, rank, dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
        hc_prepare(
            cx_branch,
            cwd,
            cwu,
            residual=cres,
            residual_scale=crscale,
            residual_scale_mode="hc_sigmoid",
            norm=Norm.rms(cnw, eps=1e-6),
        )
    torch.testing.assert_close(cres, cres_orig, rtol=0.0, atol=0.0)

    with pytest.raises(ValueError, match="residual_scale requires residual"):
        hc_prepare(cx_branch, cwd, cwu, residual_scale=crscale)
    with pytest.raises(ValueError, match="weight_offset requires weight"):
        Norm.rms(weight_offset=1.0)
    with pytest.raises(ValueError, match="finite"):
        Norm.rms(eps=float("nan"))
    with pytest.raises(ValueError, match="non-negative"):
        Norm.rms(eps=-1e-5)
    with pytest.raises(ValueError, match=r"does not support Norm\.layer"):
        hc_prepare(cx_stream, cwd, cwu, norm=Norm.layer(cnw))
    with pytest.raises(ValueError, match="does not support gated Norm"):
        hc_prepare(cx_stream, cwd, cwu, norm=Norm.rms(cnw, gate=torch.ones_like(cx_stream)))
    with pytest.raises(ValueError, match="residual_scale_mode"):
        hc_prepare(
            cx_branch,
            cwd,
            cwu,
            residual=cres,
            residual_scale=crscale,
            residual_scale_mode="bad",  # type: ignore[arg-type]
        )
    torch.testing.assert_close(cres, cres_orig, rtol=0.0, atol=0.0)

    cx_grad = cx_branch.clone().requires_grad_(True)
    with pytest.raises(RuntimeError, match="autograd"):
        hc_prepare(cx_grad, cwd, cwu, residual=cres, residual_scale=crscale)
    cwd_grad = cwd.clone().requires_grad_(True)
    with pytest.raises(RuntimeError, match="autograd"):
        hc_prepare(cx_branch, cwd_grad, cwu, residual=cres, residual_scale=crscale)
    torch.testing.assert_close(cres, cres_orig, rtol=0.0, atol=0.0)


def test_hc_prepare_fused_prologue_meta_and_fake() -> None:
    """Verify meta device and FakeTensorMode tracing with fused prologue."""
    num_streams, hidden_dim, rank = 4, 128, 32
    flat_dim = num_streams * hidden_dim
    mx = torch.empty((2, 3, hidden_dim), device="meta", dtype=torch.bfloat16)
    mres = torch.empty((2, 3, num_streams, hidden_dim), device="meta", dtype=torch.bfloat16)
    mrscale = torch.empty((2, 3, num_streams), device="meta", dtype=torch.bfloat16)
    mnw = torch.empty((hidden_dim,), device="meta", dtype=torch.bfloat16)
    mwd = ConvRotInt8Tensor.from_quantized(
        torch.empty((rank, flat_dim), device="meta", dtype=torch.int8),
        torch.empty((rank,), device="meta", dtype=torch.float32),
        group_size=64,
        logical_dtype=torch.bfloat16,
    )
    mwu = ConvRotInt8Tensor.from_quantized(
        torch.empty((flat_dim, rank), device="meta", dtype=torch.int8),
        torch.empty((flat_dim,), device="meta", dtype=torch.float32),
        group_size=16,
        logical_dtype=torch.bfloat16,
    )
    mwi = torch.empty((num_streams, flat_dim), device="meta", dtype=torch.bfloat16)
    mo, mi = hc_prepare(
        mx,
        mwd,
        mwu,
        inject_weight=mwi,
        residual=mres,
        residual_scale=mrscale,
        residual_scale_mode="hc_sigmoid",
        norm=Norm.rms(mnw, eps=1e-6),
    )
    assert (mo.shape, mi.shape, mo.device.type) == ((2, 3, hidden_dim), (2, 3, num_streams), "meta")

    with FakeTensorMode():
        fx = torch.empty((4, hidden_dim), device="cuda", dtype=torch.bfloat16)
        fres = torch.empty((4, num_streams, hidden_dim), device="cuda", dtype=torch.bfloat16)
        frscale = torch.empty((4, num_streams), device="cuda", dtype=torch.bfloat16)
        fnw = torch.empty((hidden_dim,), device="cuda", dtype=torch.bfloat16)
        fwd = ConvRotInt8Tensor.from_quantized(
            torch.empty((rank, flat_dim), device="cuda", dtype=torch.int8),
            torch.empty((rank,), device="cuda", dtype=torch.float32),
            group_size=64,
            logical_dtype=torch.bfloat16,
        )
        fwu = ConvRotInt8Tensor.from_quantized(
            torch.empty((flat_dim, rank), device="cuda", dtype=torch.int8),
            torch.empty((flat_dim,), device="cuda", dtype=torch.float32),
            group_size=16,
            logical_dtype=torch.bfloat16,
        )
        fo = hc_prepare(
            fx,
            fwd,
            fwu,
            residual=fres,
            residual_scale=frscale,
            residual_scale_mode="hc_sigmoid",
            norm=Norm.rms(fnw, eps=1e-6),
        )
        assert fo.shape == (4, hidden_dim)


@pytest.mark.parametrize("device", _DEVICES)
def test_hc_prepare_fused_prologue_strided_residual(device: str) -> None:
    """Verify non-contiguous outer-dim residual (with and without RMSNorm) matches reference."""
    torch.manual_seed(4310)
    num_streams, hidden_dim, rank = 4, 256, 64
    dtype = torch.bfloat16
    rtol, atol = _int8_tolerance(dtype)
    wd, wu, _, _, wi, _ = _make_convrot_int8_hc_weights(
        num_streams, hidden_dim, rank, device=device, dtype=dtype, group_sizes=(64, 64)
    )
    nw = 1.0 + 0.1 * torch.randn(hidden_dim, device=device, dtype=dtype)
    x_stream = torch.randn(2, 3, num_streams, hidden_dim, device=device, dtype=dtype) * 0.5
    backing_gpu = torch.randn(2, 6, num_streams, hidden_dim, device=device, dtype=dtype) * 0.5
    backing_ref = backing_gpu.clone()
    res_gpu = backing_gpu[:, ::2]
    res_ref = backing_ref[:, ::2]

    with torch.inference_mode():
        o1, i1 = hc_prepare(x_stream, wd, wu, inject_weight=wi, residual=res_gpu)
        r1, ri1 = hc_prepare_reference(x_stream, wd, wu, inject_weight=wi, residual=res_ref)
        torch.testing.assert_close(o1, r1, rtol=rtol, atol=atol)
        torch.testing.assert_close(i1, ri1, rtol=rtol, atol=atol)
        torch.testing.assert_close(backing_gpu, backing_ref, rtol=1e-2, atol=1e-2)

        o2, i2 = hc_prepare(
            x_stream, wd, wu, inject_weight=wi, residual=res_gpu, norm=Norm.rms(nw, eps=1e-6)
        )
        r2, ri2 = hc_prepare_reference(
            x_stream, wd, wu, inject_weight=wi, residual=res_ref, norm=Norm.rms(nw, eps=1e-6)
        )
        torch.testing.assert_close(o2, r2, rtol=rtol, atol=atol)
        torch.testing.assert_close(i2, ri2, rtol=rtol, atol=atol)
        torch.testing.assert_close(backing_gpu, backing_ref, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(o2, r2, rtol=rtol, atol=atol)
        torch.testing.assert_close(i2, ri2, rtol=rtol, atol=atol)
        torch.testing.assert_close(backing_gpu, backing_ref, rtol=1e-2, atol=1e-2)


def test_hc_prepare_down_scale_validation_and_autograd() -> None:
    """Validate down_scale type/finiteness checks (before mutation) and CPU/GPU autograd."""
    cx = torch.randn(2, 4, 32, dtype=torch.bfloat16)
    cwd = torch.randn(16, 128, dtype=torch.bfloat16)
    cwu = torch.randn(128, 16, dtype=torch.bfloat16)
    for bad in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match="down_scale must be a finite float"):
            hc_prepare(cx, cwd, cwu, down_scale=bad)
    with pytest.raises(TypeError, match="down_scale"):
        hc_prepare(cx, cwd, cwu, down_scale=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="down_scale"):
        hc_prepare(cx, cwd, cwu, down_scale=torch.tensor(0.25))  # type: ignore[arg-type]

    # Meta tracing preserves shape with custom down_scale.
    mx = torch.empty((2, 4, 64), dtype=torch.bfloat16, device="meta")
    mwd = torch.empty((32, 256), dtype=torch.bfloat16, device="meta")
    mwu = torch.empty((256, 32), dtype=torch.bfloat16, device="meta")
    mo = hc_prepare(mx, mwd, mwu, down_scale=0.25)
    assert mo.shape == (2, 64)

    if not torch.cuda.is_available():
        return
    dev = torch.device("cuda:0")
    res = torch.randn(2, 4, 64, device=dev, dtype=torch.bfloat16)
    res_snap = res.clone()
    bx = torch.randn(2, 64, device=dev, dtype=torch.bfloat16)
    rs = torch.randn(2, 4, device=dev, dtype=torch.bfloat16)
    wd = torch.randn(32, 256, device=dev, dtype=torch.bfloat16)
    wu = torch.randn(256, 32, device=dev, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="down_scale must be a finite float"):
        hc_prepare(bx, wd, wu, down_scale=math.nan, residual=res, residual_scale=rs)
    assert torch.equal(res, res_snap)

    # Autograd parity with down_scale=0.25.
    torch.manual_seed(4401)
    xg = torch.randn(3, 4, 64, device=dev, dtype=torch.float32, requires_grad=True)
    wdg = torch.randn(32, 256, device=dev, dtype=torch.float32, requires_grad=True)
    wug = torch.randn(256, 32, device=dev, dtype=torch.float32, requires_grad=True)
    dbg = torch.randn(32, device=dev, dtype=torch.float32, requires_grad=True)
    xr = xg.detach().clone().requires_grad_(True)
    wdr = wdg.detach().clone().requires_grad_(True)
    wur = wug.detach().clone().requires_grad_(True)
    dbr = dbg.detach().clone().requires_grad_(True)
    og = hc_prepare(xg, wdg, wug, down_bias=dbg, down_scale=0.25)
    orr = hc_prepare_reference(xr, wdr, wur, down_bias=dbr, down_scale=0.25)
    torch.testing.assert_close(og, orr, rtol=1e-5, atol=1e-5)
    og.sum().backward()
    orr.sum().backward()
    assert xg.grad is not None
    assert xr.grad is not None
    assert wdg.grad is not None
    assert wdr.grad is not None
    assert dbg.grad is not None
    assert dbr.grad is not None
    torch.testing.assert_close(xg.grad, xr.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(wdg.grad, wdr.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(dbg.grad, dbr.grad, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    ("dtype", "rows", "down_scale"),
    [
        pytest.param(torch.bfloat16, 1, 0.25, id="bf16-m1-quarter"),
        pytest.param(torch.float16, 1, 0.0, id="fp16-m1-zero"),
        pytest.param(torch.bfloat16, 4, 0.25, id="bf16-tc-quarter"),
        pytest.param(torch.float16, 4, -0.5, id="fp16-tc-neg"),
        pytest.param(torch.bfloat16, 512, 0.0, id="bf16-prefill-zero"),
        pytest.param(torch.float16, 512, 0.25, id="fp16-prefill-quarter"),
        pytest.param(torch.bfloat16, 1, -0.5, id="bf16-m1-neg"),
    ],
)
def test_hc_prepare_dense_down_scale_parity_and_kernel_routes(
    device: str,
    dtype: torch.dtype,
    rows: int,
    down_scale: float,
) -> None:
    """Verify dense M=1, TC, and BLAS prefill paths scale down_proj before bias/SiLU, not inject."""
    torch.manual_seed(4410 + rows)
    num_streams, hidden_dim, rank = 4, 256, 64
    flat_dim = num_streams * hidden_dim
    x = torch.randn(rows, num_streams, hidden_dim, device=device, dtype=dtype) * 0.5
    wd = torch.randn(rank, flat_dim, device=device, dtype=dtype) * 0.2
    wu = torch.randn(flat_dim, rank, device=device, dtype=dtype) * 0.2
    db = torch.randn(rank, device=device, dtype=dtype) * 0.3
    ub = torch.randn(flat_dim, device=device, dtype=dtype) * 0.1
    wi = torch.randn(num_streams, flat_dim, device=device, dtype=dtype) * 0.2
    ib = torch.randn(num_streams, device=device, dtype=dtype) * 0.1
    rtol, atol = standard_dtype_tolerance(dtype)

    with torch.inference_mode():
        (out, inj), launches = _record_triton_launches(
            lambda: hc_prepare(
                x,
                wd,
                wu,
                down_bias=db,
                up_bias=ub,
                inject_weight=wi,
                inject_bias=ib,
                down_scale=down_scale,
            )
        )
        ref_out, ref_inj = hc_prepare_reference(
            x,
            wd,
            wu,
            down_bias=db,
            up_bias=ub,
            inject_weight=wi,
            inject_bias=ib,
            down_scale=down_scale,
        )
        _, inj_unscaled = hc_prepare(
            x,
            wd,
            wu,
            down_bias=db,
            up_bias=ub,
            inject_weight=wi,
            inject_bias=ib,
            down_scale=1.0,
        )
    torch.testing.assert_close(out, ref_out, rtol=rtol, atol=atol)
    torch.testing.assert_close(inj, ref_inj, rtol=rtol, atol=atol)
    # inject_logits must never be affected by down_scale.
    assert torch.equal(inj, inj_unscaled)
    if rows == 1:
        assert launches == ["hc_down_m1_kernel", "hc_up_mix_m1_kernel"]
    elif rows == 4:
        assert launches == [
            "hc_down_tc_kernel",
            "hc_up_mix_packed_tc_kernel",
        ]
    else:
        assert launches == ["hc_gate_mix_kernel"]


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    ("dtype", "rows", "with_prologue"),
    [
        pytest.param(torch.bfloat16, 1, False, id="bf16-m1-plain"),
        pytest.param(torch.float16, 1, True, id="fp16-m1-prologue"),
        pytest.param(torch.bfloat16, 4, True, id="bf16-tc-prologue"),
        pytest.param(torch.float16, 4, False, id="fp16-tc-plain"),
        pytest.param(torch.bfloat16, 256, False, id="bf16-prefill-plain"),
        pytest.param(torch.float16, 256, True, id="fp16-prefill-prologue"),
    ],
)
def test_hc_prepare_convrot_int8_down_scale_parity_and_prologue(
    device: str,
    dtype: torch.dtype,
    rows: int,
    with_prologue: bool,
) -> None:
    """Verify ConvRot INT8 M=1, TC, prefill, and prologue paths match reference with down_scale."""
    torch.manual_seed(4420 + rows + (100 if with_prologue else 0))
    num_streams, hidden_dim, rank = 4, 256, 64
    rtol, atol = _int8_tolerance(dtype)
    wd, wu, db, ub, wi, ib = _make_convrot_int8_hc_weights(
        num_streams, hidden_dim, rank, device=device, dtype=dtype, group_sizes=(64, 64)
    )
    down_scale = 1.0 / float(num_streams)

    with torch.inference_mode():
        if with_prologue:
            nw = 1.0 + 0.1 * torch.randn(num_streams, hidden_dim, device=device, dtype=dtype)
            branch_x = torch.randn(rows, hidden_dim, device=device, dtype=dtype) * 0.5
            res_scale = torch.randn(rows, num_streams, device=device, dtype=dtype) * 0.5
            res_gpu = torch.randn(rows, num_streams, hidden_dim, device=device, dtype=dtype) * 0.5
            res_ref = res_gpu.clone()
            res_unscaled = res_gpu.clone()
            (out, inj), launches = _record_triton_launches(
                lambda: hc_prepare(
                    branch_x,
                    wd,
                    wu,
                    down_bias=db,
                    up_bias=ub,
                    inject_weight=wi,
                    inject_bias=ib,
                    down_scale=down_scale,
                    residual=res_gpu,
                    residual_scale=res_scale,
                    residual_scale_mode="hc_sigmoid",
                    norm=Norm.rms(nw, eps=1e-6, weight_offset=1.0),
                )
            )
            ref_out, ref_inj = hc_prepare_reference(
                branch_x,
                wd,
                wu,
                down_bias=db,
                up_bias=ub,
                inject_weight=wi,
                inject_bias=ib,
                down_scale=down_scale,
                residual=res_ref,
                residual_scale=res_scale,
                residual_scale_mode="hc_sigmoid",
                norm=Norm.rms(nw, eps=1e-6, weight_offset=1.0),
            )
            _, inj_unscaled = hc_prepare(
                branch_x,
                wd,
                wu,
                down_bias=db,
                up_bias=ub,
                inject_weight=wi,
                inject_bias=ib,
                down_scale=1.0,
                residual=res_unscaled,
                residual_scale=res_scale,
                residual_scale_mode="hc_sigmoid",
                norm=Norm.rms(nw, eps=1e-6, weight_offset=1.0),
            )
            torch.testing.assert_close(res_gpu, res_ref, rtol=1e-2, atol=1e-2)
        else:
            x_in = torch.randn(rows, num_streams, hidden_dim, device=device, dtype=dtype) * 0.5
            (out, inj), launches = _record_triton_launches(
                lambda: hc_prepare(
                    x_in,
                    wd,
                    wu,
                    down_bias=db,
                    up_bias=ub,
                    inject_weight=wi,
                    inject_bias=ib,
                    down_scale=down_scale,
                )
            )
            ref_out, ref_inj = hc_prepare_reference(
                x_in,
                wd,
                wu,
                down_bias=db,
                up_bias=ub,
                inject_weight=wi,
                inject_bias=ib,
                down_scale=down_scale,
            )
            _, inj_unscaled = hc_prepare(
                x_in,
                wd,
                wu,
                down_bias=db,
                up_bias=ub,
                inject_weight=wi,
                inject_bias=ib,
                down_scale=1.0,
            )

    torch.testing.assert_close(out, ref_out, rtol=rtol, atol=atol)
    torch.testing.assert_close(inj, ref_inj, rtol=rtol, atol=atol)
    assert torch.equal(inj, inj_unscaled)
    if rows <= 4:
        assert "hc_reduce_rot_quant_kernel" in launches or "hc_down_int8_m1_amd_kernel" in launches
        if rows == 1 and not with_prologue:
            assert (
                "hc_down_int8_m1_nvidia_kernel" in launches
                or "hc_down_int8_m1_amd_kernel" in launches
            )


@pytest.mark.parametrize("device", _DEVICES)
def test_hc_prepare_down_scale_dynamic_compile(device: str) -> None:
    """Verify fullgraph=True, dynamic=True compiles down_scale in 1 frame across dynamic rows."""
    torch.manual_seed(4430)
    num_streams, hidden_dim, rank = 4, 256, 64
    flat_dim = num_streams * hidden_dim
    wd = torch.randn(rank, flat_dim, device=device, dtype=torch.bfloat16) * 0.2
    wu = torch.randn(flat_dim, rank, device=device, dtype=torch.bfloat16) * 0.2
    db = torch.randn(rank, device=device, dtype=torch.bfloat16) * 0.2

    # 1. Constant config down_scale (e.g. 1/num_streams) compiles in 1 frame across dynamic rows.
    torch.compiler.reset()
    counter = CompileCounterWithBackend("inductor")

    def run_const(inp: torch.Tensor) -> torch.Tensor:
        return hc_prepare(inp, wd, wu, down_bias=db, down_scale=0.25)

    compiled_const = torch.compile(run_const, fullgraph=True, dynamic=True, backend=counter)
    with torch.inference_mode():
        for rows in (3, 4, 19, 48):
            x = (
                torch.randn(rows, num_streams, hidden_dim, device=device, dtype=torch.bfloat16)
                * 0.5
            )
            got = compiled_const(x)
            ref = hc_prepare_reference(x, wd, wu, down_bias=db, down_scale=0.25)
            torch.testing.assert_close(got, ref, rtol=1e-2, atol=1e-2)
    assert counter.frame_count == 1

    # 2. Varying runtime float argument traces fullgraph cleanly and still rejects NaN/inf.
    torch.compiler.reset()

    def run_var(inp: torch.Tensor, scale: float) -> torch.Tensor:
        return hc_prepare(inp, wd, wu, down_bias=db, down_scale=scale)

    compiled_var = torch.compile(run_var, backend="eager", fullgraph=True, dynamic=True)
    x4 = torch.randn(4, num_streams, hidden_dim, device=device, dtype=torch.bfloat16) * 0.5
    with torch.inference_mode():
        for sc in (0.5, 0.25, 0.125):
            got = compiled_var(x4, sc)
            ref = hc_prepare_reference(x4, wd, wu, down_bias=db, down_scale=sc)
            torch.testing.assert_close(got, ref, rtol=1e-2, atol=1e-2)
        for bad in (math.nan, math.inf, -math.inf):
            with pytest.raises((ValueError, RuntimeError)):
                compiled_var(x4, bad)

    # 3. Compiled BF16 prefill with omitted down_scale=None stays on fused F.linear (no FP32 scale).
    torch.compiler.reset()
    captured: list[torch.fx.GraphModule] = []

    def _capture(gm: torch.fx.GraphModule, _inputs: list[object]) -> object:
        captured.append(gm)
        return gm.forward

    compiled_prefill = torch.compile(
        lambda inp: hc_prepare(inp, wd, wu, down_bias=db),
        fullgraph=True,
        dynamic=False,
        backend=_capture,
    )
    with torch.inference_mode():
        x256 = torch.randn(256, num_streams, hidden_dim, device=device, dtype=torch.bfloat16) * 0.5
        got256 = compiled_prefill(x256)
        ref256 = hc_prepare_reference(x256, wd, wu, down_bias=db)
        torch.testing.assert_close(got256, ref256, rtol=1e-2, atol=1e-2)
    assert len(captured) == 1
    assert not any(
        node.op == "call_function" and node.target is torch.mm for node in captured[0].graph.nodes
    )


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_hc_prepare_tc_graph_workspace_replays(
    device: str,
    dtype: torch.dtype,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify fused BF16 & FP16 TC hc_prepare uses GraphWorkspace with zero memsets."""
    torch.manual_seed(4500)
    rows, num_streams, hidden_dim, rank = 6, 4, 2048, 256
    flat_dim = num_streams * hidden_dim
    x_buf = torch.randn(rows, num_streams, hidden_dim, device=device, dtype=dtype) * 0.5
    wd = torch.randn(rank, flat_dim, device=device, dtype=dtype) * 0.02
    wu = torch.randn(flat_dim, rank, device=device, dtype=dtype) * 0.02
    wi = torch.randn(num_streams, flat_dim, device=device, dtype=dtype) * 0.02
    db = torch.randn(rank, device=device, dtype=dtype) * 0.1
    ub = torch.randn(flat_dim, device=device, dtype=dtype) * 0.1
    ib = torch.randn(num_streams, device=device, dtype=dtype) * 0.1
    down_scale = 0.25

    with torch.inference_mode():
        _ = hc_prepare(
            x_buf,
            wd,
            wu,
            down_bias=db,
            up_bias=ub,
            inject_weight=wi,
            inject_bias=ib,
            down_scale=down_scale,
        )
    torch.cuda.synchronize()

    workspace = GraphWorkspace(device)
    graph = torch.cuda.CUDAGraph()
    zeros_calls = 0
    real_zeros = torch.zeros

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
            outs = [
                hc_prepare(
                    x_buf,
                    wd,
                    wu,
                    down_bias=db,
                    up_bias=ub,
                    inject_weight=wi,
                    inject_bias=ib,
                    down_scale=down_scale,
                )
                for _ in range(5)
            ]
    finally:
        monkeypatch.undo()
    torch.cuda.synchronize()

    assert zeros_calls == 0
    assert launched == ["hc_down_tc_kernel", "hc_up_mix_packed_tc_kernel"] * 5

    rtol, atol = standard_dtype_tolerance(dtype)
    with torch.inference_mode():
        for step in range(10):
            torch.manual_seed(4600 + step)
            x_step = torch.randn(rows, num_streams, hidden_dim, device=device, dtype=dtype) * 0.5
            x_buf.copy_(x_step)
            graph.replay()
            torch.cuda.synchronize()
            ref_out, ref_inj = hc_prepare_reference(
                x_step,
                wd,
                wu,
                down_bias=db,
                up_bias=ub,
                inject_weight=wi,
                inject_bias=ib,
                down_scale=down_scale,
            )
            for out, inj in outs:
                torch.testing.assert_close(out, ref_out, rtol=rtol, atol=atol)
                torch.testing.assert_close(inj, ref_inj, rtol=rtol, atol=atol)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize(
    ("rows", "num_streams", "hidden_dim", "rank"),
    [
        # flat_dim=64 == block_k=64 -> planner selects split_k=1 (direct register store).
        pytest.param(4, 2, 32, 16, id="splitk1-direct"),
        # rank=20 is not a multiple of block_n=16 -> tile 1 shares rank [16..19] and inj [20..23].
        pytest.param(6, 4, 256, 20, id="unaligned-rank-shared-tile"),
    ],
)
@pytest.mark.parametrize("activation", ["silu", None], ids=["silu", "no-act"])
def test_hc_prepare_tc_splitk1_and_unaligned_rank_inject(
    device: str,
    dtype: torch.dtype,
    rows: int,
    num_streams: int,
    hidden_dim: int,
    rank: int,
    activation: str | None,
) -> None:
    """Verify fused BF16 & FP16 TC split_k=1 register epilogue and mixed rank/inject N-tiles."""
    torch.manual_seed(4700 + rank + (1 if activation == "silu" else 0))
    flat_dim = num_streams * hidden_dim
    x = torch.randn(rows, num_streams, hidden_dim, device=device, dtype=dtype) * 0.5
    wd = torch.randn(rank, flat_dim, device=device, dtype=dtype) * 0.1
    wu = torch.randn(flat_dim, rank, device=device, dtype=dtype) * 0.1
    wi = torch.randn(num_streams, flat_dim, device=device, dtype=dtype) * 0.1
    db = torch.randn(rank, device=device, dtype=dtype) * 0.1
    ub = torch.randn(flat_dim, device=device, dtype=dtype) * 0.1
    ib = torch.randn(num_streams, device=device, dtype=dtype) * 0.1
    down_scale = 0.25

    with torch.inference_mode():
        (out, inj), launches = _record_triton_launches(
            lambda: hc_prepare(
                x,
                wd,
                wu,
                down_bias=db,
                up_bias=ub,
                inject_weight=wi,
                inject_bias=ib,
                activation=activation,  # type: ignore[arg-type]
                down_scale=down_scale,
            )
        )
        ref_out, ref_inj = hc_prepare_reference(
            x,
            wd,
            wu,
            down_bias=db,
            up_bias=ub,
            inject_weight=wi,
            inject_bias=ib,
            activation=activation,  # type: ignore[arg-type]
            down_scale=down_scale,
        )
        _, inj_unscaled = hc_prepare(
            x,
            wd,
            wu,
            down_bias=db,
            up_bias=ub,
            inject_weight=wi,
            inject_bias=ib,
            activation=None,
            down_scale=1.0,
        )

    assert launches == ["hc_down_tc_kernel", "hc_up_mix_packed_tc_kernel"]
    rtol, atol = standard_dtype_tolerance(dtype)
    torch.testing.assert_close(out, ref_out, rtol=rtol, atol=atol)
    torch.testing.assert_close(inj, ref_inj, rtol=rtol, atol=atol)
    assert torch.equal(inj, inj_unscaled)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize(
    ("rows", "num_streams", "hidden_dim", "rank"),
    [
        pytest.param(6, 4, 256, 64, id="splitk-gt1"),
        pytest.param(4, 2, 32, 16, id="splitk1"),
    ],
)
def test_hc_prepare_custom_op_aot_and_opcheck(
    device: str,
    dtype: torch.dtype,
    rows: int,
    num_streams: int,
    hidden_dim: int,
    rank: int,
) -> None:
    """Verify piper_kernels::hc_prepare emits 1 non-mutating AOT node, 2 kernels, and opcheck."""
    torch.manual_seed(4800 + rank)
    flat_dim = num_streams * hidden_dim
    x = torch.randn(rows, num_streams, hidden_dim, device=device, dtype=dtype) * 0.5
    wd = torch.randn(rank, flat_dim, device=device, dtype=dtype) * 0.05
    wu = torch.randn(flat_dim, rank, device=device, dtype=dtype) * 0.05
    wi = torch.randn(num_streams, flat_dim, device=device, dtype=dtype) * 0.05
    db = torch.randn(rank, device=device, dtype=dtype) * 0.05

    captured_fw: list[torch.fx.GraphModule] = []

    def _capture_fw(gm: torch.fx.GraphModule, _example_inputs: list[object]) -> object:
        captured_fw.append(gm)
        return gm.forward

    torch.compiler.reset()
    compiled = torch.compile(
        hc_prepare,
        fullgraph=True,
        backend=aot_autograd(fw_compiler=_capture_fw),
    )
    with torch.inference_mode():
        got, launches = _record_triton_launches(lambda: compiled(x, wd, wu))
        ref = hc_prepare_reference(x, wd, wu)

    assert isinstance(got, torch.Tensor)
    assert isinstance(ref, torch.Tensor)
    rtol, atol = standard_dtype_tolerance(dtype)
    torch.testing.assert_close(got, ref, rtol=rtol, atol=atol)
    assert launches == ["hc_down_tc_kernel", "hc_up_mix_packed_tc_kernel"]
    assert len(captured_fw) == 1

    op_nodes = [
        node
        for node in captured_fw[0].graph.nodes
        if node.op == "call_function" and node.target is torch.ops.piper_kernels.hc_prepare.default
    ]
    assert len(op_nodes) == 1
    assert not any(
        node.op == "call_function" and node.target is torch.ops.aten.zeros.default
        for node in captured_fw[0].graph.nodes
    )
    output_node = next(n for n in captured_fw[0].graph.nodes if n.op == "output")
    output_args = output_node.args[0]
    assert isinstance(output_args, tuple)
    assert len(output_args) == 1

    # Verify schema, autograd registration, fake impl, aliasing, and dynamic dispatch via opcheck.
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
    num_streams, hidden_dim, rank = 4, 64, 16
    flat_dim = num_streams * hidden_dim

    # Direct CPU call rejects with ValueError; reverse-mode AD rejects with RuntimeError first.
    cx = torch.randn(2, num_streams, hidden_dim, dtype=torch.float32)
    cwd = torch.randn(rank, flat_dim, dtype=torch.float32)
    cwu = torch.randn(flat_dim, rank, dtype=torch.float32)
    with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
        op(cx, cwd, cwu)
    with pytest.raises(RuntimeError, match="inference-only"):
        op(cx.detach().requires_grad_(True), cwd, cwu)

    # Meta tracing works for valid inputs and rejects reverse & forward AD (including no_grad).
    mx = torch.empty((2, num_streams, hidden_dim), device="meta", dtype=torch.bfloat16)
    mwd = torch.empty((rank, flat_dim), device="meta", dtype=torch.bfloat16)
    mwu = torch.empty((flat_dim, rank), device="meta", dtype=torch.bfloat16)
    mb, mi = op(mx, mwd, mwu)
    assert mb.shape == (2, hidden_dim)
    assert mi.shape == (0,)
    with pytest.raises(RuntimeError, match="inference-only"):
        op(mx.detach().requires_grad_(True), mwd, mwu)
    with forward_ad.dual_level():
        dual_mx = forward_ad.make_dual(mx, torch.empty_like(mx))
        with pytest.raises(RuntimeError, match="inference-only"):
            op(dual_mx, mwd, mwu)
        with torch.no_grad(), pytest.raises(RuntimeError, match="inference-only"):
            op(dual_mx, mwd, mwu)

    # FakeTensorMode rejects CPU, autograd, and invalid metadata.
    with FakeTensorMode():
        fx_cpu = torch.empty((2, num_streams, hidden_dim), dtype=torch.bfloat16)
        fwd_cpu = torch.empty((rank, flat_dim), dtype=torch.bfloat16)
        fwu_cpu = torch.empty((flat_dim, rank), dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
            op(fx_cpu, fwd_cpu, fwu_cpu)

        fx_gpu = torch.empty((2, num_streams, hidden_dim), device="cuda", dtype=torch.bfloat16)
        fwd_gpu = torch.empty((rank, flat_dim), device="cuda", dtype=torch.bfloat16)
        fwu_gpu = torch.empty((flat_dim, rank), device="cuda", dtype=torch.bfloat16)
        with pytest.raises(RuntimeError, match="inference-only"):
            op(fx_gpu.detach().requires_grad_(True), fwd_gpu, fwu_gpu)
        with forward_ad.dual_level():
            dual_fg = forward_ad.make_dual(fx_gpu, torch.empty_like(fx_gpu))
            with torch.no_grad(), pytest.raises(RuntimeError, match="inference-only"):
                op(dual_fg, fwd_gpu, fwu_gpu)
        with pytest.raises(ValueError, match="activation"):
            op(fx_gpu, fwd_gpu, fwu_gpu, None, None, None, None, "gelu", None)
        with pytest.raises(ValueError, match="down_scale"):
            op(fx_gpu, fwd_gpu, fwu_gpu, None, None, None, None, "silu", math.nan)
        with pytest.raises(ValueError, match="inject_bias requires inject_weight"):
            op(
                fx_gpu,
                fwd_gpu,
                fwu_gpu,
                None,
                None,
                None,
                torch.empty((num_streams,), device="cuda", dtype=torch.bfloat16),
            )


def test_hc_prepare_forward_ad_preserves_jvp_and_direct_gpu_empty() -> None:
    """Verify public hc_prepare preserves forward-mode AD JVP and direct GPU empty/AD checks."""
    num_streams, hidden_dim, rank = 4, 64, 16
    flat_dim = num_streams * hidden_dim

    mx = torch.empty((2, num_streams, hidden_dim), device="meta", dtype=torch.bfloat16)
    mwd = torch.empty((rank, flat_dim), device="meta", dtype=torch.bfloat16)
    mwu = torch.empty((flat_dim, rank), device="meta", dtype=torch.bfloat16)
    with forward_ad.dual_level():
        dual_mx = forward_ad.make_dual(mx, torch.empty_like(mx))
        meta_out = hc_prepare(dual_mx, mwd, mwu)
        assert isinstance(meta_out, torch.Tensor)
        assert forward_ad.unpack_dual(meta_out).tangent is not None

    if not torch.cuda.is_available():
        return

    torch.manual_seed(4850)
    gx = torch.randn(4, num_streams, hidden_dim, device="cuda", dtype=torch.float32) * 0.5
    gt = torch.randn_like(gx)
    gwd = torch.randn(rank, flat_dim, device="cuda", dtype=torch.float32) * 0.1
    gwu = torch.randn(flat_dim, rank, device="cuda", dtype=torch.float32) * 0.1
    with forward_ad.dual_level():
        dual_gx = forward_ad.make_dual(gx, gt)
        got = hc_prepare(dual_gx, gwd, gwu)
        ref = hc_prepare_reference(dual_gx, gwd, gwu)
        assert isinstance(got, torch.Tensor)
        assert isinstance(ref, torch.Tensor)
        got_p, got_t = forward_ad.unpack_dual(got)
        ref_p, ref_t = forward_ad.unpack_dual(ref)
        assert got_t is not None
        assert ref_t is not None
        torch.testing.assert_close(got_p, ref_p, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(got_t, ref_t, rtol=1e-4, atol=1e-4)

    op = torch.ops.piper_kernels.hc_prepare.default
    ex = torch.empty((0, num_streams, hidden_dim), device="cuda", dtype=torch.bfloat16)
    ewd = torch.randn(rank, flat_dim, device="cuda", dtype=torch.bfloat16)
    ewu = torch.randn(flat_dim, rank, device="cuda", dtype=torch.bfloat16)
    with torch.inference_mode():
        eb, ei = op(ex, ewd, ewu)
        assert eb.shape == (0, hidden_dim)
        assert ei.shape == (0,)
    with pytest.raises(RuntimeError, match="inference-only"):
        op(gx.to(torch.bfloat16).requires_grad_(True), ewd, ewu)
