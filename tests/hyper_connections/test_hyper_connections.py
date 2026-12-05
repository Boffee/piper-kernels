"""Contract, numerical, strided, compiler, and zero-spill tests for Hyper-Connections ops."""

from __future__ import annotations

import math
import re
import sys
from collections.abc import Callable

import pytest
import torch
import triton
from _nvidia_resources import compile_with_spill_stores
from torch._dynamo.testing import CompileCounterWithBackend
from torch._subclasses.fake_tensor import FakeTensorMode
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from piper_kernels.ops import hc_gate_mix, mhc_combine, mhc_prepare
from piper_kernels.ops._hyper_connections import triton as hc_triton
from piper_kernels.ops._hyper_connections.reference import (
    hc_gate_mix_reference,
    mhc_combine_reference,
    mhc_prepare_reference,
)

hc_gate_mix_kernel = hc_triton.hc_gate_mix_kernel
mhc_rms_proj_kernel = hc_triton.mhc_rms_proj_kernel
mhc_sinkhorn_kernel = hc_triton.mhc_sinkhorn_kernel
mhc_gather_kernel = hc_triton.mhc_gather_kernel
mhc_combine_kernel = hc_triton.mhc_combine_kernel

_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm")
_multi_gpu = pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires >= 2 GPUs")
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


def _assert_zero_spills(
    source: ASTSource,
    target: GPUTarget,
    *,
    num_warps: int,
    num_stages: int | None = None,
) -> None:
    opts: dict[str, object] = {"num_warps": num_warps}
    if num_stages is not None:
        opts["num_stages"] = num_stages
    if target.backend == "hip":
        compiled = triton.compile(source, target=target, options=opts)
        assert compiled.asm["hsaco"]
        amdgcn = compiled.asm["amdgcn"]
        vgpr_spills = re.search(r"\.vgpr_spill_count:\s*(\d+)", amdgcn)
        priv_size = re.search(r"\.private_segment_fixed_size:\s*(\d+)", amdgcn)
        assert vgpr_spills is not None
        assert int(vgpr_spills.group(1)) == 0
        assert priv_size is not None
        assert int(priv_size.group(1)) == 0
        return
    compiled, spills = compile_with_spill_stores(source, target=target, options=opts)
    assert compiled.asm["ptx"]
    assert spills == 0


def _record_triton_launches[T](fn: Callable[[], T]) -> tuple[T, list[str]]:
    launched: list[str] = []

    def _on_launch(metadata: object) -> None:
        get_fn = getattr(metadata, "get", None)
        data = get_fn() if callable(get_fn) else None
        if isinstance(data, dict) and "name" in data:
            launched.append(str(data["name"]))

    triton.knobs.runtime.launch_enter_hook.add(_on_launch)
    try:
        result = fn()
    finally:
        triton.knobs.runtime.launch_enter_hook.remove(_on_launch)
    return result, launched


# ---------------------------------------------------------------------------
# Offline zero-spill compilation tests (SM80, SM120, RDNA4 gfx1201)
# ---------------------------------------------------------------------------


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
        *[GPUTarget("cuda", arch, 32) for arch in (80, 120)],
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
    ptr_ty = "*bf16"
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
    _assert_zero_spills(source, target, num_warps=num_warps)


@pytest.mark.parametrize(
    ("x_ty", "w_ty", "use_ieee_dot", "split_fp32_w", "block_n"),
    [
        pytest.param("*bf16", "*fp32", False, True, 32, id="bf16-fp32w-n32"),
        pytest.param("*fp16", "*fp32", False, True, 32, id="fp16-fp32w-n32"),
        pytest.param("*bf16", "*bf16", False, False, 32, id="bf16-bf16w-n32"),
        pytest.param("*bf16", "*fp32", False, True, 64, id="bf16-fp32w-n64"),
        pytest.param("*fp16", "*fp32", False, True, 64, id="fp16-fp32w-n64"),
        pytest.param("*bf16", "*bf16", False, False, 64, id="bf16-bf16w-n64"),
        pytest.param("*fp32", "*fp32", True, False, 32, id="fp32-ieee-n32"),
        pytest.param("*fp32", "*fp32", True, False, 64, id="fp32-ieee-n64"),
    ],
)
@pytest.mark.parametrize(
    "target",
    [
        *[GPUTarget("cuda", arch, 32) for arch in (80, 120)],
        pytest.param(GPUTarget("hip", "gfx1201", 32), marks=_HIP),
    ],
    ids=lambda t: f"{t.backend}-{t.arch}",
)
def test_mhc_rms_proj_kernel_compiles_zero_spills(
    target: GPUTarget,
    x_ty: str,
    w_ty: str,
    use_ieee_dot: bool,
    split_fp32_w: bool,
    block_n: int,
) -> None:
    block_m, block_k, num_warps, num_stages = hc_triton._select_rms_proj_schedule(
        use_ieee_dot=use_ieee_dot,
        split_fp32_w=split_fp32_w,
        block_n=block_n,
        is_hip=target.backend == "hip",
    )
    sig: dict[str, str] = {
        "x_ptr": x_ty,
        "w_ptr": w_ty,
        "phi_ptr": "*fp32",
        "total_rows": "i64",
        "out_dim": "i32",
        "flat_dim": "i32",
        "sx_row": "i64",
        "sw_out": "i64",
        "norm_eps": "fp32",
    }
    constexprs: dict[str, object] = {
        "use_ieee_dot": use_ieee_dot,
        "split_fp32_w": split_fp32_w,
        "block_m": block_m,
        "block_n": block_n,
        "block_k": block_k,
    }
    source = ASTSource(mhc_rms_proj_kernel, sig, constexprs=constexprs)
    _assert_zero_spills(source, target, num_warps=num_warps, num_stages=num_stages)


@pytest.mark.parametrize(
    ("block_s", "block_g", "has_bias"),
    [
        pytest.param(64, 2, False, id="g2-no-bias"),
        pytest.param(64, 4, True, id="g4-bias"),
        pytest.param(16, 8, True, id="g8-bias"),
    ],
)
@pytest.mark.parametrize(
    "target",
    [
        *[GPUTarget("cuda", arch, 32) for arch in (80, 120)],
        pytest.param(GPUTarget("hip", "gfx1201", 32), marks=_HIP),
    ],
    ids=lambda t: f"{t.backend}-{t.arch}",
)
def test_mhc_sinkhorn_kernel_compiles_zero_spills(
    target: GPUTarget,
    block_s: int,
    block_g: int,
    has_bias: bool,
) -> None:
    sig: dict[str, str] = {
        "phi_ptr": "*fp32",
        "h_pre_ptr": "*fp32",
        "h_post_ptr": "*fp32",
        "h_res_ptr": "*fp32",
        "total_rows": "i64",
        "num_streams": "i32",
        "sinkhorn_eps": "fp32",
        "post_scale": "fp32",
        "sinkhorn_iters": "i32",
    }
    constexprs: dict[str, object] = {
        "has_bias": has_bias,
        "block_s": block_s,
        "block_g": block_g,
    }
    if has_bias:
        sig["bias_ptr"] = "*fp32"
    else:
        constexprs["bias_ptr"] = None
    source = ASTSource(mhc_sinkhorn_kernel, sig, constexprs=constexprs)
    _assert_zero_spills(source, target, num_warps=4)


@pytest.mark.parametrize(
    ("block_g", "block_h", "num_warps"),
    [
        pytest.param(2, 512, 4, id="g2-h512"),
        pytest.param(4, 128, 2, id="g4-h128"),
        pytest.param(4, 512, 4, id="g4-h512"),
        pytest.param(8, 256, 4, id="g8-h256"),
    ],
)
@pytest.mark.parametrize(
    "target",
    [
        *[GPUTarget("cuda", arch, 32) for arch in (80, 120)],
        pytest.param(GPUTarget("hip", "gfx1201", 32), marks=_HIP),
    ],
    ids=lambda t: f"{t.backend}-{t.arch}",
)
def test_mhc_gather_and_combine_kernels_compile_zero_spills(
    target: GPUTarget,
    block_g: int,
    block_h: int,
    num_warps: int,
) -> None:
    gather_sig = {
        "x_ptr": "*bf16",
        "h_pre_ptr": "*fp32",
        "out_ptr": "*bf16",
        "total_rows": "i64",
        "hidden_dim": "i32",
        "sx_row": "i64",
        "sx_stream": "i64",
    }
    _assert_zero_spills(
        ASTSource(
            mhc_gather_kernel,
            gather_sig,
            constexprs={"num_streams": min(block_g, 6), "block_h": block_h},
        ),
        target,
        num_warps=num_warps,
    )

    combine_sig = {
        "x_ptr": "*bf16",
        "branch_ptr": "*bf16",
        "h_res_ptr": "*fp32",
        "h_post_ptr": "*fp32",
        "out_ptr": "*bf16",
        "total_rows": "i64",
        "num_streams": "i32",
        "hidden_dim": "i32",
        "sx_row": "i64",
        "sx_stream": "i64",
        "sb_row": "i64",
        "shr_row": "i64",
        "shr_i": "i64",
        "shp_row": "i64",
        "so_row": "i64",
        "so_stream": "i64",
    }
    _assert_zero_spills(
        ASTSource(
            mhc_combine_kernel,
            combine_sig,
            constexprs={"block_g": block_g, "block_h": block_h},
        ),
        target,
        num_warps=num_warps,
    )


# ---------------------------------------------------------------------------
# hc_gate_mix GPU & contract tests
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# mhc_prepare and mhc_combine GPU & contract tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("fp32_weight", [False, True], ids=["match-w", "fp32-w"])
@pytest.mark.parametrize("with_bias", [False, True], ids=["no-bias", "with-bias"])
@pytest.mark.parametrize(
    ("num_streams", "hidden_dim"),
    [
        pytest.param(1, 96, id="g1-h96"),
        pytest.param(2, 160, id="g2-h160"),
        pytest.param(4, 3072, id="g4-h3072-magi2"),
        pytest.param(6, 128, id="g6-h128"),
        pytest.param(8, 64, id="g8-h64-fallback"),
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
        assert "mhc_gather_kernel" in launches
    else:
        assert not launches

    rtol, atol = _tolerance(dtype)
    torch.testing.assert_close(branch_in, ref_in, rtol=rtol, atol=atol)
    torch.testing.assert_close(h_res, ref_res, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(h_post, ref_post, rtol=1e-3, atol=1e-3)
    # Doubly-stochastic Sinkhorn-Knopp invariant: every row and column sums to ~1.
    ones = torch.ones((batch, seq, num_streams), device=device, dtype=torch.float32)
    torch.testing.assert_close(h_res.sum(dim=-1), ones, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(h_res.sum(dim=-2), ones, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("branch_fp32", [False, True], ids=["match-branch", "fp32-branch"])
@pytest.mark.parametrize(
    ("num_streams", "hidden_dim"),
    [
        pytest.param(1, 96, id="g1-h96"),
        pytest.param(2, 160, id="g2-h160"),
        pytest.param(4, 3072, id="g4-h3072-magi2"),
        pytest.param(8, 512, id="g8-h512"),
        pytest.param(10, 128, id="g10-h128-fallback"),
    ],
)
def test_mhc_combine_matches_reference_and_inplace(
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
        y_oop, launches = _record_triton_launches(lambda: mhc_combine(x, branch, h_res, h_post))
        y_ref = mhc_combine_reference(x, branch, h_res, h_post)

        # Disjoint caller-owned out with NaN guard columns.
        backing = torch.full(
            (batch, seq, num_streams, hidden_dim + 16), float("nan"), device=device, dtype=dtype
        )
        out_view = backing[..., :hidden_dim]
        y_disjoint = mhc_combine(x, branch, h_res, h_post, out=out_view)

        # In-place zero-extra-VRAM update (out is x).
        x_inplace = x.clone()
        y_inplace = mhc_combine(x_inplace, branch, h_res, h_post, out=x_inplace)

    if num_streams <= 8:
        assert launches == ["mhc_combine_kernel"]
    else:
        assert not launches

    rtol, atol = _tolerance(dtype)
    torch.testing.assert_close(y_oop, y_ref, rtol=rtol, atol=atol)
    assert y_disjoint is out_view
    assert torch.isnan(backing[..., hidden_dim:]).all()
    assert torch.equal(y_disjoint, y_oop)
    assert y_inplace is x_inplace
    assert torch.equal(y_inplace, y_oop)


@pytest.mark.gpu
@_gpu
def test_mhc_exceeds_65535_tokens() -> None:
    """Verify mhc_prepare + in-place mhc_combine handle >65,535 tokens with int64 offsets."""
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
            lambda: mhc_combine(x_mut, branch, h_res, h_post, out=x_mut)
        )
        ref_in, ref_res, ref_post = mhc_prepare_reference(x[sample_rows], w)
        ref_comb = mhc_combine_reference(x[sample_rows], branch[sample_rows], ref_res, ref_post)

    assert prep_launches == ["mhc_rms_proj_kernel", "mhc_sinkhorn_kernel", "mhc_gather_kernel"]
    assert comb_launches == ["mhc_combine_kernel"]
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
        comb_s = mhc_combine(x_s_clone, b_s, hr_s, hp_s, out=x_s_clone)
        torch.testing.assert_close(
            comb_s, mhc_combine_reference(x_s, b_s, hr_s, hp_s), rtol=1e-2, atol=1e-2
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
        comb_2d = mhc_combine(x_2d_mut, b_1d, hr_2d, hp_2d, out=x_2d_mut)
        torch.testing.assert_close(
            comb_2d, mhc_combine_reference(x_2d, b_1d, hr_2d, hp_2d), rtol=1e-2, atol=1e-2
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
    out_g = mhc_combine(xg, bg + bi_g, hr_g, hp_g)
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

    # Full-graph dynamic torch.compile for prepare, out-of-place combine, and in-place combine.
    def _step_fn(
        x_in: torch.Tensor,
        br_in: torch.Tensor,
        w_in: torch.Tensor,
        bias_in: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bi, hr, hp = mhc_prepare(x_in, w_in, bias_in)
        oop = mhc_combine(x_in, br_in, hr, hp)
        mhc_combine(x_in, br_in, hr, hp, out=x_in)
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
            ref_comb = mhc_combine_reference(xc_orig, brc, ref_hr, ref_hp)
            torch.testing.assert_close(bi_c, ref_bi, rtol=1e-2, atol=1e-2)
            torch.testing.assert_close(oop_c, ref_comb, rtol=1e-2, atol=1e-2)
            torch.testing.assert_close(xc, ref_comb, rtol=1e-2, atol=1e-2)
    assert counter.frame_count == 1

    # CUDA/HIP Graph capture and replay (prepare + in-place combine).
    with torch.inference_mode():
        gx = torch.randn(8, num_streams, hidden_dim, device=device, dtype=torch.bfloat16)
        gb = torch.randn(8, hidden_dim, device=device, dtype=torch.bfloat16)
        g_in_buf = gx.clone()
        _ = mhc_prepare(g_in_buf, w, bias)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            g_bi, g_hr, g_hp = mhc_prepare(gx, w, bias)
            mhc_combine(gx, gb, g_hr, g_hp, out=gx)
        nx = torch.randn_like(gx)
        nb = torch.randn_like(gb)
        gx.copy_(nx)
        gb.copy_(nb)
        graph.replay()
        torch.cuda.synchronize()
        ref_bi_g, ref_hr_g, ref_hp_g = mhc_prepare_reference(nx, w, bias)
        torch.testing.assert_close(g_bi, ref_bi_g, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(
            gx, mhc_combine_reference(nx, nb, ref_hr_g, ref_hp_g), rtol=1e-2, atol=1e-2
        )


@pytest.mark.gpu
@_gpu
@_multi_gpu
def test_mhc_non_current_gpu_device() -> None:
    """Verify mhc_prepare and mhc_combine execute cleanly on cuda:1 while cuda:0 is current."""
    torch.cuda.set_device(0)
    dev1 = torch.device("cuda:1")
    x = torch.randn(8, 4, 128, device=dev1, dtype=torch.bfloat16)
    w = torch.randn(24, 512, device=dev1, dtype=torch.float32) * 0.02
    br = torch.randn(8, 128, device=dev1, dtype=torch.bfloat16)
    with torch.inference_mode():
        bi, hr, hp = mhc_prepare(x, w)
        y = mhc_combine(x, br, hr, hp)
        ref_bi, ref_hr, ref_hp = mhc_prepare_reference(x, w)
        ref_y = mhc_combine_reference(x, br, ref_hr, ref_hp)
    assert bi.device == dev1
    assert y.device == dev1
    torch.testing.assert_close(bi, ref_bi, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(y, ref_y, rtol=1e-2, atol=1e-2)


def test_mhc_meta_fake_and_empty() -> None:
    # Meta device tracing (including in-place out=x).
    mx = torch.empty((2, 5, 4, 128), device="meta", dtype=torch.bfloat16)
    mw = torch.empty((24, 512), device="meta", dtype=torch.float32)
    mb = torch.empty((2, 5, 128), device="meta", dtype=torch.bfloat16)
    m_in, m_res, m_post = mhc_prepare(mx, mw)
    assert (m_in.shape, m_in.dtype, m_in.device.type) == ((2, 5, 128), torch.bfloat16, "meta")
    assert (m_res.shape, m_res.dtype) == ((2, 5, 4, 4), torch.float32)
    assert (m_post.shape, m_post.dtype) == ((2, 5, 4), torch.float32)
    m_comb = mhc_combine(mx, mb, m_res, m_post, out=mx)
    assert m_comb is mx

    # FakeTensorMode tracing.
    with FakeTensorMode():
        fx = torch.empty((3, 4, 128), device="cuda", dtype=torch.bfloat16)
        fw = torch.empty((24, 512), device="cuda", dtype=torch.float32)
        fb = torch.empty((3, 128), device="cuda", dtype=torch.bfloat16)
        fi, fr, fp = mhc_prepare(fx, fw)
        assert fi.shape == (3, 128)
        assert fr.shape == (3, 4, 4)
        assert fp.shape == (3, 4)
        fc = mhc_combine(fx, fb, fr, fp, out=fx)
        assert fc is fx

    # Empty tensors on CPU reference (including autograd).
    xe = torch.empty((0, 4, 64), dtype=torch.float32, requires_grad=True)
    we = torch.randn((24, 256), dtype=torch.float32, requires_grad=True)
    be = torch.empty((0, 64), dtype=torch.float32, requires_grad=True)
    bi_e, hr_e, hp_e = mhc_prepare_reference(xe, we)
    out_e = mhc_combine_reference(xe, be + bi_e, hr_e, hp_e)
    assert out_e.shape == (0, 4, 64)
    out_e.sum().backward()
    assert xe.grad is not None
    assert we.grad is not None
    assert be.grad is not None


def test_mhc_validation_aliasing_and_cpu_rejection() -> None:
    # Validation error checks (CPU rejection before mutation, scalar bounds, shapes, aliasing).
    cx = torch.randn(4, 4, 64, dtype=torch.bfloat16)
    cw = torch.randn(24, 256, dtype=torch.float32)
    cb = torch.randn(4, 64, dtype=torch.bfloat16)
    chr_ = torch.randn(4, 4, 4, dtype=torch.float32)
    chp = torch.randn(4, 4, dtype=torch.float32)
    cout = torch.full_like(cx, 7.0)
    cout_orig = cout.clone()

    with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
        mhc_prepare(cx, cw)
    with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
        mhc_combine(cx, cb, chr_, chp, out=cout)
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

    # Aliasing and internal-overlap rejection before mutation.
    buf = torch.randn(6, 4, 64, dtype=torch.bfloat16)
    buf_orig = buf.clone()
    with pytest.raises(ValueError, match="disjoint from x or an identical full alias"):
        mhc_combine(buf[:4], cb, chr_, chp, out=buf[1:5])
    assert torch.equal(buf, buf_orig)

    with pytest.raises(ValueError, match="must not alias or overlap branch_out"):
        mhc_combine(cx, buf[:4, 0, :], chr_, chp, out=buf[:4])
    assert torch.equal(buf, buf_orig)

    bcast_out = torch.randn(1, 4, 64, dtype=torch.bfloat16).expand(4, 4, 64)
    with pytest.raises(ValueError, match="internally overlapping strides"):
        mhc_combine(cx, cb, chr_, chp, out=bcast_out)

    overlap_raw = torch.randn(256, dtype=torch.bfloat16)
    overlap_out = overlap_raw.as_strided((4, 4, 64), (1, 1, 1))
    with pytest.raises(ValueError, match="internally overlapping strides"):
        mhc_combine(cx, cb, chr_, chp, out=overlap_out)

    with pytest.raises(RuntimeError, match="autograd"):
        mhc_combine(cx.float().requires_grad_(True), cb.float(), chr_, chp, out=cout.float())
