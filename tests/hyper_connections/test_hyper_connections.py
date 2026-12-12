"""Contract, numerical, strided, compiler, and zero-spill tests for Hyper-Connections ops."""

from __future__ import annotations

import math
import re
import sys
from collections.abc import Callable

import pytest
import torch
import triton
from _accelerators import rocm_fences_only_lds, rocm_lds_only_fence_options
from _nvidia_resources import compile_with_spill_stores
from torch._dynamo.testing import CompileCounterWithBackend
from torch._subclasses.fake_tensor import FakeTensorMode
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from piper_kernels._triton.targets import GFX120X_ARCHITECTURES, AcceleratorTarget
from piper_kernels.ops import hc_gate_mix, hc_prepare, mhc_combine, mhc_prepare, rms_norm
from piper_kernels.ops._hyper_connections import triton as hc_triton
from piper_kernels.ops._hyper_connections.reference import (
    hc_gate_mix_reference,
    hc_prepare_reference,
    mhc_combine_reference,
    mhc_prepare_reference,
)
from piper_kernels.weights import ConvRotInt8Tensor, ConvRotTrellisTensor

hc_gate_mix_kernel = hc_triton.hc_gate_mix_kernel
hc_down_m1_kernel = hc_triton.hc_down_m1_kernel
hc_up_mix_m1_kernel = hc_triton.hc_up_mix_m1_kernel
hc_down_tc_kernel = hc_triton.hc_down_tc_kernel
hc_reduce_act_kernel = hc_triton.hc_reduce_act_kernel
hc_up_mix_packed_tc_kernel = hc_triton.hc_up_mix_packed_tc_kernel
hc_down_int8_m1_amd_kernel = hc_triton.hc_down_int8_m1_amd_kernel
hc_up_mix_int8_m1_amd_kernel = hc_triton.hc_up_mix_int8_m1_amd_kernel
hc_down_int8_m1_kernel = hc_triton.hc_down_int8_m1_kernel
hc_up_mix_int8_m1_kernel = hc_triton.hc_up_mix_int8_m1_kernel
hc_prep_int8_streams_kernel = hc_triton.hc_prep_int8_streams_kernel
hc_down_int8_tc_kernel = hc_triton.hc_down_int8_tc_kernel
hc_reduce_rot_quant_kernel = hc_triton.hc_reduce_rot_quant_kernel
hc_up_mix_int8_tc_kernel = hc_triton.hc_up_mix_int8_tc_kernel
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
    extra_options: dict[str, object] | None = None,
    forbid_global_inv: bool = False,
) -> str:
    opts: dict[str, object] = {"num_warps": num_warps}
    if num_stages is not None:
        opts["num_stages"] = num_stages
    if extra_options:
        opts.update(extra_options)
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
        if forbid_global_inv:
            assert "global_inv" not in amdgcn
        return amdgcn
    compiled, spills = compile_with_spill_stores(source, target=target, options=opts)
    ptx = compiled.asm["ptx"]
    assert ptx
    assert spills == 0
    return ptx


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


# ---------------------------------------------------------------------------
# hc_prepare: offline zero-spill compilation across SM80-121 and RDNA4 gfx120x
# ---------------------------------------------------------------------------


def _assert_hc_prepare_kernels_compile_zero_spills(
    target: GPUTarget,
    *,
    has_inj: bool,
    r_fits: bool,
    smoke: bool = False,
) -> None:
    is_hip = target.backend == "hip"
    is_sm12x = (not is_hip) and int(target.arch) >= 120
    stages = 1 if is_hip else 2
    sk_m1 = 4 if is_hip else (8 if is_sm12x else 4)
    bk_m1 = 1024 if is_hip else 256
    dn_m1_warps = 4 if is_hip else 1
    bh_m1 = 8 if is_hip else 4
    sk_tc = 8 if is_hip else (32 if is_sm12x else 16)
    bk_tc = 128
    dn_tc_warps = 4 if (is_hip or not is_sm12x) else 2
    bh_tc = 16 if is_hip else 4
    br_tc = 64 if is_hip else (256 if r_fits else 128)
    up_tc_warps = 4 if (is_hip or br_tc >= 256) else 2
    ptr = "*bf16"

    # 1. hc_down_m1_kernel
    src_dn_m1 = ASTSource(
        fn=hc_down_m1_kernel,
        signature={
            "x_ptr": ptr,
            "w_down_ptr": ptr,
            "w_inj_ptr": ptr,
            "partials_ptr": "*fp32",
            "rank": "i32",
            "flat_dim": "i32",
            "n_down": "i32",
            "sw_down_row": "i32",
            "sw_inj_row": "i32",
        },
        constexprs={
            "has_inj": has_inj,
            "split_k": sk_m1,
            "block_n": 1,
            "block_k": bk_m1,
        },
    )
    _assert_zero_spills(src_dn_m1, target, num_warps=dn_m1_warps, num_stages=stages)

    # 2. hc_up_mix_m1_kernel
    src_up_m1 = ASTSource(
        fn=hc_up_mix_m1_kernel,
        signature={
            "partials_ptr": "*fp32",
            "w_up_ptr": ptr,
            "x_ptr": ptr,
            "down_bias_ptr": ptr,
            "up_bias_ptr": ptr,
            "inj_bias_ptr": ptr,
            "out_ptr": ptr,
            "inj_out_ptr": ptr,
            "rank": "i32",
            "hidden_dim": "i32",
            "n_down": "i32",
            "sw_up_row": "i32",
        },
        constexprs={
            "num_streams": 4,
            "block_g": 4,
            "use_silu": True,
            "has_down_bias": True,
            "has_up_bias": True,
            "has_inj": has_inj,
            "has_inj_bias": has_inj,
            "split_k": sk_m1,
            "r_fits": r_fits,
            "block_h": bh_m1,
            "block_r": 256,
        },
    )
    _assert_zero_spills(src_up_m1, target, num_warps=4, num_stages=stages)

    # 3. hc_down_tc_kernel
    tc_block_ms = (16,) if smoke else ((16, 32) if is_hip else (16,))
    for bm_tc in tc_block_ms:
        src_dn_tc = ASTSource(
            fn=hc_down_tc_kernel,
            signature={
                "x_ptr": ptr,
                "w_down_ptr": ptr,
                "w_inj_ptr": ptr,
                "partials_ptr": "*fp32",
                "total_rows": "i32",
                "rank": "i32",
                "flat_dim": "i32",
                "n_down": "i32",
                "sx_row": "i32",
                "sw_down_row": "i32",
                "sw_inj_row": "i32",
            },
            constexprs={
                "has_inj": has_inj,
                "split_k": sk_tc,
                "block_m": bm_tc,
                "block_n": 16,
                "block_k": bk_tc,
            },
        )
        _assert_zero_spills(src_dn_tc, target, num_warps=dn_tc_warps, num_stages=stages)

    # 4. hc_reduce_act_kernel & 5. hc_up_mix_packed_tc_kernel (both BF16 and scaled FP16)
    tc_variants = ((ptr, False),) if smoke else ((ptr, False), ("*fp16", True))
    for tc_ptr, has_h_scale in tc_variants:
        src_red = ASTSource(
            fn=hc_reduce_act_kernel,
            signature={
                "partials_ptr": "*fp32",
                "down_bias_ptr": tc_ptr,
                "inj_bias_ptr": tc_ptr,
                "h_act_ptr": tc_ptr,
                "h_scale_ptr": "*fp32",
                "inj_out_ptr": tc_ptr,
                "total_rows": "i32",
                "rank": "i32",
                "num_streams": "i32",
                "n_down": "i32",
            },
            constexprs={
                "use_silu": True,
                "has_down_bias": True,
                "has_inj": has_inj,
                "has_inj_bias": has_inj,
                "has_h_scale": has_h_scale,
                "r_fits": r_fits if has_h_scale else True,
                "block_g": 4 if has_h_scale else 2,
                "split_k": sk_tc,
                "block_n": 256,
            },
        )
        _assert_zero_spills(src_red, target, num_warps=4)

        for bm_tc in tc_block_ms:
            src_up_tc = ASTSource(
                fn=hc_up_mix_packed_tc_kernel,
                signature={
                    "h_act_ptr": tc_ptr,
                    "h_scale_ptr": "*fp32",
                    "w_up_ptr": tc_ptr,
                    "x_ptr": tc_ptr,
                    "up_bias_ptr": tc_ptr,
                    "out_ptr": tc_ptr,
                    "total_rows": "i32",
                    "rank": "i32",
                    "hidden_dim": "i32",
                    "sx_row": "i32",
                    "sw_up_row": "i32",
                },
                constexprs={
                    "num_streams": 4,
                    "block_g": 4,
                    "has_h_scale": has_h_scale,
                    "has_up_bias": True,
                    "r_fits": r_fits,
                    "block_m": bm_tc,
                    "block_h": bh_tc,
                    "block_r": br_tc,
                },
            )
            _assert_zero_spills(src_up_tc, target, num_warps=up_tc_warps, num_stages=stages)


@pytest.mark.parametrize(
    ("has_inj", "r_fits"),
    [
        pytest.param(True, True, id="with-inj-r256"),
        pytest.param(False, False, id="no-inj-r512"),
    ],
)
@pytest.mark.parametrize(
    "target",
    [
        *[GPUTarget("cuda", arch, 32) for arch in (80, 89, 120)],
        pytest.param(GPUTarget("hip", "gfx1201", 32), marks=_HIP),
    ],
    ids=lambda t: f"{t.backend}-{t.arch}",
)
def test_hc_prepare_kernels_compile_zero_spills(
    target: GPUTarget,
    has_inj: bool,
    r_fits: bool,
) -> None:
    _assert_hc_prepare_kernels_compile_zero_spills(target, has_inj=has_inj, r_fits=r_fits)


@pytest.mark.parametrize(
    "target",
    [
        GPUTarget("cuda", 86, 32),
        GPUTarget("cuda", 121, 32),
        pytest.param(GPUTarget("hip", "gfx1200", 32), marks=_HIP),
    ],
    ids=lambda t: f"{t.backend}-{t.arch}",
)
def test_hc_prepare_kernels_secondary_targets_smoke_compile_zero_spills(target: GPUTarget) -> None:
    """Smoke-check identical-ISA secondary targets across all 5 hc_prepare kernel families."""
    _assert_hc_prepare_kernels_compile_zero_spills(target, has_inj=True, r_fits=True, smoke=True)


def test_hc_prepare_amd_policy_schedules() -> None:
    """Verify RDNA4 schedules account for WGP->CU counts and avoid +inject Split-K cliffs."""
    gfx1201 = AcceleratorTarget(backend="hip", architecture="gfx1201")
    gfx1200 = AcceleratorTarget(backend="hip", architecture="gfx1200")

    # M=1 Qwen4-35B anchor (4x2048, R=256, +inject): 32 WGPs (64 CUs) -> sk=4, bk=1024, bh=8.
    m1_9070 = hc_triton.select_hc_prepare_m1_schedule(
        gfx1201, num_sms=32, num_streams=4, hidden_dim=2048, rank=256, n_down=260
    )
    assert (m1_9070.split_k, m1_9070.down_block_k, m1_9070.down_num_warps) == (4, 1024, 4)
    assert (m1_9070.up_block_h, m1_9070.up_block_r, m1_9070.up_num_warps) == (8, 256, 4)

    # 16-WGP gfx1200 keeps proportional Split-K density; small flat_dim keeps lean bk=256/1-warp.
    m1_9060 = hc_triton.select_hc_prepare_m1_schedule(
        gfx1200, num_sms=16, num_streams=4, hidden_dim=2048, rank=256, n_down=260
    )
    assert (m1_9060.split_k, m1_9060.down_block_k, m1_9060.down_num_warps) == (2, 1024, 4)
    m1_small = hc_triton.select_hc_prepare_m1_schedule(
        gfx1201, num_sms=32, num_streams=4, hidden_dim=256, rank=64, n_down=68
    )
    assert (m1_small.down_block_k, m1_small.down_num_warps, m1_small.up_block_h) == (256, 1, 2)

    # Small-batch TC: adding 4 inject rows (256 -> 260, 17 tiles) keeps split_k=8 on both
    # 32-WGP gfx1201, 16-WGP gfx1200, and dynamic num_sms=0, with bk=128 and packed up gh=64.
    for target, sms in ((gfx1201, 32), (gfx1200, 16), (gfx1201, 0)):
        for rows in (4, 16, 32, None):
            tc = hc_triton.select_hc_prepare_tc_schedule(
                target,
                num_sms=sms,
                total_rows=rows,
                num_streams=4,
                hidden_dim=2048,
                rank=256,
                n_down=260,
            )
            assert (tc.split_k, tc.down_block_k, tc.down_num_warps) == (8, 128, 4)
            assert (tc.up_block_h, tc.up_block_r, tc.up_num_warps) == (16, 64, 4)
            assert tc.block_m == (32 if rows is not None and rows > 16 else 16)

    # Non-default stream counts keep 16 <= block_g * up_block_h <= 64.
    for streams, expected_bh in ((1, 16), (2, 16), (4, 16), (6, 8), (8, 8)):
        tc_g = hc_triton.select_hc_prepare_tc_schedule(
            gfx1201,
            num_sms=32,
            total_rows=4,
            num_streams=streams,
            hidden_dim=2048,
            rank=256,
            n_down=256 + streams,
        )
        assert tc_g.up_block_h == expected_bh
        block_g = 1 << (streams - 1).bit_length() if streams > 1 else 1
        assert 16 <= block_g * tc_g.up_block_h <= 64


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

    if rows == 1:
        assert launches == ["hc_down_m1_kernel", "hc_up_mix_m1_kernel"]
    elif dtype in (torch.float16, torch.bfloat16) and rows <= 32:
        assert launches == [
            "hc_down_tc_kernel",
            "hc_reduce_act_kernel",
            "hc_up_mix_packed_tc_kernel",
        ]
    elif dtype in (torch.float16, torch.bfloat16) and rows > 32:
        assert launches == ["hc_gate_mix_kernel"]

    rtol, atol = _tolerance(dtype)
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
    # Exact single-rank overflow case across M=1 (GEMV), M=2 (TC), and M=64 (BLAS prefill).
    for rows in (1, 2, 64):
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
        elif rows <= 32:
            assert launches == [
                "hc_down_tc_kernel",
                "hc_reduce_act_kernel",
                "hc_up_mix_packed_tc_kernel",
            ]
        else:
            assert launches == ["hc_gate_mix_kernel"]
        assert torch.isfinite(out).all()
        torch.testing.assert_close(out, ref, rtol=2e-3, atol=2e-3)

    # Wide rank (>256, 2-pass rescale in hc_reduce_act_kernel) + biases + inject + strided prefill.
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
        rtol, atol = _tolerance(input_dtype)

        for rows in (1, 4, 64):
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
            if rows > 32:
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
    for shape in ((1, 1, 128), (4, 1, 128), (64, 1, 128), (2, 32, 1, 128)):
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
        if rows > 32:
            assert launches == ["hc_gate_mix_kernel"]
        assert isinstance(out, torch.Tensor)
        assert isinstance(ref, torch.Tensor)
        assert out.dtype is torch.bfloat16
        torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)

    # 2. FP32 up_bias and inject_bias cancellation on M=1, M=4, and M=64 (prefill).
    for rows in (1, 4, 64):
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
        if rows > 32:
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
    counter_m1 = CompileCounterWithBackend("inductor")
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

    # CUDA/HIP Graph capture and replay for both M=1 (2-kernel) and M=4 (3-kernel).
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


_HC_INT8_M1_NVIDIA_SHAPES = [
    ("qwen4-35b-dense-inj", 2048, 256, 1),
    ("qwen4-27b-int8-inj", 2560, 256, 2),
    ("wide-r512-no-inj", 2048, 512, 0),
]


@pytest.mark.parametrize(
    ("target", "hidden_dim", "rank", "inject_mode"),
    [
        *[
            pytest.param(
                GPUTarget("cuda", arch, 32),
                hidden_dim,
                rank,
                inject_mode,
                id=f"cuda-{arch}-{label}",
            )
            for arch in (80, 89, 120)
            for label, hidden_dim, rank, inject_mode in _HC_INT8_M1_NVIDIA_SHAPES
        ],
        pytest.param(GPUTarget("cuda", 86, 32), 2560, 256, 2, id="cuda-86-canary-int8-inj"),
        pytest.param(GPUTarget("cuda", 121, 32), 2560, 256, 2, id="cuda-121-canary-int8-inj"),
    ],
)
def test_hc_prepare_int8_m1_nvidia_kernels_compile_zero_spills_and_pdl(
    target: GPUTarget,
    hidden_dim: int,
    rank: int,
    inject_mode: int,
) -> None:
    accel = AcceleratorTarget.from_compiler_target(target)
    sched = hc_triton.select_hc_prepare_int8_m1_schedule(
        accel, num_streams=4, hidden_dim=hidden_dim, rank=rank
    )
    expect_pdl = accel.supports_pdl

    src_down = ASTSource(
        fn=hc_down_int8_m1_kernel,
        signature={
            "x_ptr": "*bf16",
            "wq_u32_ptr": "*u32",
            "ws_ptr": "*fp32",
            "act_scale_ptr": "*fp32",
            "winj_dense_ptr": "*bf16",
            "winj_q_u32_ptr": "*u32",
            "winj_s_ptr": "*fp32",
            "partials_ptr": "*fp32",
            "flat_dim": "i32",
            "rank": "i32",
            "n_down": "i32",
            "sw_inj_row": "i32",
            "active_split_k": "i32",
        },
        constexprs={
            "inject_mode": inject_mode,
            "has_static_scale": False,
            "group_size": 64,
            "inv_sqrt_g": 0.125,
            "block_n": sched.down_block_n,
            "block_k": sched.down_block_k,
            "one_shot": sched.down_one_shot,
        },
    )
    _assert_zero_spills(src_down, target, num_warps=sched.down_num_warps, num_stages=2)

    src_red = ASTSource(
        fn=hc_reduce_rot_quant_kernel,
        signature={
            "partials_ptr": "*fp32",
            "down_bias_ptr": "*bf16",
            "inj_bias_ptr": "*bf16",
            "up_act_scale_ptr": "*fp32",
            "hq_ptr": "*i8",
            "hs_ptr": "*fp32",
            "inj_out_ptr": "*bf16",
            "total_rows": "i32",
            "rank": "i32",
            "num_streams": "i32",
            "n_down": "i32",
            "active_split_k": "i32",
        },
        constexprs={
            "use_silu": True,
            "has_down_bias": True,
            "has_inj": inject_mode != 0,
            "has_inj_bias": inject_mode != 0,
            "has_static_scale": False,
            "split_k": sched.reduce_split_k,
            "group_size": 64,
            "inv_sqrt_g": 0.125,
            "block_r": sched.reduce_block_r,
            "block_g": 4,
            "accelerator_backend": "cuda",
            "use_pdl": sched.use_pdl,
        },
    )
    comp_red, red_spills = compile_with_spill_stores(
        src_red, target=target, options={"num_warps": sched.reduce_num_warps, "num_stages": 2}
    )
    assert red_spills == 0
    assert ("griddepcontrol" in comp_red.asm["ptx"]) is expect_pdl

    src_up = ASTSource(
        fn=hc_up_mix_int8_m1_kernel,
        signature={
            "hq_u32_ptr": "*u32",
            "hs_ptr": "*fp32",
            "wq_u32_ptr": "*u32",
            "ws_ptr": "*fp32",
            "ub_ptr": "*bf16",
            "x_ptr": "*bf16",
            "out_ptr": "*bf16",
            "rank_u32": "i32",
            "hidden_dim": "i32",
        },
        constexprs={
            "num_streams": 4,
            "block_g": 4,
            "has_ub": True,
            "use_pdl": sched.use_pdl,
            "r_fits": (rank // 4) <= sched.up_block_r_u32,
            "block_h": sched.up_block_h,
            "block_r_u32": sched.up_block_r_u32,
        },
    )
    comp_up, up_spills = compile_with_spill_stores(
        src_up, target=target, options={"num_warps": sched.up_num_warps, "num_stages": 2}
    )
    assert up_spills == 0
    assert ("griddepcontrol" in comp_up.asm["ptx"]) is expect_pdl


_HC_INT8_M1_AMD_SHAPES = [
    ("qwen4-35b-dense-inj", 4, 2048, 256, 1, 64),
    ("qwen4-27b-int8-inj", 4, 2560, 256, 2, 64),
    ("wide-r512-gs256", 4, 2048, 512, 0, 256),
    ("g8-packed", 8, 2048, 256, 1, 64),
    ("g8-r1024-gs16", 8, 300, 1024, 0, 16),
]


@pytest.mark.parametrize(
    ("target", "num_streams", "hidden_dim", "rank", "inject_mode", "group_size"),
    [
        *[
            pytest.param(
                GPUTarget("hip", "gfx1201", 32),
                *shape,
                marks=_HIP,
                id=f"hip-gfx1201-{label}",
            )
            for label, *shape in _HC_INT8_M1_AMD_SHAPES
        ],
        pytest.param(
            GPUTarget("hip", "gfx1200", 32),
            4,
            2560,
            256,
            2,
            64,
            marks=_HIP,
            id="hip-gfx1200-canary-int8-inj",
        ),
    ],
)
def test_hc_prepare_int8_m1_amd_kernels_compile_zero_spills_and_isa(
    target: GPUTarget,
    num_streams: int,
    hidden_dim: int,
    rank: int,
    inject_mode: int,
    group_size: int,
) -> None:
    accel = AcceleratorTarget.from_compiler_target(target)
    sched = hc_triton.select_hc_prepare_int8_m1_schedule(
        accel, num_streams=num_streams, hidden_dim=hidden_dim, rank=rank
    )
    hip_opts = rocm_lds_only_fence_options()
    check_no_global_inv = rocm_fences_only_lds()
    block_g = 1 << (num_streams - 1).bit_length() if num_streams > 1 else 1
    inv_sqrt_g = group_size**-0.5

    src_down = ASTSource(
        fn=hc_down_int8_m1_amd_kernel,
        signature={
            "x_ptr": "*bf16",
            "wq_i64_ptr": "*i64",
            "ws_ptr": "*fp32",
            "act_scale_ptr": "*fp32",
            "winj_dense_ptr": "*bf16",
            "winj_q_i64_ptr": "*i64",
            "winj_s_ptr": "*fp32",
            "h_act_ptr": "*fp32",
            "down_bias_ptr": "*bf16",
            "inj_bias_ptr": "*bf16",
            "inj_out_ptr": "*bf16",
            "flat_dim": "i32",
            "rank": "i32",
            "n_down": "i32",
            "sw_inj_row": "i32",
        },
        constexprs={
            "inject_mode": inject_mode,
            "has_static_scale": False,
            "use_silu": True,
            "has_down_bias": True,
            "has_inj_bias": inject_mode != 0,
            "group_size": group_size,
            "inv_sqrt_g": inv_sqrt_g,
            "block_n": sched.down_block_n,
            "block_k": sched.down_block_k,
        },
    )
    asm_down = _assert_zero_spills(
        src_down,
        target,
        num_warps=sched.down_num_warps,
        num_stages=1,
        extra_options=hip_opts,
        forbid_global_inv=check_no_global_inv,
    )
    assert "v_dot4_i32_i8" in asm_down
    assert "global_load_b64" in asm_down

    src_up = ASTSource(
        fn=hc_up_mix_int8_m1_amd_kernel,
        signature={
            "h_act_ptr": "*fp32",
            "up_act_scale_ptr": "*fp32",
            "wq_i64_ptr": "*i64",
            "ws_ptr": "*fp32",
            "ub_ptr": "*bf16",
            "x_ptr": "*bf16",
            "out_ptr": "*bf16",
            "rank": "i32",
            "hidden_dim": "i32",
        },
        constexprs={
            "num_streams": num_streams,
            "block_g": block_g,
            "has_ub": True,
            "has_static_scale": False,
            "group_size": group_size,
            "inv_sqrt_g": inv_sqrt_g,
            "block_r": sched.up_block_r_u32 * 4,
            "block_h": sched.up_block_h,
        },
    )
    asm_up = _assert_zero_spills(
        src_up,
        target,
        num_warps=sched.up_num_warps,
        num_stages=1,
        extra_options=hip_opts,
        forbid_global_inv=check_no_global_inv,
    )
    assert "v_dot4_i32_i8" in asm_up
    assert "global_load_b64" in asm_up


_HC_INT8_TC_SHAPES = [
    pytest.param(16, 2048, id="m16-h2048"),
    pytest.param(16, 2560, id="m16-h2560"),
    pytest.param(16, 4096, id="m16-h4096"),
    pytest.param(32, 2048, id="m32-h2048"),
    pytest.param(32, 2560, id="m32-h2560"),
]


def _assert_hc_prepare_int8_tc_kernels_compile_zero_spills(
    target: GPUTarget,
    *,
    total_rows: int,
    hidden_dim: int,
) -> None:
    accel = AcceleratorTarget.from_compiler_target(target)
    if accel.is_amd_hip:
        num_sms = 16 if target.arch == "gfx1200" else 32
    else:
        num_sms = 170 if accel.is_sm12x else 80
    sched = hc_triton.select_hc_prepare_int8_tc_schedule(
        accel,
        num_sms=num_sms,
        total_rows=total_rows,
        num_streams=4,
        hidden_dim=hidden_dim,
        rank=256,
        n_down=260,
    )

    hip_opts = rocm_lds_only_fence_options() if accel.is_amd_hip else {}
    check_no_global_inv = accel.is_amd_hip and rocm_fences_only_lds()
    streams_block_h = 2048 if (total_rows == 16 and hidden_dim <= 2048) else 4096
    streams_warps = 8 if streams_block_h <= 2048 else 16
    src_streams = ASTSource(
        fn=hc_prep_int8_streams_kernel,
        signature={
            "x_ptr": "*bf16",
            "res_ptr": "*bf16",
            "res_scale_ptr": "*bf16",
            "aux_ptr": "*bf16",
            "aux_gate_ptr": "*bf16",
            "nw_ptr": "*bf16",
            "act_scale_ptr": "*fp32",
            "y_norm_ptr": "*bf16",
            "xq_ptr": "*i8",
            "xs_ptr": "*fp32",
            "total_rows": "i32",
            "num_streams": "i32",
            "hidden_dim": "i32",
            "sx_row": "i32",
            "sr_row": "i32",
            "srs_row": "i32",
            "saux_row": "i32",
            "sag_row": "i32",
            "snw_group": "i32",
            "snw_d": "i32",
            "eps": "fp32",
            "weight_offset": "fp32",
        },
        constexprs={
            "block_h": streams_block_h,
            "group_size": 64,
            "inv_sqrt_g": 0.125,
            "has_residual": True,
            "has_residual_scale": True,
            "res_scale_hc_sigmoid": True,
            "has_residual_aux": True,
            "has_residual_aux_gate": True,
            "has_norm": True,
            "has_norm_weight": True,
            "is_grouped_norm_weight": True,
            "has_norm_weight_offset": True,
            "write_y_norm": True,
            "has_static_scale": False,
            "accelerator_backend": accel.backend,
            "use_warp32": True,
            "use_pdl": sched.use_pdl,
        },
    )
    _assert_zero_spills(
        src_streams,
        target,
        num_warps=streams_warps,
        extra_options=hip_opts,
        forbid_global_inv=check_no_global_inv,
    )

    flat_dim = 4 * hidden_dim
    k_per_split = (
        ((flat_dim + sched.split_k - 1) // sched.split_k + sched.down_block_k - 1)
        // sched.down_block_k
        * sched.down_block_k
    )
    assert k_per_split <= hidden_dim
    assert hidden_dim % k_per_split == 0
    down_one_shot = k_per_split == sched.down_block_k
    src_down = ASTSource(
        fn=hc_down_int8_tc_kernel,
        signature={
            "xq_ptr": "*i8",
            "xs_ptr": "*fp32",
            "wq_ptr": "*i8",
            "ws_ptr": "*fp32",
            "x_hp_ptr": "*bf16",
            "winj_dense_ptr": "*bf16",
            "winj_q_ptr": "*i8",
            "winj_s_ptr": "*fp32",
            "partials_ptr": "*fp32",
            "total_rows": "i32",
            "rank": "i32",
            "flat_dim": "i32",
            "n_down": "i32",
            "sx_hp_row": "i32",
            "sw_inj_row": "i32",
        },
        constexprs={
            "inject_mode": 1,
            "split_k": sched.split_k,
            "block_m": sched.block_m,
            "block_n": sched.down_block_n,
            "block_k": sched.down_block_k,
            "use_pdl": sched.use_pdl,
            "num_streams": 4,
            "hidden_dim": hidden_dim,
            "one_shot": down_one_shot,
        },
    )
    _assert_zero_spills(
        src_down,
        target,
        num_warps=sched.down_num_warps,
        num_stages=sched.down_num_stages,
        extra_options=hip_opts,
        forbid_global_inv=check_no_global_inv,
    )

    src_red = ASTSource(
        fn=hc_reduce_rot_quant_kernel,
        signature={
            "partials_ptr": "*fp32",
            "down_bias_ptr": "*bf16",
            "inj_bias_ptr": "*bf16",
            "up_act_scale_ptr": "*fp32",
            "hq_ptr": "*i8",
            "hs_ptr": "*fp32",
            "inj_out_ptr": "*bf16",
            "total_rows": "i32",
            "rank": "i32",
            "num_streams": "i32",
            "n_down": "i32",
            "active_split_k": "i32",
        },
        constexprs={
            "use_silu": True,
            "has_down_bias": True,
            "has_inj": True,
            "has_inj_bias": True,
            "has_static_scale": False,
            "split_k": triton.next_power_of_2(sched.split_k),
            "group_size": 64,
            "inv_sqrt_g": 0.125,
            "block_r": sched.reduce_block_n,
            "block_g": 4,
            "accelerator_backend": accel.backend,
            "use_pdl": sched.use_pdl,
        },
    )
    _assert_zero_spills(
        src_red,
        target,
        num_warps=sched.reduce_num_warps,
        num_stages=1 if accel.is_amd_hip else 2,
        extra_options=hip_opts,
        forbid_global_inv=check_no_global_inv,
    )

    src_up = ASTSource(
        fn=hc_up_mix_int8_tc_kernel,
        signature={
            "hq_ptr": "*i8",
            "hs_ptr": "*fp32",
            "wq_ptr": "*i8",
            "ws_ptr": "*fp32",
            "x_ptr": "*bf16",
            "up_bias_ptr": "*bf16",
            "out_ptr": "*bf16",
            "total_rows": "i32",
            "rank": "i32",
            "hidden_dim": "i32",
            "sx_row": "i32",
        },
        constexprs={
            "num_streams": 4,
            "block_g": 4,
            "has_up_bias": True,
            "r_fits": sched.up_block_r >= 256,
            "block_m": sched.block_m,
            "block_h": sched.up_block_h,
            "block_r": sched.up_block_r,
            "use_pdl": sched.use_pdl,
        },
    )
    _assert_zero_spills(
        src_up,
        target,
        num_warps=sched.up_num_warps,
        num_stages=sched.up_num_stages,
        extra_options=hip_opts,
        forbid_global_inv=check_no_global_inv,
    )


@pytest.mark.parametrize(("total_rows", "hidden_dim"), _HC_INT8_TC_SHAPES)
@pytest.mark.parametrize(
    "target",
    [
        *[GPUTarget("cuda", arch, 32) for arch in (80, 89, 120)],
        pytest.param(GPUTarget("hip", "gfx1201", 32), marks=_HIP),
    ],
    ids=lambda t: f"{t.backend}-{t.arch}",
)
def test_hc_prepare_int8_tc_kernels_compile_zero_spills(
    target: GPUTarget,
    total_rows: int,
    hidden_dim: int,
) -> None:
    _assert_hc_prepare_int8_tc_kernels_compile_zero_spills(
        target, total_rows=total_rows, hidden_dim=hidden_dim
    )


@pytest.mark.parametrize(
    "target",
    [
        GPUTarget("cuda", 86, 32),
        GPUTarget("cuda", 121, 32),
        pytest.param(GPUTarget("hip", "gfx1200", 32), marks=_HIP),
    ],
    ids=lambda t: f"{t.backend}-{t.arch}",
)
def test_hc_prepare_int8_tc_kernels_secondary_targets_smoke_compile_zero_spills(
    target: GPUTarget,
) -> None:
    """Verify Split-K alignment on all 5 shapes and smoke-compile all 4 TC kernels."""
    accel = AcceleratorTarget.from_compiler_target(target)
    if accel.is_amd_hip:
        num_sms = 16 if target.arch == "gfx1200" else 32
    else:
        num_sms = 170 if accel.is_sm12x else 80
    for param in _HC_INT8_TC_SHAPES:
        total_rows, hidden_dim = param.values
        sched = hc_triton.select_hc_prepare_int8_tc_schedule(
            accel,
            num_sms=num_sms,
            total_rows=total_rows,
            num_streams=4,
            hidden_dim=hidden_dim,
            rank=256,
            n_down=260,
        )
        flat_dim = 4 * hidden_dim
        k_per_split = (
            ((flat_dim + sched.split_k - 1) // sched.split_k + sched.down_block_k - 1)
            // sched.down_block_k
            * sched.down_block_k
        )
        assert k_per_split <= hidden_dim
        assert hidden_dim % k_per_split == 0
    _assert_hc_prepare_int8_tc_kernels_compile_zero_spills(target, total_rows=32, hidden_dim=2560)


def test_hc_prepare_int8_policy_schedules() -> None:
    """Verify Triton-free ConvRot INT8 M=1 and TC schedule selection across NVIDIA and AMD."""
    sm86 = AcceleratorTarget(backend="cuda", architecture="sm86")
    sm120 = AcceleratorTarget(backend="cuda", architecture="sm120")
    gfx1200 = AcceleratorTarget(backend="hip", architecture="gfx1200")
    gfx1201 = AcceleratorTarget(backend="hip", architecture="gfx1201")

    m1_8192 = hc_triton.select_hc_prepare_int8_m1_schedule(
        sm120, num_streams=4, hidden_dim=2048, rank=256
    )
    assert (m1_8192.active_split_k, m1_8192.reduce_split_k, m1_8192.down_block_k) == (32, 32, 256)
    assert (m1_8192.down_num_warps, m1_8192.down_one_shot, m1_8192.use_pdl) == (1, True, True)

    m1_10240 = hc_triton.select_hc_prepare_int8_m1_schedule(
        sm86, num_streams=4, hidden_dim=2560, rank=256
    )
    assert (m1_10240.active_split_k, m1_10240.reduce_split_k, m1_10240.down_block_k) == (
        20,
        32,
        512,
    )
    assert (m1_10240.down_num_warps, m1_10240.down_one_shot, m1_10240.use_pdl) == (2, True, False)

    m1_wide = hc_triton.select_hc_prepare_int8_m1_schedule(
        sm120, num_streams=4, hidden_dim=5120, rank=512
    )
    assert (m1_wide.down_block_k, m1_wide.down_block_n, m1_wide.down_num_warps) == (1024, 2, 4)
    assert m1_wide.up_block_r_u32 == 64

    tc_sm120_m16 = hc_triton.select_hc_prepare_int8_tc_schedule(
        sm120, num_sms=170, total_rows=16, num_streams=4, hidden_dim=2048, rank=256, n_down=260
    )
    assert (
        tc_sm120_m16.block_m,
        tc_sm120_m16.down_block_k,
        tc_sm120_m16.split_k,
        tc_sm120_m16.down_num_warps,
        tc_sm120_m16.use_pdl,
    ) == (
        16,
        256,
        32,
        2,
        True,
    )
    assert tc_sm120_m16.max_fused_rows == 128

    tc_sm120_h2560_m16 = hc_triton.select_hc_prepare_int8_tc_schedule(
        sm120, num_sms=170, total_rows=16, num_streams=4, hidden_dim=2560, rank=256, n_down=260
    )
    assert (
        tc_sm120_h2560_m16.block_m,
        tc_sm120_h2560_m16.down_block_k,
        tc_sm120_h2560_m16.split_k,
    ) == (16, 256, 40)

    tc_sm120_m32 = hc_triton.select_hc_prepare_int8_tc_schedule(
        sm120, num_sms=170, total_rows=32, num_streams=4, hidden_dim=2048, rank=256, n_down=260
    )
    assert (tc_sm120_m32.block_m, tc_sm120_m32.up_block_h, tc_sm120_m32.up_num_warps) == (32, 8, 4)

    m1_amd_8192 = hc_triton.select_hc_prepare_int8_m1_schedule(
        gfx1201, num_streams=4, hidden_dim=2048, rank=256
    )
    assert (
        m1_amd_8192.down_block_n,
        m1_amd_8192.down_block_k,
        m1_amd_8192.down_num_warps,
        m1_amd_8192.up_block_h,
        m1_amd_8192.up_block_r_u32,
        m1_amd_8192.up_num_warps,
    ) == (4, 2048, 8, 8, 64, 1)

    m1_amd_g8 = hc_triton.select_hc_prepare_int8_m1_schedule(
        gfx1201, num_streams=8, hidden_dim=2048, rank=512
    )
    assert (m1_amd_g8.up_block_r_u32, m1_amd_g8.up_num_warps, m1_amd_g8.up_block_h) == (128, 2, 2)

    tc_amd_m16 = hc_triton.select_hc_prepare_int8_tc_schedule(
        gfx1201, num_sms=32, total_rows=16, num_streams=4, hidden_dim=2048, rank=256, n_down=260
    )
    assert (
        tc_amd_m16.max_fused_rows,
        tc_amd_m16.down_block_n,
        tc_amd_m16.down_block_k,
        tc_amd_m16.split_k,
        tc_amd_m16.down_num_warps,
        tc_amd_m16.up_block_r,
        tc_amd_m16.down_num_stages,
        tc_amd_m16.up_num_stages,
        tc_amd_m16.use_pdl,
    ) == (128, 64, 128, 32, 4, 256, 1, 1, False)

    tc_amd_h2560_m16 = hc_triton.select_hc_prepare_int8_tc_schedule(
        gfx1201, num_sms=32, total_rows=16, num_streams=4, hidden_dim=2560, rank=256, n_down=260
    )
    assert (
        tc_amd_h2560_m16.down_block_n,
        tc_amd_h2560_m16.down_block_k,
        tc_amd_h2560_m16.split_k,
        tc_amd_h2560_m16.down_num_warps,
    ) == (64, 128, 20, 4)

    tc_amd_r96_m16 = hc_triton.select_hc_prepare_int8_tc_schedule(
        gfx1201, num_sms=32, total_rows=16, num_streams=4, hidden_dim=2048, rank=96, n_down=100
    )
    assert (
        tc_amd_r96_m16.down_block_n,
        tc_amd_r96_m16.down_block_k,
        tc_amd_r96_m16.split_k,
        tc_amd_r96_m16.down_num_warps,
    ) == (32, 256, 32, 4)

    tc_amd_m32 = hc_triton.select_hc_prepare_int8_tc_schedule(
        gfx1201, num_sms=32, total_rows=32, num_streams=4, hidden_dim=2048, rank=256, n_down=260
    )
    assert (
        tc_amd_m32.block_m,
        tc_amd_m32.down_block_n,
        tc_amd_m32.down_block_k,
        tc_amd_m32.split_k,
        tc_amd_m32.down_num_warps,
    ) == (32, 32, 256, 16, 4)

    tc_amd_m64 = hc_triton.select_hc_prepare_int8_tc_schedule(
        gfx1201, num_sms=32, total_rows=64, num_streams=4, hidden_dim=2048, rank=256, n_down=260
    )
    assert (
        tc_amd_m64.block_m,
        tc_amd_m64.down_block_n,
        tc_amd_m64.down_block_k,
        tc_amd_m64.split_k,
        tc_amd_m64.up_block_r,
    ) == (32, 32, 256, 8, 128)

    tc_gfx1200_m32 = hc_triton.select_hc_prepare_int8_tc_schedule(
        gfx1200, num_sms=16, total_rows=32, num_streams=4, hidden_dim=2048, rank=256, n_down=260
    )
    assert (tc_gfx1200_m32.block_m, tc_gfx1200_m32.down_block_n, tc_gfx1200_m32.split_k) == (
        32,
        32,
        8,
    )

    tc_amd_r80 = hc_triton.select_hc_prepare_int8_tc_schedule(
        gfx1201, num_sms=32, total_rows=32, num_streams=4, hidden_dim=256, rank=80, n_down=84
    )
    assert (tc_amd_r80.block_m, tc_amd_r80.down_block_n) == (32, 16)

    # Every stream-divisible schedule guarantees single-stream Split-K alignment across targets.
    for target, sms in ((sm86, 80), (sm120, 170), (gfx1200, 16), (gfx1201, 32)):
        for rows in (16, 32, 64, 128):
            for hidden_dim in (192, 256, 2048, 2560, 4096):
                sched = hc_triton.select_hc_prepare_int8_tc_schedule(
                    target,
                    num_sms=sms,
                    total_rows=rows,
                    num_streams=4,
                    hidden_dim=hidden_dim,
                    rank=256,
                    n_down=260,
                )
                assert hidden_dim % sched.down_block_k == 0
                assert sched.split_k % 4 == 0
                assert (hidden_dim // sched.down_block_k) % (sched.split_k // 4) == 0


def test_hc_prepare_int8_sm8x_policy_schedules() -> None:
    """Verify SM8x one-shot K=256 TC schedule rules across SM counts, dynamic compile, and M."""
    sm86 = AcceleratorTarget(backend="cuda", architecture="sm86")
    sm89 = AcceleratorTarget(backend="cuda", architecture="sm89")
    for sms in (0, 58, 80, 128):
        tc_sm89_m16 = hc_triton.select_hc_prepare_int8_tc_schedule(
            sm89, num_sms=sms, total_rows=16, num_streams=4, hidden_dim=2048, rank=256, n_down=260
        )
        assert (
            tc_sm89_m16.block_m,
            tc_sm89_m16.down_block_n,
            tc_sm89_m16.down_block_k,
            tc_sm89_m16.split_k,
            tc_sm89_m16.down_num_warps,
            tc_sm89_m16.use_pdl,
        ) == (16, 32, 256, 32, 4, False)

    tc_sm89_h2560_m16 = hc_triton.select_hc_prepare_int8_tc_schedule(
        sm89, num_sms=58, total_rows=4, num_streams=4, hidden_dim=2560, rank=256, n_down=260
    )
    assert (
        tc_sm89_h2560_m16.down_block_n,
        tc_sm89_h2560_m16.down_block_k,
        tc_sm89_h2560_m16.split_k,
    ) == (32, 256, 40)

    # Multi-step K=256 (H=4096) keeps block_n=16 so SM80 stays 0B spills.
    tc_sm86_h4096_m16 = hc_triton.select_hc_prepare_int8_tc_schedule(
        sm86, num_sms=80, total_rows=16, num_streams=4, hidden_dim=4096, rank=256, n_down=260
    )
    assert (tc_sm86_h4096_m16.down_block_n, tc_sm86_h4096_m16.down_block_k) == (16, 256)

    tc_sm89_m32 = hc_triton.select_hc_prepare_int8_tc_schedule(
        sm89, num_sms=58, total_rows=32, num_streams=4, hidden_dim=2048, rank=256, n_down=260
    )
    assert (
        tc_sm89_m32.block_m,
        tc_sm89_m32.down_block_n,
        tc_sm89_m32.down_block_k,
        tc_sm89_m32.split_k,
    ) == (32, 16, 256, 32)

    # Multi-tile prefill (M=64) keeps block_k=128 on SM8x to avoid excessive partials traffic.
    tc_sm89_m64 = hc_triton.select_hc_prepare_int8_tc_schedule(
        sm89, num_sms=58, total_rows=64, num_streams=4, hidden_dim=2048, rank=256, n_down=260
    )
    assert (
        tc_sm89_m64.block_m,
        tc_sm89_m64.down_block_n,
        tc_sm89_m64.down_block_k,
    ) == (32, 16, 128)

    # Non-32-aligned ranks (e.g. group_size=16, rank=144) keep block_n=16 so dense-inject tiles
    # never straddle the rank boundary.
    tc_sm89_r144 = hc_triton.select_hc_prepare_int8_tc_schedule(
        sm89, num_sms=58, total_rows=4, num_streams=4, hidden_dim=2048, rank=144, n_down=148
    )
    assert (
        tc_sm89_r144.down_block_n,
        tc_sm89_r144.down_block_k,
        tc_sm89_r144.split_k,
    ) == (16, 256, 32)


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
            160,
            4,
            256,
            128,
            torch.bfloat16,
            (64, 64),
            "dense",
            True,
            "silu",
            id="prefill-m160-bf16",
        ),
        pytest.param(
            160,
            4,
            256,
            128,
            torch.bfloat16,
            (64, 64),
            "int8",
            False,
            "silu",
            id="prefill-m160-qinj",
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
    if rows == 1 and target.is_nvidia_cuda and target.cuda_capability_at_least(8):
        assert launches == [
            "hc_down_int8_m1_kernel",
            "hc_reduce_rot_quant_kernel",
            "hc_up_mix_int8_m1_kernel",
        ]
    elif rows == 1 and target.is_hip_architecture(*GFX120X_ARCHITECTURES):
        assert launches == [
            "hc_down_int8_m1_amd_kernel",
            "hc_up_mix_int8_m1_amd_kernel",
        ]
    elif rows <= 128 and (
        rows > 1
        or not (
            (target.is_nvidia_cuda and target.cuda_capability_at_least(8))
            or target.is_hip_architecture(*GFX120X_ARCHITECTURES)
        )
    ):
        sched = hc_triton.select_hc_prepare_int8_tc_schedule(
            target,
            num_sms=torch.cuda.get_device_properties(torch.device(device)).multi_processor_count,
            total_rows=rows,
            num_streams=num_streams,
            hidden_dim=hidden_dim,
            rank=rank,
            n_down=rank + (num_streams if wi is not None and inject_mode != "dense-fp32" else 0),
        )
        can_stream_s1 = (
            hidden_dim <= 4096
            and hidden_dim % down_gs == 0
            and hidden_dim % sched.down_block_k == 0
        )
        if can_stream_s1:
            assert launches[:4] == [
                "hc_prep_int8_streams_kernel",
                "hc_down_int8_tc_kernel",
                "hc_reduce_rot_quant_kernel",
                "hc_up_mix_int8_tc_kernel",
            ]
        else:
            assert "hc_gate_mix_kernel" in launches
    elif rows > 128:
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
        counter = CompileCounterWithBackend("inductor")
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
        counter_m1 = CompileCounterWithBackend("inductor")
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
    with pytest.raises(ValueError, match="requires dense inject_weight"):
        hc_prepare(cx, cwd_dense, cwu_dense, inject_weight=cwi_q)
    with pytest.raises(NotImplementedError, match="transposed"):
        hc_prepare(cx, cwu_q.T, cwu_q)
    with pytest.raises(NotImplementedError, match="transposed"):
        hc_prepare(cx, cwd_q, cwd_q.T)
    with pytest.raises(ValueError, match="requires both down_weight and up_weight"):
        hc_prepare(cx, c_trellis, cwu_q)
    with pytest.raises(ValueError, match="inject_weight must be a dense tensor or ConvRotInt8"):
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
            "norm_weight": 1.0 + 0.1 * torch.randn(hidden_dim, device=device, dtype=dtype),
            "norm_eps": 1e-6,
        }
    if mode == "full_aux_grouped_offset":
        x = torch.randn(rows, hidden_dim, device=device, dtype=dtype) * 0.5
        return x, {
            "residual": torch.randn(rows, num_streams, hidden_dim, device=device, dtype=dtype)
            * 0.5,
            "residual_scale": torch.randn(rows, num_streams, device=device, dtype=dtype) * 0.5,
            "residual_scale_mode": "identity",
            "residual_aux": torch.randn(rows, hidden_dim, device=device, dtype=dtype) * 0.25,
            "residual_aux_gate": torch.randn(rows, 1, device=device, dtype=dtype) * 0.5,
            "norm_weight": 0.1 * torch.randn(num_streams, hidden_dim, device=device, dtype=dtype),
            "norm_eps": 1e-5,
            "norm_weight_offset": 1.0,
        }
    if mode == "residual_hc_sigmoid_aux_only":
        x = torch.randn(rows, hidden_dim, device=device, dtype=dtype) * 0.5
        return x, {
            "residual": torch.randn(rows, num_streams, hidden_dim, device=device, dtype=dtype)
            * 0.5,
            "residual_scale": torch.randn(rows, num_streams, device=device, dtype=dtype) * 0.5,
            "residual_scale_mode": "hc_sigmoid",
            "residual_aux": torch.randn(rows, hidden_dim, device=device, dtype=dtype) * 0.25,
            "residual_aux_gate": torch.randn(rows, 1, device=device, dtype=dtype) * 0.5,
        }
    x = torch.randn(rows, num_streams, hidden_dim, device=device, dtype=dtype) * 0.5
    if mode == "residual_only":
        return x, {
            "residual": torch.randn(rows, num_streams, hidden_dim, device=device, dtype=dtype)
            * 0.5,
        }
    if mode == "norm_only_no_weight":
        return x, {"norm_eps": 1e-6}
    assert mode == "norm_weight_only"
    return x, {"norm_weight": 1.0 + 0.1 * torch.randn(hidden_dim, device=device, dtype=dtype)}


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
    sched = hc_triton.select_hc_prepare_int8_tc_schedule(
        target,
        num_sms=torch.cuda.get_device_properties(torch.device(device)).multi_processor_count,
        total_rows=rows,
        num_streams=num_streams,
        hidden_dim=hidden_dim,
        rank=rank,
        n_down=rank + (num_streams if has_inject else 0),
    )
    can_stream_s1 = (
        hidden_dim <= 4096 and hidden_dim % down_gs == 0 and hidden_dim % sched.down_block_k == 0
    )
    if rows <= 128 and can_stream_s1 and (rows > 1 or sched.use_pdl):
        assert launches[:4] == [
            "hc_prep_int8_streams_kernel",
            "hc_down_int8_tc_kernel",
            "hc_reduce_rot_quant_kernel",
            "hc_up_mix_int8_tc_kernel",
        ]
        assert "rms_norm_kernel" not in launches
    elif rows == 1 and not sched.use_pdl:
        expected_m1 = (
            ["rms_norm_kernel", "hc_down_int8_m1_amd_kernel", "hc_up_mix_int8_m1_amd_kernel"]
            if target.is_amd_hip
            else [
                "rms_norm_kernel",
                "hc_down_int8_m1_kernel",
                "hc_reduce_rot_quant_kernel",
                "hc_up_mix_int8_m1_kernel",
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
            "residual_hc_sigmoid_aux_only",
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
            "full_aux_grouped_offset",
            id="m3-fp16-aux-grouped-offset",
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
        with_bias=(mode in ("full_aux_grouped_offset", "norm_weight_only")),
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
        r_rtol, r_atol = _tolerance(dtype)
        torch.testing.assert_close(res_gpu, res_ref, rtol=r_rtol, atol=r_atol)

    if mode == "qwen4_hc_sigmoid" and rows <= 6:
        assert res_2op is not None
        assert res_gpu is not None
        nw = prologue["norm_weight"]
        rs = prologue["residual_scale"]
        assert isinstance(nw, torch.Tensor)
        assert isinstance(rs, torch.Tensor)
        with torch.inference_mode():
            normed = rms_norm(
                x,
                nw,
                eps=1e-6,
                residual=res_2op,
                residual_scale=rs,
                residual_scale_mode="hc_sigmoid",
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
    raux = torch.randn(rows, hidden_dim, device=device, dtype=dtype) * 0.25
    ragate = torch.randn(rows, 1, device=device, dtype=dtype) * 0.5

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
                residual_aux=raux,
                residual_aux_gate=ragate,
            )
        )
        assert res_only_launches[0] == "rms_norm_kernel"
        ref_res_only_buf = res_ref.clone()
        o_res_ref, i_res_ref = hc_prepare_reference(
            x,
            wd,
            wu,
            inject_weight=wi,
            residual=ref_res_only_buf,
            residual_scale=rscale,
            residual_scale_mode="hc_sigmoid",
            residual_aux=raux,
            residual_aux_gate=ragate,
        )
        o_gpu, i_gpu = hc_prepare(
            x,
            wd,
            wu,
            inject_weight=wi,
            residual=res_gpu,
            residual_scale=rscale,
            residual_scale_mode="hc_sigmoid",
            residual_aux=raux,
            residual_aux_gate=ragate,
            norm_weight=nw,
            norm_eps=1e-6,
            norm_weight_offset=0.5,
        )
        o_ref, i_ref = hc_prepare_reference(
            x,
            wd,
            wu,
            inject_weight=wi,
            residual=res_ref,
            residual_scale=rscale,
            residual_scale_mode="hc_sigmoid",
            residual_aux=raux,
            residual_aux_gate=ragate,
            norm_weight=nw,
            norm_eps=1e-6,
            norm_weight_offset=0.5,
        )
    rtol, atol = _tolerance(dtype)
    torch.testing.assert_close(o_res_only, o_res_ref, rtol=rtol, atol=atol)
    torch.testing.assert_close(i_res_only, i_res_ref, rtol=rtol, atol=atol)
    torch.testing.assert_close(o_gpu, o_ref, rtol=rtol, atol=atol)
    torch.testing.assert_close(i_gpu, i_ref, rtol=rtol, atol=atol)
    torch.testing.assert_close(res_gpu, res_ref, rtol=rtol, atol=atol)

    # Dense weights + norm_weight without residual supports autograd cleanly.
    if dtype is torch.float32:
        xg = torch.randn(2, num_streams, hidden_dim, device=device, dtype=dtype, requires_grad=True)
        nwg = nw.detach().clone().requires_grad_(True)
        wdg = wd.detach().clone().requires_grad_(True)
        wug = wu.detach().clone().requires_grad_(True)
        out = hc_prepare(xg, wdg, wug, norm_weight=nwg, norm_eps=1e-6)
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
            norm_weight=w_norm,
            norm_eps=1e-6,
        )

    for dynamic, row_list in ((True, (3, 4, 19, 48)), (False, (1,))):
        torch.compiler.reset()
        counter = CompileCounterWithBackend("inductor")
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
                    norm_weight=nw,
                    norm_eps=1e-6,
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
        counter = CompileCounterWithBackend("inductor")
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
            norm_kw: dict[str, object] = {"norm_weight": nw, "norm_eps": 1e-6} if with_norm else {}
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
            norm_weight=cnw,
            norm_eps=1e-6,
        )
    torch.testing.assert_close(cres, cres_orig, rtol=0.0, atol=0.0)

    with pytest.raises(ValueError, match="residual_scale requires residual"):
        hc_prepare(cx_branch, cwd, cwu, residual_scale=crscale)
    with pytest.raises(ValueError, match="residual_aux requires residual"):
        hc_prepare(cx_stream, cwd, cwu, residual_aux=cx_stream)
    with pytest.raises(ValueError, match="residual_aux_gate requires residual_aux"):
        hc_prepare(
            cx_stream,
            cwd,
            cwu,
            residual=cres,
            residual_aux_gate=torch.ones(2, num_streams, dtype=torch.bfloat16),
        )
    with pytest.raises(ValueError, match="weight_offset requires weight"):
        hc_prepare(cx_stream, cwd, cwu, norm_weight_offset=1.0)
    with pytest.raises(ValueError, match="finite"):
        hc_prepare(cx_stream, cwd, cwu, norm_eps=float("nan"))
    with pytest.raises(ValueError, match="non-negative"):
        hc_prepare(cx_stream, cwd, cwu, norm_eps=-1e-5)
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
        norm_weight=mnw,
        norm_eps=1e-6,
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
            norm_weight=fnw,
            norm_eps=1e-6,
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
            x_stream, wd, wu, inject_weight=wi, residual=res_gpu, norm_weight=nw, norm_eps=1e-6
        )
        r2, ri2 = hc_prepare_reference(
            x_stream, wd, wu, inject_weight=wi, residual=res_ref, norm_weight=nw, norm_eps=1e-6
        )
        torch.testing.assert_close(o2, r2, rtol=rtol, atol=atol)
        torch.testing.assert_close(i2, ri2, rtol=rtol, atol=atol)
        torch.testing.assert_close(backing_gpu, backing_ref, rtol=1e-2, atol=1e-2)
