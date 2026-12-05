"""Contract, numerical, strided, compiler, and zero-spill tests for Hyper-Connections ops."""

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

from piper_kernels.ops import hc_gate_mix
from piper_kernels.ops._hyper_connections import triton as hc_triton
from piper_kernels.ops._hyper_connections.reference import hc_gate_mix_reference

hc_gate_mix_kernel = hc_triton.hc_gate_mix_kernel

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
