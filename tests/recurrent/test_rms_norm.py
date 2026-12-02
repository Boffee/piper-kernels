"""Contract, numerical, strided, compiler, and zero-spill tests for generalized rms_norm."""

from __future__ import annotations

import re
import sys

import pytest
import torch
import triton
from _accelerators import run_without_triton
from _nvidia_resources import compile_with_spill_stores
from torch._dynamo.testing import CompileCounterWithBackend
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from piper_kernels import rms_norm
from piper_kernels.recurrent.reference import NormGateType, rms_norm_reference
from piper_kernels.recurrent.triton_norm import rms_norm_kernel

_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm")
_HIP = pytest.mark.skipif(sys.platform != "linux", reason="HIP compiler is Linux-only")

_DEVICES = [
    "cpu",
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


@pytest.mark.gpu
@_gpu
def test_rms_norm_cudagraph_and_noncurrent_device() -> None:
    shape = (2, 4, 48, 128)
    w = torch.randn(128, device="cuda", dtype=torch.bfloat16)
    static_x = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    static_g = torch.randn(shape, device="cuda", dtype=torch.bfloat16)

    with torch.inference_mode():
        _ = rms_norm(static_x, w, gate=static_g, gate_type="sigmoid")
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            cg_out = rms_norm(static_x, w, gate=static_g, gate_type="sigmoid")

        new_x = torch.randn_like(static_x)
        new_g = torch.randn_like(static_g)
        static_x.copy_(new_x)
        static_g.copy_(new_g)
        graph.replay()
        torch.cuda.synchronize()
        ref = rms_norm_reference(new_x, w, gate=new_g, gate_type="sigmoid")
        torch.testing.assert_close(cg_out, ref, rtol=1e-2, atol=1e-2)

    if torch.cuda.device_count() >= 2:
        with torch.cuda.device(0):
            dev1 = torch.device("cuda", 1)
            x1 = torch.randn(shape, device=dev1, dtype=torch.bfloat16)
            g1 = torch.randn(shape, device=dev1, dtype=torch.bfloat16)
            w1 = torch.randn(128, device=dev1, dtype=torch.bfloat16)
            with torch.inference_mode():
                y1 = rms_norm(x1, w1, gate=g1, gate_type="silu")
                y1_ref = rms_norm_reference(x1, w1, gate=g1, gate_type="silu")
            assert torch.cuda.current_device() == 0
            assert y1.device == dev1
            torch.testing.assert_close(y1, y1_ref, rtol=1e-2, atol=1e-2)


def test_rms_norm_autograd_meta_empty_validation_and_triton_free() -> None:
    x = torch.randn(2, 4, 64, dtype=torch.float32, requires_grad=True)
    w = torch.randn(64, dtype=torch.float32, requires_grad=True)
    g = torch.randn(2, 4, 64, dtype=torch.float32, requires_grad=True)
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

    # Meta and empty tensor edges (non-grad).
    meta_y = rms_norm(torch.empty((2, 3, 128), device="meta", dtype=torch.bfloat16))
    assert meta_y.device.type == "meta"
    assert meta_y.shape == (2, 3, 128)
    assert not meta_y.requires_grad
    empty_y = rms_norm(torch.empty((2, 0, 128), dtype=torch.bfloat16))
    assert empty_y.shape == (2, 0, 128)
    assert not empty_y.requires_grad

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

    run_without_triton(
        "import torch; from piper_kernels import rms_norm; "
        "g = torch.randn(2, 32); "
        "y = rms_norm(torch.randn(2, 32), torch.ones(32), gate=g, gate_type='sigmoid'); "
        "assert y.shape == (2, 32)"
    )


def test_rms_norm_empty_and_meta_autograd_connectivity() -> None:
    for fn in (rms_norm, rms_norm_reference):
        x_e = torch.empty((0, 64), dtype=torch.bfloat16, requires_grad=True)
        w_e = torch.randn(64, dtype=torch.float32, requires_grad=True)
        g_e = torch.empty((0, 64), dtype=torch.bfloat16, requires_grad=True)
        y_e = fn(x_e, w_e, gate=g_e, gate_type="sigmoid")
        assert y_e.requires_grad
        assert y_e.grad_fn is not None
        y_e.sum().backward()
        assert x_e.grad is not None
        assert x_e.grad.shape == (0, 64)
        assert w_e.grad is not None
        torch.testing.assert_close(w_e.grad, torch.zeros_like(w_e))
        assert g_e.grad is not None
        assert g_e.grad.shape == (0, 64)

    # Frozen empty input with trainable weight only, and zero hidden_dim.
    w_only = torch.randn(64, dtype=torch.float32, requires_grad=True)
    y_w = rms_norm(torch.empty((0, 64), dtype=torch.float32), w_only)
    assert y_w.requires_grad
    assert y_w.grad_fn is not None
    y_w.sum().backward()
    assert w_only.grad is not None
    torch.testing.assert_close(w_only.grad, torch.zeros_like(w_only))

    x_d0 = torch.empty((2, 0), dtype=torch.float32, requires_grad=True)
    w_d0 = torch.empty((0,), dtype=torch.float32, requires_grad=True)
    y_d0 = rms_norm(x_d0, w_d0)
    assert y_d0.requires_grad
    y_d0.sum().backward()
    assert x_d0.grad is not None
    assert x_d0.grad.shape == (2, 0)
    assert w_d0.grad is not None
    assert w_d0.grad.shape == (0,)

    for meta_shape in ((2, 3, 64), (0, 64)):
        mx = torch.empty(meta_shape, device="meta", dtype=torch.float32, requires_grad=True)
        mw = torch.empty((64,), device="meta", dtype=torch.float32, requires_grad=True)
        my = rms_norm(mx, mw)
        assert my.device.type == "meta"
        assert my.shape == meta_shape
        assert my.requires_grad
        assert my.grad_fn is not None


@pytest.mark.parametrize(
    ("single_pass", "block_d", "num_warps"),
    [
        pytest.param(True, 128, 2, id="single-pass-d128"),
        pytest.param(False, 1024, 4, id="two-pass-wide"),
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
) -> None:
    sig = {
        "x_ptr": "*bf16",
        "w_ptr": "*bf16",
        "gate_ptr": "*bf16",
        "y_ptr": "*bf16",
        "hidden_dim": "i32",
        "n1": "i64",
        "n2": "i64",
        "sx0": "i64",
        "sx1": "i64",
        "sx2": "i64",
        "sw": "i64",
        "sg0": "i64",
        "sg1": "i64",
        "sg2": "i64",
        "sy_row": "i64",
        "eps": "fp32",
        "weight_offset": "fp32",
    }
    constexprs: dict[str, object] = {
        "is_2d_strided": False,
        "has_weight": True,
        "has_weight_offset": True,
        "has_gate": True,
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
