"""Contract, numerical, state-lifecycle, compiler, and zero-spill tests for causal_conv1d."""

from __future__ import annotations

import re
import sys

import pytest
import torch
import triton
from _nvidia_resources import compile_with_spill_stores
from torch._dynamo.testing import CompileCounterWithBackend
from torch.nn import functional as F  # noqa: N812
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from piper_kernels import causal_conv1d
from piper_kernels.ops import ConvActivation
from piper_kernels.ops._recurrent.reference import causal_conv1d_reference
from piper_kernels.ops._recurrent.triton_conv1d import (
    causal_conv1d_commit_state_kernel,
    causal_conv1d_prefill_kernel,
    causal_conv1d_step_kernel,
)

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


def _torch_conv1d_ground_truth(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    dilation: int,
    activation: ConvActivation,
) -> torch.Tensor:
    """Independent ``F.conv1d`` oracle for stateless causal depthwise convolution."""
    w = weight.squeeze(1) if weight.ndim == 3 else weight
    kernel_size = w.shape[1]
    left_pad = (kernel_size - 1) * dilation
    x_ncl = x.transpose(1, 2).float()
    if left_pad > 0:
        x_ncl = F.pad(x_ncl, (left_pad, 0))
    y_ncl = F.conv1d(
        x_ncl,
        w.unsqueeze(1).float(),
        None if bias is None else bias.float(),
        dilation=dilation,
        groups=x.shape[2],
    )
    if activation == "silu":
        y_ncl = F.silu(y_ncl)
    return y_ncl.transpose(1, 2).to(x.dtype)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize(
    ("kernel_size", "dilation", "activation", "with_bias", "weight_3d"),
    [
        pytest.param(4, 1, "silu", True, True, id="gdn-k4-d1-silu-bias"),
        pytest.param(4, 3, "none", False, False, id="ple-k4-d3-none"),
        pytest.param(1, 1, "silu", True, False, id="pointwise-k1-d1"),
        pytest.param(3, 5, "none", True, False, id="wide-k3-d5"),
    ],
)
@pytest.mark.parametrize("seq_len", [1, 4, 16, 64, 137])
def test_causal_conv1d_matches_torch_conv1d_and_reference(
    device: str,
    dtype: torch.dtype,
    kernel_size: int,
    dilation: int,
    activation: ConvActivation,
    with_bias: bool,
    weight_3d: bool,
    seq_len: int,
) -> None:
    torch.manual_seed(101 + seq_len + dilation * 7 + kernel_size)
    batch, channels = 2, 160
    x = torch.randn(batch, seq_len, channels, device=device, dtype=dtype)
    w = torch.randn(channels, kernel_size, device=device, dtype=dtype)
    w_arg = w.unsqueeze(1) if weight_3d else w
    bias = torch.randn(channels, device=device, dtype=dtype) if with_bias else None

    with torch.inference_mode():
        actual = causal_conv1d(x, w_arg, bias, dilation=dilation, activation=activation)
        ref = causal_conv1d_reference(x, w_arg, bias, dilation=dilation, activation=activation)
    expected = _torch_conv1d_ground_truth(x, w, bias, dilation=dilation, activation=activation)

    rtol, atol = _tolerance(dtype)
    torch.testing.assert_close(actual, ref, rtol=rtol, atol=atol)
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dilation", [1, 3], ids=["d1-gdn", "d3-ple"])
@pytest.mark.parametrize("activation", ["none", "silu"])
def test_causal_conv1d_streaming_and_readonly_verify_match_full_prefill(
    device: str,
    dilation: int,
    activation: ConvActivation,
) -> None:
    torch.manual_seed(202 + dilation)
    batch, total_len, channels, kernel_size = 3, 41, 192, 4
    state_len = (kernel_size - 1) * dilation
    dtype = torch.float32
    x_full = torch.randn(batch, total_len, channels, device=device, dtype=dtype)
    w = torch.randn(channels, kernel_size, device=device, dtype=dtype)
    bias = torch.randn(channels, device=device, dtype=dtype)

    with torch.inference_mode():
        full_state = torch.zeros(batch, state_len, channels, device=device, dtype=dtype)
        y_full = causal_conv1d(
            x_full, w, bias, dilation=dilation, activation=activation, conv_state=full_state
        )

        # 1. Prefill prefix (20) + token-by-token decode (21) must match full prefill.
        stream_state = torch.zeros_like(full_state)
        parts = [
            causal_conv1d(
                x_full[:, :20],
                w,
                bias,
                dilation=dilation,
                activation=activation,
                conv_state=stream_state,
            )
        ]
        for t in range(20, total_len):
            parts.append(
                causal_conv1d(
                    x_full[:, t : t + 1],
                    w,
                    bias,
                    dilation=dilation,
                    activation=activation,
                    conv_state=stream_state,
                )
            )
        y_stream = torch.cat(parts, dim=1)
        torch.testing.assert_close(y_stream, y_full, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(stream_state, full_state, rtol=1e-5, atol=1e-5)

        # 2. commit=False evaluates read-only and leaves shift-buffer conv_state bitwise untouched.
        ro_state = torch.zeros_like(full_state)
        _ = causal_conv1d(
            x_full[:, :20], w, bias, dilation=dilation, activation=activation, conv_state=ro_state
        )
        committed_before_verify = ro_state.clone()
        y_verify = causal_conv1d(
            x_full[:, 20:24],
            w,
            bias,
            dilation=dilation,
            activation=activation,
            conv_state=ro_state,
            commit=False,
        )
        assert torch.equal(ro_state, committed_before_verify)
        torch.testing.assert_close(y_verify, y_full[:, 20:24], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("seq_len", [1, 4, 37])
def test_causal_conv1d_state_indices_strided_x_and_guard_slots(
    device: str,
    seq_len: int,
) -> None:
    torch.manual_seed(303 + seq_len)
    batch, channels, kernel_size, dilation = 3, 128, 4, 3
    state_len = (kernel_size - 1) * dilation
    # Exercise non-contiguous [B, C, T].transpose(1, 2) view (even at T=1 via wider backing)
    # plus fp32 weight with bf16 activations.
    x_nct = torch.randn(batch, channels, max(seq_len, 2), device=device, dtype=torch.bfloat16)
    x = x_nct.transpose(1, 2)[:, :seq_len, :]
    assert not x.is_contiguous()
    w = torch.randn(channels, kernel_size, device=device, dtype=torch.float32)

    pool = torch.randn(6, state_len, channels, device=device, dtype=torch.bfloat16)
    pool_ref = pool.clone()
    # Include slot 0 paired with negative (-1) and out-of-bounds (9) skipped slots.
    state_indices = torch.tensor([0, -1, 4], device=device, dtype=torch.int32)
    guard_slots = (1, 2, 3, 5)
    guard_before = {slot: pool[slot].clone() for slot in guard_slots}

    with torch.inference_mode():
        actual = causal_conv1d(
            x,
            w,
            dilation=dilation,
            activation="silu",
            conv_state=pool,
            state_indices=state_indices,
            commit=True,
        )
        expected = causal_conv1d_reference(
            x,
            w,
            dilation=dilation,
            activation="silu",
            conv_state=pool_ref,
            state_indices=state_indices,
            commit=True,
        )

    torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)
    assert torch.equal(pool, pool_ref)
    for slot, before in guard_before.items():
        assert torch.equal(pool[slot], before)


@pytest.mark.parametrize("device", _DEVICES)
def test_causal_conv1d_opcheck_meta_and_empty_edges(device: str) -> None:
    batch, channels, kernel_size, dilation = 2, 64, 4, 3
    state_len = (kernel_size - 1) * dilation
    x = torch.randn(batch, 5, channels, device=device, dtype=torch.bfloat16)
    w = torch.randn(channels, kernel_size, device=device, dtype=torch.bfloat16)
    bias = torch.randn(channels, device=device, dtype=torch.bfloat16)
    state = torch.randn(batch, state_len, channels, device=device, dtype=torch.bfloat16)

    op = torch.ops.piper_kernels.causal_conv1d.default
    with torch.inference_mode():
        torch.library.opcheck(op, (x, w, bias, dilation, "silu", None, None, True))
        torch.library.opcheck(op, (x, w, bias, dilation, "none", state.clone(), None, True))
        torch.library.opcheck(op, (x, w, None, dilation, "silu", state.clone(), None, False))

        # Empty batch, empty seq_len, and empty 0-slot pool.
        out_b0 = causal_conv1d(torch.empty((0, 4, channels), device=device, dtype=x.dtype), w)
        assert out_b0.shape == (0, 4, channels)
        out_t0 = causal_conv1d(torch.empty((batch, 0, channels), device=device, dtype=x.dtype), w)
        assert out_t0.shape == (batch, 0, channels)
        empty_pool = torch.empty((0, state_len, channels), device=device, dtype=x.dtype)
        skip_idx = torch.tensor([-1, 0], device=device, dtype=torch.int32)
        out_empty_aux = causal_conv1d(
            x,
            w,
            dilation=dilation,
            conv_state=empty_pool,
            state_indices=skip_idx,
        )
        ref_empty_aux = causal_conv1d_reference(
            x,
            w,
            dilation=dilation,
            conv_state=empty_pool,
            state_indices=skip_idx,
        )
        torch.testing.assert_close(out_empty_aux, ref_empty_aux, rtol=1e-2, atol=1e-2)

    # Meta device shape/dtype propagation.
    meta_x = torch.empty((2, 7, channels), device="meta", dtype=torch.bfloat16)
    meta_w = torch.empty((channels, kernel_size), device="meta", dtype=torch.bfloat16)
    meta_s = torch.empty((2, state_len, channels), device="meta", dtype=torch.bfloat16)
    meta_y = causal_conv1d(meta_x, meta_w, dilation=dilation, conv_state=meta_s)
    assert meta_y.device.type == "meta"
    assert meta_y.shape == (2, 7, channels)
    assert meta_y.dtype is torch.bfloat16


@pytest.mark.parametrize("device", _DEVICES)
def test_causal_conv1d_compile_fullgraph_dynamic(device: str) -> None:
    torch.compiler.reset()
    channels, kernel_size, dilation = 128, 4, 3
    state_len = (kernel_size - 1) * dilation
    w = torch.randn(channels, kernel_size, device=device, dtype=torch.bfloat16)
    bias = torch.randn(channels, device=device, dtype=torch.bfloat16)

    def run(inp: torch.Tensor, st: torch.Tensor) -> torch.Tensor:
        return causal_conv1d(inp, w, bias, dilation=dilation, activation="silu", conv_state=st)

    backend = "inductor" if device == "cuda" else "aot_eager"
    counter = CompileCounterWithBackend(backend)
    compiled = torch.compile(run, backend=counter, fullgraph=True, dynamic=True)

    with torch.no_grad():
        for seq_len in (5, 19):
            x = torch.randn(2, seq_len, channels, device=device, dtype=torch.bfloat16)
            st_c = torch.randn(2, state_len, channels, device=device, dtype=torch.bfloat16)
            st_r = st_c.clone()
            y_c = compiled(x, st_c)
            y_r = causal_conv1d_reference(
                x, w, bias, dilation=dilation, activation="silu", conv_state=st_r
            )
            torch.testing.assert_close(y_c, y_r, rtol=1e-2, atol=1e-2)
            assert torch.equal(st_c, st_r)
    assert counter.frame_count == 1


@pytest.mark.gpu
@_gpu
def test_causal_conv1d_cudagraph_and_noncurrent_device() -> None:
    batch, channels, kernel_size, dilation = 2, 160, 4, 3
    state_len = (kernel_size - 1) * dilation
    w = torch.randn(channels, kernel_size, device="cuda", dtype=torch.bfloat16)
    bias = torch.randn(channels, device="cuda", dtype=torch.bfloat16)

    static_x = torch.randn(batch, 4, channels, device="cuda", dtype=torch.bfloat16)
    static_state = torch.randn(batch, state_len, channels, device="cuda", dtype=torch.bfloat16)

    with torch.inference_mode():
        # Warmup before capture.
        _ = causal_conv1d(
            static_x,
            w,
            bias,
            dilation=dilation,
            activation="silu",
            conv_state=static_state.clone(),
            commit=True,
        )
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            cg_out = causal_conv1d(
                static_x,
                w,
                bias,
                dilation=dilation,
                activation="silu",
                conv_state=static_state,
                commit=True,
            )

        # Replay with fresh inputs and updated initial state.
        new_x = torch.randn_like(static_x)
        init_state = torch.randn_like(static_state)
        ref_state = init_state.clone()
        static_x.copy_(new_x)
        static_state.copy_(init_state)
        graph.replay()
        torch.cuda.synchronize()

        ref_out = causal_conv1d_reference(
            new_x,
            w,
            bias,
            dilation=dilation,
            activation="silu",
            conv_state=ref_state,
            commit=True,
        )
        torch.testing.assert_close(cg_out, ref_out, rtol=1e-2, atol=1e-2)
        assert torch.equal(static_state, ref_state)

    if torch.cuda.device_count() >= 2:
        with torch.cuda.device(0):
            dev1 = torch.device("cuda", 1)
            x1 = torch.randn(2, 4, channels, device=dev1, dtype=torch.bfloat16)
            w1 = torch.randn(channels, kernel_size, device=dev1, dtype=torch.bfloat16)
            s1 = torch.randn(2, state_len, channels, device=dev1, dtype=torch.bfloat16)
            s1_ref = s1.clone()
            with torch.inference_mode():
                y1 = causal_conv1d(x1, w1, dilation=dilation, activation="silu", conv_state=s1)
                y1_ref = causal_conv1d_reference(
                    x1, w1, dilation=dilation, activation="silu", conv_state=s1_ref
                )
            assert torch.cuda.current_device() == 0
            assert y1.device == dev1
            torch.testing.assert_close(y1, y1_ref, rtol=1e-2, atol=1e-2)
            assert torch.equal(s1, s1_ref)


def test_causal_conv1d_validation_meta_and_cpu_rejection() -> None:
    x = torch.randn(2, 4, 64)
    w = torch.randn(64, 4)
    state = torch.randn(2, 3, 64)
    state_before = state.clone()
    version_before = state._version

    with pytest.raises(TypeError, match=r"torch\.Tensor"):
        causal_conv1d([1.0], w)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="dilation"):
        causal_conv1d(x, w, dilation=0, conv_state=state)
    with pytest.raises(ValueError, match="activation"):
        causal_conv1d(x, w, activation="gelu", conv_state=state)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="state_indices requires conv_state"):
        causal_conv1d(x, w, state_indices=torch.zeros(2, dtype=torch.int32))
    with pytest.raises(ValueError, match="overlap"):
        causal_conv1d(state, w, conv_state=state)
    with pytest.raises(RuntimeError, match="autograd"):
        causal_conv1d(x.clone().requires_grad_(True), w, conv_state=state)
    # Inference-mode state cannot be mutated outside inference_mode.
    with torch.inference_mode():
        inf_state = torch.zeros(2, 3, 64)
    with pytest.raises(RuntimeError, match="InferenceMode"):
        causal_conv1d(x, w, conv_state=inf_state)

    # CPU runtime execution is rejected before mutating conv_state.
    with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
        causal_conv1d(x, w, conv_state=state)
    assert torch.equal(state, state_before)
    assert state._version == version_before

    # Meta device shape/dtype propagation runs without a GPU.
    meta_x = torch.empty((2, 7, 64), device="meta", dtype=torch.bfloat16)
    meta_w = torch.empty((64, 4), device="meta", dtype=torch.bfloat16)
    meta_s = torch.empty((2, 9, 64), device="meta", dtype=torch.bfloat16)
    meta_y = causal_conv1d(meta_x, meta_w, dilation=3, conv_state=meta_s)
    assert meta_y.device.type == "meta"
    assert meta_y.shape == (2, 7, 64)
    assert meta_y.dtype is torch.bfloat16


@pytest.mark.parametrize("device", _DEVICES)
def test_causal_conv1d_prefill_large_batch(device: str) -> None:
    """Batch sizes > 65,535 stay valid on CUDA by flattening prefill onto gridDim.x."""
    gen = torch.Generator(device="cpu").manual_seed(911)
    x = torch.randn((65536, 17, 1), generator=gen, dtype=torch.bfloat16).to(device)
    w = torch.randn((1, 4), generator=gen, dtype=torch.bfloat16).to(device)
    state = torch.randn((65536, 3, 1), generator=gen, dtype=torch.bfloat16).to(device)

    ref_state = state.clone()
    ref_y = causal_conv1d_reference(x, w, conv_state=ref_state, activation="silu", commit=True)
    got_y = causal_conv1d(x, w, conv_state=state, activation="silu", commit=True)

    atol, rtol = _tolerance(torch.bfloat16)
    torch.testing.assert_close(got_y, ref_y, atol=atol, rtol=rtol)
    torch.testing.assert_close(state, ref_state, atol=atol, rtol=rtol)


def _assert_zero_spills(
    kernel: object,
    signature: dict[str, str],
    constexprs: dict[str, object],
    target: GPUTarget,
    *,
    num_warps: int,
) -> None:
    source = ASTSource(kernel, signature, constexprs=constexprs)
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


@pytest.mark.parametrize(
    "target",
    [
        *[GPUTarget("cuda", arch, 32) for arch in (80, 120)],
        *[pytest.param(GPUTarget("hip", arch, 32), marks=_HIP) for arch in ("gfx1200", "gfx1201")],
    ],
    ids=lambda t: f"{t.backend}-{t.arch}",
)
def test_causal_conv1d_kernels_compile_zero_spills(target: GPUTarget) -> None:
    common_sig = {
        "x_ptr": "*bf16",
        "w_ptr": "*bf16",
        "bias_ptr": "*bf16",
        "state_ptr": "*bf16",
        "cpos_ptr": "*i32",
        "state_idx_ptr": "*i32",
        "y_ptr": "*bf16",
        "seq_len": "i32",
        "channels": "i32",
        "kernel_size": "i32",
        "dilation": "i32",
        "state_len": "i32",
        "ring_size": "i32",
        "num_slots": "i32",
        "stride_xb": "i64",
        "stride_xt": "i64",
        "stride_xc": "i64",
        "stride_wc": "i64",
        "stride_wk": "i64",
        "stride_bias": "i64",
        "stride_sb": "i64",
        "stride_st": "i64",
        "stride_sc": "i64",
        "stride_cp": "i64",
        "stride_si": "i64",
        "stride_yb": "i64",
        "stride_yt": "i64",
        "stride_yc": "i64",
    }
    for has_ring_pos, pow2_ring in ((False, False), (True, True), (True, False)):
        _assert_zero_spills(
            causal_conv1d_step_kernel,
            common_sig,
            {
                "has_bias": True,
                "apply_silu": True,
                "has_state": True,
                "has_ring_pos": has_ring_pos,
                "pow2_ring": pow2_ring,
                "has_state_indices": True,
                "commit_x": True,
                "block_c": 128,
            },
            target,
            num_warps=4,
        )
    for prefill_block_c in (64, 128):
        for has_ring_pos in (False, True):
            _assert_zero_spills(
                causal_conv1d_prefill_kernel,
                common_sig,
                {
                    "has_bias": True,
                    "apply_silu": True,
                    "has_state": True,
                    "has_ring_pos": has_ring_pos,
                    "pow2_ring": has_ring_pos,
                    "has_state_indices": True,
                    "block_t": 16,
                    "block_c": prefill_block_c,
                },
                target,
                num_warps=4,
            )
    excluded = {
        "w_ptr",
        "bias_ptr",
        "y_ptr",
        "kernel_size",
        "dilation",
        "stride_wc",
        "stride_wk",
        "stride_bias",
        "stride_yb",
        "stride_yt",
        "stride_yc",
    }
    commit_sig = {k: v for k, v in common_sig.items() if k not in excluded}
    for has_ring_pos in (False, True):
        _assert_zero_spills(
            causal_conv1d_commit_state_kernel,
            commit_sig,
            {
                "has_ring_pos": has_ring_pos,
                "pow2_ring": has_ring_pos,
                "has_state_indices": True,
                "block_c": 128,
            },
            target,
            num_warps=4,
        )


def test_causal_conv1d_ring_validation_and_meta() -> None:
    x = torch.randn(2, 1, 16, dtype=torch.bfloat16)
    w = torch.randn(16, 4, dtype=torch.bfloat16)
    pos = torch.tensor([0, 3], dtype=torch.int32)

    with pytest.raises(ValueError, match="conv_state_pos requires conv_state"):
        causal_conv1d(x, w, conv_state_pos=pos)

    with pytest.raises(ValueError, match="ring_size >= 4"):
        causal_conv1d(
            x,
            w,
            conv_state=torch.zeros(2, 3, 16, dtype=torch.bfloat16),
            conv_state_pos=pos,
        )

    with pytest.raises(ValueError, match="conv_state_pos must have dtype int32"):
        causal_conv1d(
            x,
            w,
            conv_state=torch.zeros(2, 4, 16, dtype=torch.bfloat16),
            conv_state_pos=pos.to(torch.int64),
        )

    # Meta tracing accepts ring conv_state + conv_state_pos cleanly.
    meta_out = causal_conv1d(
        torch.empty((2, 7, 16), device="meta", dtype=torch.bfloat16),
        torch.empty((16, 4), device="meta", dtype=torch.bfloat16),
        conv_state=torch.empty((2, 4, 16), device="meta", dtype=torch.bfloat16),
        conv_state_pos=torch.empty((2,), device="meta", dtype=torch.int32),
    )
    assert meta_out.shape == (2, 7, 16)
    assert meta_out.device.type == "meta"


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    ("dilation", "ring_size", "activation"),
    [(1, 4, "silu"), (1, 5, "none"), (3, 10, "silu")],
)
def test_causal_conv1d_ring_buffer_prefill_decode_and_opcheck(
    device: str,
    dilation: int,
    ring_size: int,
    activation: str,
) -> None:
    torch.manual_seed(910 + dilation * 10 + ring_size)
    batch, channels, kernel_size = 3, 192, 4
    w = torch.randn(channels, kernel_size, device=device, dtype=torch.bfloat16) * 0.2
    bias = torch.randn(channels, device=device, dtype=torch.bfloat16) * 0.05

    # Full sequence split into prefill (T=23) + 6 M=1 decode steps, using indexed slots
    # including an out-of-range guard slot (-1) and untouched pool slots.
    x_full = torch.randn(batch, 29, channels, device=device, dtype=torch.bfloat16) * 0.5
    pool = torch.zeros(5, ring_size, channels, device=device, dtype=torch.bfloat16)
    pool[1].fill_(3.25)  # sentinel untouched slot
    pool_ref = pool.clone()
    state_indices = torch.tensor([2, -1, 4], device=device, dtype=torch.int32)
    pos = torch.tensor([0, 7, 11], device=device, dtype=torch.int32)

    with torch.inference_mode():
        y_pre = causal_conv1d(
            x_full[:, :23],
            w,
            bias,
            dilation=dilation,
            activation=activation,  # type: ignore[arg-type]
            conv_state=pool,
            conv_state_pos=pos,
            state_indices=state_indices,
        )
        y_pre_ref = causal_conv1d_reference(
            x_full[:, :23],
            w,
            bias,
            dilation=dilation,
            activation=activation,  # type: ignore[arg-type]
            conv_state=pool_ref,
            conv_state_pos=pos,
            state_indices=state_indices,
        )
        torch.testing.assert_close(y_pre, y_pre_ref, rtol=1e-2, atol=1e-2)
        assert torch.equal(pool, pool_ref)

        step_pos = pos + 23
        ys_dec = []
        ys_dec_ref = []
        for t in range(23, 29):
            ys_dec.append(
                causal_conv1d(
                    x_full[:, t : t + 1],
                    w,
                    bias,
                    dilation=dilation,
                    activation=activation,  # type: ignore[arg-type]
                    conv_state=pool,
                    conv_state_pos=step_pos,
                    state_indices=state_indices,
                )
            )
            ys_dec_ref.append(
                causal_conv1d_reference(
                    x_full[:, t : t + 1],
                    w,
                    bias,
                    dilation=dilation,
                    activation=activation,  # type: ignore[arg-type]
                    conv_state=pool_ref,
                    conv_state_pos=step_pos,
                    state_indices=state_indices,
                )
            )
            step_pos = step_pos + 1

        y_cat = torch.cat([y_pre, *ys_dec], dim=1)
        y_ref_cat = torch.cat([y_pre_ref, *ys_dec_ref], dim=1)
        torch.testing.assert_close(y_cat, y_ref_cat, rtol=1e-2, atol=1e-2)
        assert torch.equal(pool, pool_ref)
        assert torch.equal(pool[1], torch.full_like(pool[1], 3.25))

        # Valid in-range rows (0 and 2) must match stateless full-sequence conv1d!
        y_stateless = causal_conv1d(
            x_full,
            w,
            bias,
            dilation=dilation,
            activation=activation,  # type: ignore[arg-type]
        )
        torch.testing.assert_close(y_cat[0], y_stateless[0], rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(y_cat[2], y_stateless[2], rtol=1e-2, atol=1e-2)

        # Ring-mode commit=False leaves conv_state bitwise untouched.
        pool_before = pool.clone()
        y_ro = causal_conv1d(
            x_full[:, :4],
            w,
            bias,
            dilation=dilation,
            activation=activation,  # type: ignore[arg-type]
            conv_state=pool,
            conv_state_pos=step_pos,
            state_indices=state_indices,
            commit=False,
        )
        y_ro_ref = causal_conv1d_reference(
            x_full[:, :4],
            w,
            bias,
            dilation=dilation,
            activation=activation,  # type: ignore[arg-type]
            conv_state=pool_ref,
            conv_state_pos=step_pos,
            state_indices=state_indices,
            commit=False,
        )
        torch.testing.assert_close(y_ro, y_ro_ref, rtol=1e-2, atol=1e-2)
        assert torch.equal(pool, pool_before)
        assert torch.equal(pool, pool_ref)

        if dilation == 1 and ring_size == 4:
            op = torch.ops.piper_kernels.causal_conv1d.default
            torch.library.opcheck(
                op,
                (
                    x_full[:, :1],
                    w,
                    bias,
                    dilation,
                    activation,
                    pool.clone(),
                    state_indices,
                    True,
                    step_pos,
                ),
            )


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    ("dilation", "ring_size", "verify_len"),
    [
        pytest.param(1, 8, 4, id="gdn-d1-ring8-v4"),
        pytest.param(1, 16, 6, id="gdn-d1-ring16-v6"),
        pytest.param(1, 9, 5, id="gdn-d1-nonpow2-ring9-v5"),
        pytest.param(3, 16, 6, id="ple-d3-ring16-v6"),
        pytest.param(1, 24, 18, id="prefill-path-d1-ring24-v18"),
    ],
)
def test_causal_conv1d_speculative_ring_prefix_commit(
    device: str,
    dilation: int,
    ring_size: int,
    verify_len: int,
) -> None:
    """Wide rings (ring_size >= state_len + V) preserve every prefix 0..V via pos += n_acc."""
    torch.manual_seed(960 + dilation * 31 + ring_size * 7 + verify_len)
    batch, channels, kernel_size = 5, 192, 4
    state_len = (kernel_size - 1) * dilation
    prefill_len = 14
    total_len = prefill_len + 3 * verify_len + 4
    dtype = torch.float32

    x_full = torch.randn(batch, total_len, channels, device=device, dtype=dtype) * 0.5
    w = torch.randn(channels, kernel_size, device=device, dtype=dtype) * 0.2
    bias = torch.randn(channels, device=device, dtype=dtype) * 0.05

    pool = torch.zeros(6, ring_size, channels, device=device, dtype=dtype)
    pool[3].fill_(7.5)  # sentinel untouched slot
    pool_ref = pool.clone()
    # Include a negative guard slot (-1) alongside active pooled slots.
    state_indices = torch.tensor([0, 2, -1, 4, 5], device=device, dtype=torch.int32)
    base_pos = torch.tensor([0, 3, 5, ring_size - 1, 11], device=device, dtype=torch.int32)

    with torch.inference_mode():
        y_stateless = causal_conv1d(x_full, w, bias, dilation=dilation, activation="silu")

        # Prefill prefix into the ring (exercises both step and prefill/commit paths).
        y_pre = causal_conv1d(
            x_full[:, :prefill_len],
            w,
            bias,
            dilation=dilation,
            activation="silu",
            conv_state=pool,
            conv_state_pos=base_pos,
            state_indices=state_indices,
            commit=True,
        )
        y_pre_ref = causal_conv1d_reference(
            x_full[:, :prefill_len],
            w,
            bias,
            dilation=dilation,
            activation="silu",
            conv_state=pool_ref,
            conv_state_pos=base_pos,
            state_indices=state_indices,
            commit=True,
        )
        torch.testing.assert_close(y_pre, y_pre_ref, rtol=1e-5, atol=1e-5)
        assert torch.equal(pool, pool_ref)

        cur_pos = base_pos + prefill_len
        cursors = [prefill_len] * batch

        # Three speculative verify rounds with ragged per-row acceptance covering n_acc=0,
        # n_acc=1 (<= V - state_len, the classic prefix-drop edge), n_acc=2, and n_acc=V.
        rounds = [
            [1, 0, 2, min(2, verify_len), verify_len],
            [min(3, verify_len), 1, 0, verify_len, 1],
            [0, verify_len, 1, 1, min(2, verify_len)],
        ]
        for r_idx, accepted in enumerate(rounds):
            # Strided non-contiguous view of a wider backing buffer (mirrors packed in_proj).
            backing = torch.full(
                (batch, verify_len, channels + 64),
                1e4 if r_idx % 2 == 0 else -1e4,
                device=device,
                dtype=dtype,
            )
            draft = backing[:, :, :channels]
            for b, acc in enumerate(accepted):
                if acc > 0:
                    draft[b, :acc] = x_full[b, cursors[b] : cursors[b] + acc]

            # Snapshot prior history slots to confirm speculative writes never overwrite them.
            prev_hist: dict[int, torch.Tensor] = {}
            for b, slot in enumerate(state_indices.tolist()):
                if 0 <= slot < pool.shape[0]:
                    p = int(cur_pos[b].item())
                    hist_idx = [(p - state_len + s) % ring_size for s in range(state_len)]
                    prev_hist[b] = pool[slot, hist_idx].clone()

            y_v = causal_conv1d(
                draft,
                w,
                bias,
                dilation=dilation,
                activation="silu",
                conv_state=pool,
                conv_state_pos=cur_pos,
                state_indices=state_indices,
                commit=True,
            )
            y_v_ref = causal_conv1d_reference(
                draft,
                w,
                bias,
                dilation=dilation,
                activation="silu",
                conv_state=pool_ref,
                conv_state_pos=cur_pos,
                state_indices=state_indices,
                commit=True,
            )
            torch.testing.assert_close(y_v, y_v_ref, rtol=1e-4, atol=1e-4)
            assert torch.equal(pool, pool_ref)

            for b, (acc, slot) in enumerate(zip(accepted, state_indices.tolist(), strict=True)):
                if 0 <= slot < pool.shape[0]:
                    p = int(cur_pos[b].item())
                    hist_idx = [(p - state_len + s) % ring_size for s in range(state_len)]
                    assert torch.equal(pool[slot, hist_idx], prev_hist[b])
                    if acc > 0:
                        torch.testing.assert_close(
                            y_v[b, :acc],
                            y_stateless[b, cursors[b] : cursors[b] + acc],
                            rtol=1e-5,
                            atol=1e-5,
                        )
                cursors[b] += acc

            # Commit arbitrary accepted prefixes simply by advancing conv_state_pos += n_acc.
            cur_pos = cur_pos + torch.tensor(accepted, device=device, dtype=torch.int32)

        # Untouched sentinel slot stays bitwise intact.
        assert torch.equal(pool[3], torch.full_like(pool[3], 7.5))

        # Final 1-token decode step verifies all committed histories match full stateless conv.
        tail = torch.stack([x_full[b, cursors[b] : cursors[b] + 1] for b in range(batch)], dim=0)
        y_tail = causal_conv1d(
            tail,
            w,
            bias,
            dilation=dilation,
            activation="silu",
            conv_state=pool,
            conv_state_pos=cur_pos,
            state_indices=state_indices,
            commit=True,
        )
        for b, slot in enumerate(state_indices.tolist()):
            if 0 <= slot < pool.shape[0]:
                torch.testing.assert_close(
                    y_tail[b, 0], y_stateless[b, cursors[b]], rtol=1e-5, atol=1e-5
                )


@pytest.mark.gpu
@_gpu
def test_causal_conv1d_speculative_ring_cudagraph_and_compile() -> None:
    """Speculative ring commit replays cleanly in CUDA Graphs and dynamic torch.compile."""
    torch.compiler.reset()
    torch.manual_seed(985)
    batch, channels, kernel_size, dilation, ring_size = 2, 128, 4, 1, 16
    w = torch.randn(channels, kernel_size, device="cuda", dtype=torch.bfloat16) * 0.2
    bias = torch.randn(channels, device="cuda", dtype=torch.bfloat16) * 0.05

    def _run(inp: torch.Tensor, ring: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        return causal_conv1d(
            inp,
            w,
            bias,
            dilation=dilation,
            activation="silu",
            conv_state=ring,
            conv_state_pos=pos,
            commit=True,
        )

    counter = CompileCounterWithBackend("inductor")
    compiled = torch.compile(_run, backend=counter, fullgraph=True, dynamic=True)
    with torch.no_grad():
        for seq_len in (5, 7):
            x = torch.randn(batch, seq_len, channels, device="cuda", dtype=torch.bfloat16) * 0.3
            ring_c = torch.randn(batch, ring_size, channels, device="cuda", dtype=torch.bfloat16)
            ring_r = ring_c.clone()
            pos = torch.tensor([2, 13], device="cuda", dtype=torch.int32)
            y_c = compiled(x, ring_c, pos)
            y_r = causal_conv1d_reference(
                x,
                w,
                bias,
                dilation=dilation,
                activation="silu",
                conv_state=ring_r,
                conv_state_pos=pos,
                commit=True,
            )
            torch.testing.assert_close(y_c, y_r, rtol=1e-2, atol=1e-2)
            assert torch.equal(ring_c, ring_r)
    assert counter.frame_count == 1

    # CUDA Graph replay with device-side pos += n_acc between speculative rounds.
    with torch.inference_mode():
        static_x = torch.zeros(batch, 6, channels, device="cuda", dtype=torch.bfloat16)
        static_ring = torch.randn(batch, ring_size, channels, device="cuda", dtype=torch.bfloat16)
        static_pos = torch.tensor([1, 14], device="cuda", dtype=torch.int32)
        static_out = torch.empty_like(static_x)
        init_ring, init_pos = static_ring.clone(), static_pos.clone()

        _run(static_x, static_ring, static_pos)
        static_ring.copy_(init_ring)
        static_pos.copy_(init_pos)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_out.copy_(_run(static_x, static_ring, static_pos))
        static_ring.copy_(init_ring)
        static_pos.copy_(init_pos)

        ref_ring, ref_pos = init_ring.clone(), init_pos.clone()
        for step, n_acc in enumerate(([1, 0], [2, 6], [4, 1])):
            torch.manual_seed(990 + step)
            static_x.copy_(torch.randn_like(static_x) * 0.3)
            graph.replay()
            ref_out = causal_conv1d_reference(
                static_x,
                w,
                bias,
                dilation=dilation,
                activation="silu",
                conv_state=ref_ring,
                conv_state_pos=ref_pos,
                commit=True,
            )
            torch.testing.assert_close(static_out, ref_out, rtol=1e-2, atol=1e-2)
            assert torch.equal(static_ring, ref_ring)
            delta = torch.tensor(n_acc, device="cuda", dtype=torch.int32)
            static_pos.add_(delta)
            ref_pos.add_(delta)
