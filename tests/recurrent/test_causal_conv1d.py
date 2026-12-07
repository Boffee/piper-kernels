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
def test_causal_conv1d_streaming_and_mtp_verify_replay_match_full_prefill(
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

        # 2. Multi-step MTP verify + pending-token replay with varied per-batch acceptance.
        # Prefill 20 tokens, then verify drafts with rejected tail tokens that must not leak.
        mtp_state = torch.zeros_like(full_state)
        _ = causal_conv1d(
            x_full[:, :20], w, bias, dilation=dilation, activation=activation, conv_state=mtp_state
        )
        committed_before_verify = mtp_state.clone()

        # Draft step 1: 4 tokens, accepted lengths = [3, 0, 4] (rejected tokens filled with 1e4).
        accepted_1 = torch.tensor([3, 0, 4], device=device, dtype=torch.int32)
        draft_1 = torch.full((batch, 4, channels), 1e4, device=device, dtype=dtype)
        for b, acc in enumerate(accepted_1.tolist()):
            if acc > 0:
                draft_1[b, :acc] = x_full[b, 20 : 20 + acc]

        y_verify_1 = causal_conv1d(
            draft_1,
            w,
            bias,
            dilation=dilation,
            activation=activation,
            conv_state=mtp_state,
            commit=False,
        )
        # commit=False without pending_x must leave conv_state bitwise untouched.
        assert torch.equal(mtp_state, committed_before_verify)
        for b, acc in enumerate(accepted_1.tolist()):
            if acc > 0:
                torch.testing.assert_close(
                    y_verify_1[b, :acc], y_full[b, 20 : 20 + acc], rtol=1e-5, atol=1e-5
                )

        # Draft step 2: replay draft_1[:accepted_1] and verify 3 new tokens (commit=False).
        accepted_2 = torch.tensor([2, 3, 1], device=device, dtype=torch.int32)
        draft_2 = torch.full((batch, 3, channels), -1e4, device=device, dtype=dtype)
        for b, (a1, a2) in enumerate(zip(accepted_1.tolist(), accepted_2.tolist(), strict=True)):
            draft_2[b, :a2] = x_full[b, 20 + a1 : 20 + a1 + a2]

        y_verify_2 = causal_conv1d(
            draft_2,
            w,
            bias,
            dilation=dilation,
            activation=activation,
            conv_state=mtp_state,
            pending_x=draft_1,
            pending_len=accepted_1,
            commit=False,
        )
        for b, (a1, a2) in enumerate(zip(accepted_1.tolist(), accepted_2.tolist(), strict=True)):
            torch.testing.assert_close(
                y_verify_2[b, :a2], y_full[b, 20 + a1 : 20 + a1 + a2], rtol=1e-5, atol=1e-5
            )
            # Committed state must now equal history ending at 20 + a1 (NOT 20 + a1 + a2).
            expected_s = x_full[b, 20 + a1 - state_len : 20 + a1]
            torch.testing.assert_close(mtp_state[b], expected_s, rtol=1e-5, atol=1e-5)

        # Standalone commit (T=0) advances state through accepted_2 without new outputs.
        empty_x = torch.empty((batch, 0, channels), device=device, dtype=dtype)
        y_empty = causal_conv1d(
            empty_x,
            w,
            bias,
            dilation=dilation,
            activation=activation,
            conv_state=mtp_state,
            pending_x=draft_2,
            pending_len=accepted_2,
            commit=True,
        )
        assert y_empty.shape == (batch, 0, channels)
        for b, (a1, a2) in enumerate(zip(accepted_1.tolist(), accepted_2.tolist(), strict=True)):
            end_pos = 20 + a1 + a2
            torch.testing.assert_close(
                mtp_state[b], x_full[b, end_pos - state_len : end_pos], rtol=1e-5, atol=1e-5
            )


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
    px = torch.randn(batch, 3, channels, device=device, dtype=torch.bfloat16)
    pl = torch.tensor([2, 1], device=device, dtype=torch.int32)

    op = torch.ops.piper_kernels.causal_conv1d.default
    with torch.inference_mode():
        torch.library.opcheck(op, (x, w, bias, dilation, "silu", None, None, None, None, True))
        torch.library.opcheck(
            op, (x, w, bias, dilation, "none", state.clone(), None, None, None, True)
        )
        torch.library.opcheck(
            op, (x, w, None, dilation, "silu", state.clone(), None, px, pl, False)
        )

        # Empty batch, empty seq_len, empty pending_cap, and empty 0-slot pool.
        out_b0 = causal_conv1d(torch.empty((0, 4, channels), device=device, dtype=x.dtype), w)
        assert out_b0.shape == (0, 4, channels)
        out_t0 = causal_conv1d(torch.empty((batch, 0, channels), device=device, dtype=x.dtype), w)
        assert out_t0.shape == (batch, 0, channels)
        empty_px = torch.empty((batch, 0, channels), device=device, dtype=x.dtype)
        empty_pool = torch.empty((0, state_len, channels), device=device, dtype=x.dtype)
        skip_idx = torch.tensor([-1, 0], device=device, dtype=torch.int32)
        out_empty_aux = causal_conv1d(
            x,
            w,
            dilation=dilation,
            conv_state=empty_pool,
            state_indices=skip_idx,
            pending_x=empty_px,
            pending_len=pl,
        )
        ref_empty_aux = causal_conv1d_reference(
            x,
            w,
            dilation=dilation,
            conv_state=empty_pool,
            state_indices=skip_idx,
            pending_x=empty_px,
            pending_len=pl,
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
    static_px = torch.randn(batch, 4, channels, device="cuda", dtype=torch.bfloat16)
    static_pl = torch.tensor([2, 1], device="cuda", dtype=torch.int32)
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
            pending_x=static_px,
            pending_len=static_pl,
            commit=False,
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
                pending_x=static_px,
                pending_len=static_pl,
                commit=False,
            )

        # Replay with fresh inputs and updated device-side pending_len.
        new_x = torch.randn_like(static_x)
        new_px = torch.randn_like(static_px)
        new_pl = torch.tensor([3, 0], device="cuda", dtype=torch.int32)
        init_state = torch.randn_like(static_state)
        ref_state = init_state.clone()
        static_x.copy_(new_x)
        static_px.copy_(new_px)
        static_pl.copy_(new_pl)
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
            pending_x=new_px,
            pending_len=new_pl,
            commit=False,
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
    with pytest.raises(ValueError, match="pending_x and pending_len"):
        causal_conv1d(x, w, pending_x=x, conv_state=state)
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
        "pend_ptr": "*bf16",
        "pend_len_ptr": "*i32",
        "y_ptr": "*bf16",
        "seq_len": "i32",
        "channels": "i32",
        "kernel_size": "i32",
        "dilation": "i32",
        "state_len": "i32",
        "ring_size": "i32",
        "num_slots": "i32",
        "pend_cap": "i32",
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
        "stride_pb": "i64",
        "stride_pt": "i64",
        "stride_pc": "i64",
        "stride_pl": "i64",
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
                "has_pending": True,
                "commit_x": False,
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
                    "has_pending": True,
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
                "has_pending": True,
                "commit_x": True,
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

        # Ring-mode pending_x replay + commit=False matches reference bit-for-bit on conv_state.
        px = torch.randn(batch, 3, channels, device=device, dtype=torch.bfloat16) * 0.5
        pl = torch.tensor([2, 1, 0], device=device, dtype=torch.int32)
        y_pend = causal_conv1d(
            x_full[:, :4],
            w,
            bias,
            dilation=dilation,
            activation=activation,  # type: ignore[arg-type]
            conv_state=pool,
            conv_state_pos=step_pos,
            state_indices=state_indices,
            pending_x=px,
            pending_len=pl,
            commit=False,
        )
        y_pend_ref = causal_conv1d_reference(
            x_full[:, :4],
            w,
            bias,
            dilation=dilation,
            activation=activation,  # type: ignore[arg-type]
            conv_state=pool_ref,
            conv_state_pos=step_pos,
            state_indices=state_indices,
            pending_x=px,
            pending_len=pl,
            commit=False,
        )
        torch.testing.assert_close(y_pend, y_pend_ref, rtol=1e-2, atol=1e-2)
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
                    None,
                    None,
                    True,
                    step_pos,
                ),
            )
