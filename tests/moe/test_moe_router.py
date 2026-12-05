"""Contract, parity, compile, opcheck, and graph-capture tests for ``moe_router``."""

from __future__ import annotations

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv

from piper_kernels import moe_ffn, moe_router
from piper_kernels.ops import MoERouterScoring
from piper_kernels.ops._moe_router.reference import (
    moe_router_reference,
    moe_router_topk_reference,
)

# ---------------------------------------------------------------------------
# Portable CPU / meta / FakeTensor reference and contract tests
# ---------------------------------------------------------------------------


def test_reference_softmax_and_sigmoid_identities() -> None:
    g = torch.Generator().manual_seed(0)
    x = torch.randn(6, 32, generator=g, dtype=torch.bfloat16)
    w = torch.randn(16, 32, generator=g, dtype=torch.float32)
    bias = torch.randn(16, generator=g, dtype=torch.float32)
    corr = torch.randn(16, generator=g, dtype=torch.float32) * 0.25

    # Softmax + renormalize=True sums to scaling_factor.
    ids_sm, w_sm = moe_router_reference(
        x, w, top_k=4, bias=bias, scoring="softmax", renormalize=True, scaling_factor=2.5
    )
    assert ids_sm.shape == (6, 4)
    assert ids_sm.dtype is torch.int32
    assert w_sm.shape == (6, 4)
    assert w_sm.dtype is torch.float32
    torch.testing.assert_close(w_sm.sum(dim=-1), torch.full((6,), 2.5))

    # Softmax + renormalize=False sums to strictly less than 1 when top_k < E.
    _, w_no_renorm = moe_router_reference(
        x, w, top_k=4, bias=bias, scoring="softmax", renormalize=False
    )
    assert bool((w_no_renorm.sum(dim=-1) < 1.0).all())

    # Sigmoid + correction_bias picks with biased scores, weights with unbiased scores.
    logits = x.float() @ w.float().T + bias
    scores = torch.sigmoid(logits)
    _, expected_ids = torch.topk(scores + corr, 4, dim=-1, sorted=True)
    expected_w = torch.gather(scores, -1, expected_ids)
    expected_w = expected_w / expected_w.sum(dim=-1, keepdim=True) * 1.75
    ids_sig, w_sig = moe_router_reference(
        x,
        w,
        top_k=4,
        bias=bias,
        scoring="sigmoid",
        renormalize=True,
        correction_bias=corr,
        scaling_factor=1.75,
    )
    assert torch.equal(ids_sig, expected_ids.to(torch.int32))
    torch.testing.assert_close(w_sig, expected_w)


def test_reference_extreme_logits_ties_and_empty() -> None:
    # Extreme sigmoid logits above fp32 saturation (> 17) still select by raw logit order.
    logits = torch.tensor([[20.0, 35.0, 25.0, 30.0]], dtype=torch.float32)
    ids, weights = moe_router_topk_reference(logits, top_k=2, scoring="sigmoid", renormalize=False)
    assert ids.tolist() == [[1, 3]]
    torch.testing.assert_close(weights, torch.ones((1, 2), dtype=torch.float32))

    # Very negative sigmoid logits with renormalize=True stay finite (no 0/0 NaN).
    neg_logits = torch.full((2, 8), -1000.0, dtype=torch.float32)
    ids_neg, w_neg = moe_router_topk_reference(
        neg_logits, top_k=3, scoring="sigmoid", renormalize=True
    )
    assert ids_neg.tolist() == [[0, 1, 2], [0, 1, 2]]
    assert bool(torch.isfinite(w_neg).all())

    # All-equal logits break ties deterministically by lowest expert index.
    zeros = torch.zeros(3, 12, dtype=torch.float32)
    ids_z, w_z = moe_router_topk_reference(zeros, top_k=4, scoring="softmax", renormalize=True)
    assert ids_z.tolist() == [[0, 1, 2, 3]] * 3
    torch.testing.assert_close(w_z, torch.full((3, 4), 0.25))

    # Empty batch and 1-D input shapes.
    w = torch.randn(8, 16, dtype=torch.float32)
    ids_empty, w_empty = moe_router_reference(torch.empty(2, 0, 16), w, top_k=2)
    assert ids_empty.shape == (2, 0, 2)
    assert w_empty.shape == (2, 0, 2)

    ids_1d, w_1d = moe_router_reference(torch.randn(16), w, top_k=3)
    assert ids_1d.shape == (3,)
    assert w_1d.shape == (3,)


def test_meta_and_faketensor_contracts() -> None:
    # Eager meta tensors (both public API and direct custom_op).
    x_meta = torch.empty((2, 5, 64), dtype=torch.bfloat16, device="meta")
    w_meta = torch.empty((32, 64), dtype=torch.float32, device="meta")
    b_meta = torch.empty((32,), dtype=torch.float32, device="meta")
    c_meta = torch.empty((32,), dtype=torch.bfloat16, device="meta")

    ids_m, wts_m = moe_router(
        x_meta,
        w_meta,
        top_k=4,
        bias=b_meta,
        scoring="sigmoid",
        renormalize=True,
        correction_bias=c_meta,
        scaling_factor=2.0,
    )
    assert ids_m.device.type == "meta"
    assert ids_m.dtype is torch.int32
    assert ids_m.shape == (2, 5, 4)
    assert wts_m.device.type == "meta"
    assert wts_m.dtype is torch.float32
    assert wts_m.shape == (2, 5, 4)

    ids_op, wts_op = torch.ops.piper_kernels.moe_router.default(
        x_meta, w_meta, 4, b_meta, "sigmoid", True, c_meta, 2.0
    )
    assert ids_op.shape == (2, 5, 4)
    assert ids_op.dtype is torch.int32
    assert wts_op.shape == (2, 5, 4)
    assert wts_op.dtype is torch.float32

    # FakeTensorMode on cuda with symbolic leading dimension (no GPU driver required).
    shape_env = ShapeEnv()
    with FakeTensorMode(shape_env=shape_env):
        sym_m = shape_env.create_unbacked_symint()
        torch._check(sym_m >= 1)
        x_fake = torch.empty((sym_m, 64), dtype=torch.bfloat16, device="cuda")
        w_fake = torch.empty((16, 64), dtype=torch.float32, device="cuda")
        ids_f, wts_f = moe_router(x_fake, w_fake, top_k=4, scoring="softmax")
        assert ids_f.device.type == "cuda"
        assert ids_f.dtype is torch.int32
        assert wts_f.dtype is torch.float32
        assert ids_f.shape == (sym_m, 4)
        assert wts_f.shape == (sym_m, 4)


def test_device_and_autograd_error_contracts() -> None:
    x_cpu = torch.randn(4, 16, dtype=torch.bfloat16)
    w_cpu = torch.randn(8, 16, dtype=torch.bfloat16)

    # Rejects CPU before executing.
    with pytest.raises(ValueError, match="CUDA or ROCm GPU"):
        moe_router(x_cpu, w_cpu, top_k=2)
    with pytest.raises(ValueError, match="CUDA or ROCm GPU"):
        torch.ops.piper_kernels.moe_router.default(x_cpu, w_cpu, 2)

    # Rejects CPU FakeTensors too.
    with FakeTensorMode():
        x_fake_cpu = torch.empty((4, 16), dtype=torch.bfloat16, device="cpu")
        w_fake_cpu = torch.empty((8, 16), dtype=torch.bfloat16, device="cpu")
        with pytest.raises(ValueError, match="CUDA or ROCm GPU"):
            moe_router(x_fake_cpu, w_fake_cpu, top_k=2)

    # Autograd rejection under grad mode, allowed under inference_mode.
    x_grad = torch.empty((4, 16), dtype=torch.float32, device="meta", requires_grad=True)
    w_grad = torch.empty((8, 16), dtype=torch.float32, device="meta")
    with pytest.raises(RuntimeError, match="autograd"):
        moe_router(x_grad, w_grad, top_k=2)
    with torch.inference_mode():
        ids_ok, wts_ok = moe_router(x_grad, w_grad, top_k=2)
        assert ids_ok.shape == (4, 2)
        assert wts_ok.shape == (4, 2)


def test_shape_dtype_and_scalar_validation() -> None:
    x_m = torch.empty((4, 16), dtype=torch.bfloat16, device="meta")
    w_m = torch.empty((8, 16), dtype=torch.bfloat16, device="meta")

    # Shape, dtype, and scalar argument validation.
    with pytest.raises(ValueError, match="input must have shape"):
        moe_router(torch.empty((), dtype=torch.bfloat16, device="meta"), w_m, top_k=2)
    with pytest.raises(ValueError, match="input must be float16"):
        moe_router(torch.empty((4, 16), dtype=torch.float64, device="meta"), w_m, top_k=2)
    with pytest.raises(ValueError, match="weight must be 2-D"):
        moe_router(x_m, torch.empty((1, 8, 16), dtype=torch.bfloat16, device="meta"), top_k=2)
    with pytest.raises(ValueError, match="weight hidden_size"):
        moe_router(x_m, torch.empty((8, 32), dtype=torch.bfloat16, device="meta"), top_k=2)
    with pytest.raises(ValueError, match="weight dtype"):
        moe_router(x_m, torch.empty((8, 16), dtype=torch.float16, device="meta"), top_k=2)
    with pytest.raises(ValueError, match="weight dtype"):
        moe_router(
            torch.empty((4, 16), dtype=torch.float32, device="meta"),
            torch.empty((8, 16), dtype=torch.bfloat16, device="meta"),
            top_k=2,
        )
    with pytest.raises(ValueError, match="top_k must be in"):
        moe_router(x_m, w_m, top_k=0)
    with pytest.raises(ValueError, match="top_k must be in"):
        moe_router(x_m, w_m, top_k=9)
    with pytest.raises(TypeError, match="top_k must be an integer"):
        moe_router(x_m, w_m, top_k=True)
    with pytest.raises(ValueError, match="scoring must be one of"):
        moe_router(x_m, w_m, top_k=2, scoring="relu")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="scoring must be a str"):
        moe_router(x_m, w_m, top_k=2, scoring=123)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="renormalize must be a bool"):
        moe_router(x_m, w_m, top_k=2, renormalize=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="scaling_factor must be a finite float"):
        moe_router(x_m, w_m, top_k=2, scaling_factor=float("nan"))
    with pytest.raises(ValueError, match="scaling_factor must be a finite float"):
        moe_router(x_m, w_m, top_k=2, scaling_factor=float("inf"))
    with pytest.raises(ValueError, match="bias length"):
        moe_router(
            x_m,
            w_m,
            top_k=2,
            bias=torch.empty((7,), dtype=torch.bfloat16, device="meta"),
        )
    with pytest.raises(ValueError, match="correction_bias dtype"):
        moe_router(
            x_m,
            w_m,
            top_k=2,
            correction_bias=torch.empty((8,), dtype=torch.float16, device="meta"),
        )


# ---------------------------------------------------------------------------
# GPU parity, layout, autocast, opcheck, torch.compile, and CUDA Graph tests
# ---------------------------------------------------------------------------


def _make_well_conditioned_inputs(
    m: int,
    num_experts: int,
    hidden_size: int,
    *,
    input_dtype: torch.dtype,
    weight_dtype: torch.dtype,
    seed: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(m, hidden_size, generator=g, dtype=torch.float32).to(
        device=device, dtype=input_dtype
    )
    w = (
        torch.randn(num_experts, hidden_size, generator=g, dtype=torch.float32)
        * (hidden_size**-0.5)
    ).to(device=device, dtype=weight_dtype)
    return x, w


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
@pytest.mark.parametrize(
    ("m", "num_experts", "hidden_size", "top_k"),
    [
        pytest.param(0, 16, 64, 4, id="empty-m0"),
        pytest.param(1, 256, 2048, 8, id="decode-m1-qwen4"),
        pytest.param(2, 160, 512, 6, id="mtp-m2-nonpow2-e160"),
        pytest.param(4, 384, 1024, 8, id="mtp-m4-nonpow2-e384"),
        pytest.param(7, 17, 13, 3, id="gemv-m7-odd-dims"),
        pytest.param(8, 512, 2048, 8, id="gemv-m8-e512"),
        pytest.param(9, 64, 127, 4, id="blas-m9-odd-h"),
        pytest.param(33, 256, 2048, 8, id="blas-m33-qwen4"),
        pytest.param(256, 128, 256, 1, id="blas-m256-topk1"),
        pytest.param(4, 8, 64, 8, id="gemv-topk-eq-e"),
        pytest.param(16, 1024, 128, 16, id="blas-e1024-k16"),
        pytest.param(4, 2048, 64, 32, id="gemv-e2048-k32"),
        pytest.param(4, 2500, 64, 8, id="large-e2500-overflow"),
        pytest.param(4, 128, 64, 70, id="large-k70-overflow"),
    ],
)
def test_gpu_parity_shapes(m: int, num_experts: int, hidden_size: int, top_k: int) -> None:
    device = torch.device("cuda")
    x, w = _make_well_conditioned_inputs(
        m,
        num_experts,
        hidden_size,
        input_dtype=torch.bfloat16,
        weight_dtype=torch.bfloat16,
        seed=100 + m + num_experts,
        device=device,
    )
    ids, weights = moe_router(x, w, top_k=top_k, scoring="softmax", renormalize=True)
    ref_ids, ref_weights = moe_router_reference(
        x, w, top_k=top_k, scoring="softmax", renormalize=True
    )
    assert ids.dtype is torch.int32
    assert weights.dtype is torch.float32
    assert ids.shape == (m, top_k)
    assert weights.shape == (m, top_k)
    if m > 0:
        assert torch.equal(ids, ref_ids)
        torch.testing.assert_close(weights, ref_weights, atol=1e-4, rtol=1e-4)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
@pytest.mark.parametrize("m", [1, 4, 32], ids=["gemv-m1", "gemv-m4", "blas-m32"])
@pytest.mark.parametrize(
    ("input_dtype", "weight_dtype"),
    [
        pytest.param(torch.bfloat16, torch.bfloat16, id="bf16-bf16"),
        pytest.param(torch.float16, torch.float16, id="fp16-fp16"),
        pytest.param(torch.float32, torch.float32, id="fp32-fp32"),
        pytest.param(torch.bfloat16, torch.float32, id="bf16-fp32"),
        pytest.param(torch.float16, torch.float32, id="fp16-fp32"),
    ],
)
@pytest.mark.parametrize("scoring", ["softmax", "sigmoid"])
@pytest.mark.parametrize("renormalize", [True, False])
@pytest.mark.parametrize("use_bias", [False, True], ids=["no-bias", "bias"])
@pytest.mark.parametrize("use_corr", [False, True], ids=["no-corr", "corr"])
def test_gpu_parity_modes_and_dtypes(
    m: int,
    input_dtype: torch.dtype,
    weight_dtype: torch.dtype,
    scoring: MoERouterScoring,
    renormalize: bool,
    use_bias: bool,
    use_corr: bool,
) -> None:
    device = torch.device("cuda")
    num_experts, hidden_size, top_k = 64, 256, 6
    x, w = _make_well_conditioned_inputs(
        m,
        num_experts,
        hidden_size,
        input_dtype=input_dtype,
        weight_dtype=weight_dtype,
        seed=42 + m,
        device=device,
    )
    g = torch.Generator(device="cpu").manual_seed(77)
    bias = (
        (torch.randn(num_experts, generator=g) * 0.2).to(device=device, dtype=weight_dtype)
        if use_bias
        else None
    )
    corr = (
        (torch.randn(num_experts, generator=g) * 0.1).to(device=device, dtype=torch.float32)
        if use_corr
        else None
    )
    scaling_factor = 2.5 if scoring == "sigmoid" else 1.0

    ids, weights = moe_router(
        x,
        w,
        top_k=top_k,
        bias=bias,
        scoring=scoring,
        renormalize=renormalize,
        correction_bias=corr,
        scaling_factor=scaling_factor,
    )
    ref_ids, ref_weights = moe_router_reference(
        x,
        w,
        top_k=top_k,
        bias=bias,
        scoring=scoring,
        renormalize=renormalize,
        correction_bias=corr,
        scaling_factor=scaling_factor,
    )
    assert torch.equal(ids, ref_ids)
    torch.testing.assert_close(weights, ref_weights, atol=2e-4, rtol=2e-4)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
def test_gpu_ranks_strided_views_ties_and_autocast() -> None:
    device = torch.device("cuda")

    # 1-D input [H] and 3-D input [B, T, H].
    x_1d = torch.randn(128, device=device, dtype=torch.bfloat16)
    w = torch.randn(32, 128, device=device, dtype=torch.float32) * 0.1
    ids_1d, wts_1d = moe_router(x_1d, w, top_k=4)
    ref_ids_1d, ref_wts_1d = moe_router_reference(x_1d, w, top_k=4)
    assert ids_1d.shape == (4,)
    assert torch.equal(ids_1d, ref_ids_1d)
    torch.testing.assert_close(wts_1d, ref_wts_1d, atol=1e-4, rtol=1e-4)

    x_3d = torch.randn(2, 3, 128, device=device, dtype=torch.bfloat16)
    ids_3d, wts_3d = moe_router(x_3d, w, top_k=4, scaling_factor=0.0)
    assert ids_3d.shape == (2, 3, 4)
    assert bool((wts_3d == 0.0).all())

    # Strided/sliced non-contiguous input, weight, bias, and correction_bias (both M<=8 & M>8).
    for m in (4, 24):
        x_base = torch.randn(m * 2, 160, device=device, dtype=torch.bfloat16)
        w_base = torch.randn(64, 160, device=device, dtype=torch.bfloat16) * 0.1
        b_base = torch.randn(64, device=device, dtype=torch.float32) * 0.1
        c_base = torch.randn(64, device=device, dtype=torch.float32) * 0.1
        x_view = x_base[::2, 10:138]
        w_view = w_base[1::2, 10:138]
        b_view = b_base[1::2]
        c_view = c_base[::2]
        assert not x_view.is_contiguous()
        assert not w_view.is_contiguous()
        ids, wts = moe_router(
            x_view,
            w_view,
            top_k=4,
            bias=b_view,
            scoring="sigmoid",
            correction_bias=c_view,
        )
        ref_ids, ref_wts = moe_router_reference(
            x_view,
            w_view,
            top_k=4,
            bias=b_view,
            scoring="sigmoid",
            correction_bias=c_view,
        )
        assert torch.equal(ids, ref_ids)
        torch.testing.assert_close(wts, ref_wts, atol=2e-4, rtol=2e-4)

    # Deterministic tie-breaking on all-zeros.
    x_zero = torch.zeros(3, 64, device=device, dtype=torch.bfloat16)
    w_zero = torch.zeros(16, 64, device=device, dtype=torch.bfloat16)
    ids_z, wts_z = moe_router(x_zero, w_zero, top_k=5)
    assert ids_z.tolist() == [[0, 1, 2, 3, 4]] * 3
    torch.testing.assert_close(wts_z, torch.full((3, 5), 0.2, device=device))

    # Autocast must not downcast FP32 router weights on the BLAS path (M > 8).
    x_ac = torch.randn(20, 128, device=device, dtype=torch.bfloat16)
    w_ac = torch.randn(32, 128, device=device, dtype=torch.float32) * 0.1
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        ids_ac, wts_ac = moe_router(x_ac, w_ac, top_k=4)
    ref_ids_ac, ref_wts_ac = moe_router_reference(x_ac, w_ac, top_k=4)
    assert torch.equal(ids_ac, ref_ids_ac)
    torch.testing.assert_close(wts_ac, ref_wts_ac, atol=1e-5, rtol=1e-5)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
def test_gpu_opcheck() -> None:
    device = torch.device("cuda")
    op = torch.ops.piper_kernels.moe_router.default
    for m in (4, 24):
        x, w = _make_well_conditioned_inputs(
            m,
            32,
            64,
            input_dtype=torch.bfloat16,
            weight_dtype=torch.float32,
            seed=9 + m,
            device=device,
        )
        bias = torch.randn(32, device=device, dtype=torch.float32) * 0.1
        corr = torch.randn(32, device=device, dtype=torch.float32) * 0.1
        torch.library.opcheck(op, (x, w, 4, None, "softmax", True, None, 1.0))
        torch.library.opcheck(op, (x, w, 4, bias, "sigmoid", True, corr, 2.0))


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
def test_gpu_torch_compile_fullgraph_dynamic() -> None:
    device = torch.device("cuda")
    captured_ops: list[object] = []

    def inspect_backend(gm: torch.fx.GraphModule, example_inputs: list[torch.Tensor]) -> object:
        captured_ops.extend(node.target for node in gm.graph.nodes if node.op == "call_function")
        return gm.forward

    def fn(
        x: torch.Tensor, w: torch.Tensor, corr: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return moe_router(
            x,
            w,
            top_k=4,
            scoring="sigmoid",
            renormalize=True,
            correction_bias=corr,
            scaling_factor=1.5,
        )

    w = torch.randn(64, 128, device=device, dtype=torch.float32) * 0.1
    corr = torch.randn(64, device=device, dtype=torch.float32) * 0.05

    compiled_inspect = torch.compile(fn, fullgraph=True, dynamic=True, backend=inspect_backend)
    x_init = torch.randn(4, 128, device=device, dtype=torch.bfloat16)
    ids_i, wts_i = compiled_inspect(x_init, w, corr)
    assert torch.ops.piper_kernels.moe_router.default in captured_ops
    ref_ids_i, ref_wts_i = moe_router_reference(
        x_init,
        w,
        top_k=4,
        scoring="sigmoid",
        renormalize=True,
        correction_bias=corr,
        scaling_factor=1.5,
    )
    assert torch.equal(ids_i, ref_ids_i)
    torch.testing.assert_close(wts_i, ref_wts_i, atol=1e-4, rtol=1e-4)

    compiled = torch.compile(fn, fullgraph=True, dynamic=True)
    for m in (1, 4, 16, 48):
        x = torch.randn(m, 128, device=device, dtype=torch.bfloat16)
        ids, wts = compiled(x, w, corr)
        ref_ids, ref_wts = moe_router_reference(
            x,
            w,
            top_k=4,
            scoring="sigmoid",
            renormalize=True,
            correction_bias=corr,
            scaling_factor=1.5,
        )
        assert torch.equal(ids, ref_ids)
        torch.testing.assert_close(wts, ref_wts, atol=1e-4, rtol=1e-4)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
@pytest.mark.parametrize("m", [1, 4, 32], ids=["graph-m1", "graph-m4", "graph-m32"])
def test_gpu_cuda_graph_capture_and_replay(m: int) -> None:
    device = torch.device("cuda")
    x_buf, w = _make_well_conditioned_inputs(
        m,
        64,
        256,
        input_dtype=torch.bfloat16,
        weight_dtype=torch.bfloat16,
        seed=31 + m,
        device=device,
    )
    # Warm up Triton compilation before graph capture.
    _ = moe_router(x_buf, w, top_k=4, scoring="softmax", renormalize=True)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ids_out, wts_out = moe_router(x_buf, w, top_k=4, scoring="softmax", renormalize=True)
    torch.cuda.synchronize()

    # Overwrite input buffer with new activations and replay graph.
    x_new, _ = _make_well_conditioned_inputs(
        m,
        64,
        256,
        input_dtype=torch.bfloat16,
        weight_dtype=torch.bfloat16,
        seed=99 + m,
        device=device,
    )
    x_buf.copy_(x_new)
    graph.replay()
    torch.cuda.synchronize()

    ref_ids, ref_wts = moe_router_reference(x_new, w, top_k=4, scoring="softmax", renormalize=True)
    assert torch.equal(ids_out, ref_ids)
    torch.testing.assert_close(wts_out, ref_wts, atol=2e-4, rtol=2e-4)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
def test_gpu_composes_directly_with_moe_ffn() -> None:
    device = torch.device("cuda")
    m, num_experts, hidden_size, inter_size, top_k = 4, 8, 64, 32, 2
    x = torch.randn(m, hidden_size, device=device, dtype=torch.bfloat16)
    w_router = torch.randn(num_experts, hidden_size, device=device, dtype=torch.bfloat16) * 0.1
    gate_up = (
        torch.randn(num_experts, inter_size * 2, hidden_size, device=device, dtype=torch.bfloat16)
        * 0.05
    )
    down = (
        torch.randn(num_experts, hidden_size, inter_size, device=device, dtype=torch.bfloat16)
        * 0.05
    )

    topk_ids, topk_weights = moe_router(x, w_router, top_k=top_k)
    out = moe_ffn(x, gate_up, down, topk_ids, topk_weights)
    assert out.shape == (m, hidden_size)
    assert out.dtype is torch.bfloat16
    assert bool(torch.isfinite(out).all())
