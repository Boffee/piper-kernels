"""Tests for optional ungated ``input_gate`` in ``prepare_input`` and ``linear_projections``."""

from __future__ import annotations

import math
from typing import Literal

import pytest
import torch
import triton
from _accelerators import convrot_int8_w8a8_available
from torch.nn import functional

from piper_kernels import linear_prepared, linear_projections, prepare_input
from piper_kernels.weights import ConvRotInt8Tensor, ConvRotTrellisTensor

_REQUIRES_INT8_LINEAR = pytest.mark.skipif(
    not convrot_int8_w8a8_available(),
    reason="native ConvRot INT8 linear GPU required",
)


def _reference_gate(
    x: torch.Tensor,
    gate: torch.Tensor,
    gate_type: Literal["sigmoid", "silu"],
) -> torch.Tensor:
    calc_dtype = (
        torch.float64 if x.dtype is torch.float64 or gate.dtype is torch.float64 else torch.float32
    )
    g = gate.to(dtype=calc_dtype)
    if g.shape[-1] != x.shape[-1]:
        g = g.repeat_interleave(x.shape[-1] // g.shape[-1], dim=-1)
    act = torch.sigmoid(g) if gate_type == "sigmoid" else functional.silu(g)
    return (x.to(dtype=calc_dtype) * act).to(dtype=x.dtype)


def _make_trellis_weight(
    out_features: int,
    in_features: int,
    *,
    group_size: int = 256,
    dtype: torch.dtype = torch.bfloat16,
    device: str | torch.device = "cuda",
    seed: int = 17,
) -> ConvRotTrellisTensor:
    block_size = 256
    bytes_per_block = block_size // 2  # 4 bpw
    blocks_per_row = in_features // block_size
    gen = torch.Generator(device="cpu").manual_seed(seed)
    block_scales = torch.randint(
        1, 32, (out_features, blocks_per_row), dtype=torch.uint8, generator=gen
    )
    scale = 0.05 + 0.1 * torch.rand((out_features, 1), dtype=torch.float32, generator=gen)
    row_offsets = torch.arange(out_features + 1, dtype=torch.int32) * bytes_per_block
    bitstreams = torch.randint(
        0,
        256,
        (out_features * blocks_per_row * bytes_per_block,),
        dtype=torch.uint8,
        generator=gen,
    )
    return ConvRotTrellisTensor.from_quantized(
        bitstreams.to(device),
        block_scales.to(device),
        scale.to(device),
        row_offsets.to(device),
        block_size=block_size,
        group_size=group_size,
        logical_dtype=dtype,
    )


def _record_triton_launches() -> tuple[list[str], object]:
    launches: list[str] = []

    def _hook(metadata: object) -> None:
        data = metadata.get() if hasattr(metadata, "get") else metadata  # type: ignore[union-attr]
        if isinstance(data, dict) and "name" in data:
            launches.append(str(data["name"]))

    return launches, _hook


def test_input_gate_validation_errors() -> None:
    """Validate shapes, dtypes, mutual exclusivity, and overlap checks."""
    x = torch.randn(2, 4, 64, dtype=torch.bfloat16)
    w = torch.randn(32, 64, dtype=torch.bfloat16)
    g = torch.randn(2, 4, 64, dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="input_gate_type must be one of"):
        prepare_input(x, w, input_gate_type="tanh")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="input_gate_type must be one of"):
        linear_projections(x, [w], input_gate_type="gelu")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Cannot combine input_gate with norm_\\*"):
        prepare_input(x, w, input_gate=g, norm_weight=torch.ones(64, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="Cannot combine input_gate with norm_\\*"):
        prepare_input(x, w, input_gate=g, norm_eps=1e-5)
    with pytest.raises(ValueError, match="Cannot combine input_gate with norm_\\*"):
        prepare_input(x, w, input_gate=g, norm_gate=g)
    with pytest.raises(ValueError, match="Cannot combine residual, norm_\\*, or input_gate"):
        prepare_input(x, w, input_gate=g, activation_fn="gelu_tanh")
    with pytest.raises(ValueError, match="Cannot combine residual, norm_\\*, or input_gate"):
        linear_projections(x, [w], input_gate=g, up_first=True)

    with pytest.raises(TypeError, match="input_gate must be a dense torch\\.Tensor"):
        prepare_input(x, w, input_gate=0.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="input_gate must use float16, bfloat16, float32"):
        prepare_input(x, w, input_gate=torch.randn(2, 4, 64, dtype=torch.float64))
    with pytest.raises(ValueError, match="input_gate must use float16, bfloat16, float32"):
        prepare_input(x, w, input_gate=torch.zeros(2, 4, 64, dtype=torch.int32))
    with pytest.raises(ValueError, match="input_gate leading shape must match input"):
        prepare_input(x, w, input_gate=torch.randn(2, 64, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="input_gate leading shape must match input"):
        prepare_input(x, w, input_gate=torch.randn(2, 3, 64, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="positive divisor"):
        prepare_input(x, w, input_gate=torch.randn(2, 4, 5, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="input_gate must share device"):
        prepare_input(
            torch.empty(2, 4, 64, device="meta", dtype=torch.bfloat16),
            torch.empty(32, 64, device="meta", dtype=torch.bfloat16),
            input_gate=g,
        )

    res_buf = torch.full((2, 4, 64), 3.0, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="residual must be disjoint from input_gate"):
        prepare_input(x, w, residual=res_buf, input_gate=res_buf)
    assert torch.equal(res_buf, torch.full_like(res_buf, 3.0))


def test_input_gate_meta_autograd_empty_and_cpu_rejection() -> None:
    """Validate CPU rejection without mutation, autograd guards, meta tracing, and empty rows."""
    x = torch.randn(2, 4, 64, dtype=torch.bfloat16)
    w = torch.randn(32, 64, dtype=torch.bfloat16)
    g = torch.randn(2, 4, 64, dtype=torch.bfloat16)

    w_i8_cpu = ConvRotInt8Tensor.from_hp(torch.randn(64, 64, dtype=torch.bfloat16), group_size=64)
    res_sentinel = torch.full((2, 4, 64), 5.0, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
        prepare_input(x, w_i8_cpu, residual=res_sentinel, input_gate=g)
    assert torch.equal(res_sentinel, torch.full_like(res_sentinel, 5.0))

    g_grad = torch.randn(2, 4, 64, dtype=torch.bfloat16, requires_grad=True)
    with pytest.raises(RuntimeError, match="autograd"):
        prepare_input(x, w, residual=torch.zeros_like(x), input_gate=g_grad)
    xm = torch.empty(2, 4, 64, device="meta", dtype=torch.bfloat16)
    wm = torch.empty(64, 64, device="meta", dtype=torch.bfloat16)
    wm_3d = torch.empty(2, 64, 64, device="meta", dtype=torch.bfloat16)
    gm_grad = torch.empty(2, 4, 64, device="meta", dtype=torch.bfloat16, requires_grad=True)
    with pytest.raises(RuntimeError, match="autograd"):
        prepare_input(xm, wm_3d, input_gate=gm_grad)

    wi8_meta = ConvRotInt8Tensor.from_quantized(
        torch.empty(64, 64, device="meta", dtype=torch.int8),
        torch.empty(64, 1, device="meta", dtype=torch.float32),
        group_size=64,
        logical_dtype=torch.bfloat16,
    )
    for g_cols in (1, 4, 64):
        gm = torch.empty(2, 4, g_cols, device="meta", dtype=torch.float32)
        assert prepare_input(xm, wm, input_gate=gm).data.shape == (2, 4, 64)
        assert prepare_input(xm, wm_3d, input_gate=gm).data.shape == (2, 4, 64)
        p_i8 = prepare_input(xm, wi8_meta, input_gate=gm)
        assert p_i8.data.shape == (2, 4, 64)
        assert p_i8.scale is not None
        assert p_i8.scale.shape == (2, 4)
        (o_meta,) = linear_projections(xm, [wi8_meta], input_gate=gm)
        assert o_meta.shape == (2, 4, 64)

    # Dense meta tracing preserves requires_grad through input_gate.
    p_meta_grad = prepare_input(xm, wm, input_gate=gm_grad)
    assert p_meta_grad.data.requires_grad

    # 1-D input [K] + 1-D broadcast gate [G] and 0-row inputs succeed cleanly on CPU.
    (out_1d,) = linear_projections(x[0, 0], [w], input_gate=torch.randn(4, dtype=torch.bfloat16))
    assert out_1d.shape == (32,)
    x0 = torch.empty(0, 64, dtype=torch.bfloat16)
    g0 = torch.empty(0, 4, dtype=torch.bfloat16)
    (out0,) = linear_projections(x0, [w], input_gate=g0)
    assert out0.shape == (0, 32)


@pytest.mark.parametrize("gate_type", ["sigmoid", "silu"])
@pytest.mark.parametrize("gate_cols", [1, 4, 64])
def test_dense_cpu_input_gate_parity_extremes_and_gradcheck(
    gate_type: Literal["sigmoid", "silu"],
    gate_cols: int,
) -> None:
    """Verify exact CPU math, residual composition, extremes, and FP64 autograd."""
    torch.manual_seed(2100 + gate_cols + int(gate_type == "silu"))
    x = torch.randn(2, 5, 64, dtype=torch.float64) * 0.4
    w1 = torch.randn(48, 64, dtype=torch.float64) * 0.3
    b1 = torch.randn(48, dtype=torch.float64) * 0.1
    w2 = torch.randn(32, 64, dtype=torch.float64) * 0.3
    g = torch.randn(2, 5, gate_cols, dtype=torch.float64) * 2.0

    prep = prepare_input(x, w1, input_gate=g, input_gate_type=gate_type)
    y1 = linear_prepared(prep, w1, b1)
    y1_proj, y2_proj = linear_projections(
        x, [(w1, b1), w2], input_gate=g, input_gate_type=gate_type
    )
    expected_x = _reference_gate(x, g, gate_type)
    torch.testing.assert_close(y1, functional.linear(expected_x, w1, b1), atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(y1_proj, y1, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(y2_proj, functional.linear(expected_x, w2), atol=1e-12, rtol=1e-12)

    # Residual + input_gate updates residual first, then gates updated residual.
    x32 = x.float()
    w32 = w1.float()
    g32 = g.float()
    res = torch.randn_like(x32) * 0.3
    res_expected = res + x32
    (y_res,) = linear_projections(
        x32, [w32], residual=res, input_gate=g32, input_gate_type=gate_type
    )
    torch.testing.assert_close(res, res_expected, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(
        y_res,
        functional.linear(_reference_gate(res_expected, g32, gate_type), w32),
        atol=1e-5,
        rtol=1e-5,
    )

    # Sigmoid extremes: -1000 mutes to bias, +1000 matches ungated input.
    if gate_type == "sigmoid":
        (y_mute,) = linear_projections(
            x, [(w1, b1)], input_gate=torch.full_like(g, -1000.0), input_gate_type="sigmoid"
        )
        torch.testing.assert_close(
            y_mute, b1.view(1, 1, -1).expand_as(y_mute), atol=1e-12, rtol=1e-12
        )
        (y_open,) = linear_projections(
            x, [(w1, b1)], input_gate=torch.full_like(g, 1000.0), input_gate_type="sigmoid"
        )
        torch.testing.assert_close(y_open, functional.linear(x, w1, b1), atol=1e-12, rtol=1e-12)

    # Differentiable FP64 gradcheck w.r.t. input and input_gate.
    xg = (torch.randn(1, 3, 16, dtype=torch.float64) * 0.3).requires_grad_(True)
    wg = torch.randn(8, 16, dtype=torch.float64) * 0.3
    gc = 1 if gate_cols == 1 else (4 if gate_cols == 4 else 16)
    gg = (torch.randn(1, 3, gc, dtype=torch.float64) * 0.5).requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda xt, gt: linear_projections(xt, [wg], input_gate=gt, input_gate_type=gate_type)[0],
        (xg, gg),
        eps=1e-6,
        atol=1e-4,
    )


@pytest.mark.gpu
@_REQUIRES_INT8_LINEAR
@pytest.mark.parametrize("gate_type", ["sigmoid", "silu"])
@pytest.mark.parametrize("gate_cols", [1, 32, 4096])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("gate_dtype", [torch.bfloat16, torch.float32])
def test_gpu_convrot_int8_fused_input_gate_parity_and_launch(
    gate_type: Literal["sigmoid", "silu"],
    gate_cols: int,
    dtype: torch.dtype,
    gate_dtype: torch.dtype,
) -> None:
    """Verify fused single-kernel input_gate + ConvRot + INT8 matches reference across shapes."""
    torch.manual_seed(2200 + gate_cols + int(gate_type == "silu"))
    batch, seq, k_features, out_features = 2, 17, 4096, 128
    x = torch.randn(batch, seq, k_features, device="cuda", dtype=dtype) * 0.3
    w_hp = torch.randn(out_features, k_features, device="cuda", dtype=dtype) * 0.05
    b = torch.randn(out_features, device="cuda", dtype=dtype) * 0.1
    w = ConvRotInt8Tensor.from_hp(w_hp, group_size=64)
    # Exercise zero-copy strided q_proj chunk view (`[Q | Gate].chunk(2, dim=-1)[1]`).
    if gate_cols == k_features:
        q_and_gate = torch.randn(batch, seq, 2 * k_features, device="cuda", dtype=gate_dtype) * 2.0
        _, gate = q_and_gate.chunk(2, dim=-1)
        assert not gate.is_contiguous()
    else:
        gate = torch.randn(batch, seq, gate_cols, device="cuda", dtype=gate_dtype) * 2.0

    launches, hook = _record_triton_launches()
    with torch.inference_mode():
        triton.knobs.runtime.launch_enter_hook.add(hook)
        try:
            prep_fused = prepare_input(x, w, input_gate=gate, input_gate_type=gate_type)
            out_fused = linear_prepared(prep_fused, w, b)
            torch.cuda.synchronize()
        finally:
            triton.knobs.runtime.launch_enter_hook.remove(hook)

        assert any("rms_norm_rotate_quantize_rows_kernel" in name for name in launches)
        gated_ref = _reference_gate(x, gate, gate_type)
        out_ref = linear_prepared(prepare_input(gated_ref, w), w, b)
        (out_proj,) = linear_projections(x, [(w, b)], input_gate=gate, input_gate_type=gate_type)

    tol = 3e-2 if gate_type == "sigmoid" else 8e-2
    torch.testing.assert_close(out_fused, out_ref, atol=tol, rtol=tol)
    assert (
        functional.cosine_similarity(
            out_fused.float().flatten(), out_ref.float().flatten(), dim=0
        ).item()
        > 0.999
    )
    torch.testing.assert_close(out_proj, out_fused, atol=0.0, rtol=0.0)


@pytest.mark.gpu
@_REQUIRES_INT8_LINEAR
def test_gpu_qsa_decode_trellis_int8_parity_and_stacked() -> None:
    """Verify QSA decode (ConvRotTrellis + ConvRotInt8) and 3-D stacked prep parity."""
    torch.manual_seed(2300)
    # QSA decode shape: B=1, Q=1, H=24, D=256 (K=6144).
    k_qsa, out_qsa = 6144, 512
    x_dec = torch.randn(1, 1, k_qsa, device="cuda", dtype=torch.bfloat16) * 0.3
    gate_dec = torch.randn(1, 1, k_qsa, device="cuda", dtype=torch.bfloat16) * 2.0
    w_trellis = _make_trellis_weight(out_qsa, k_qsa, group_size=256, device="cuda", seed=2301)
    w_i8 = ConvRotInt8Tensor.from_hp(
        torch.randn(out_qsa, k_qsa, device="cuda", dtype=torch.bfloat16) * 0.05, group_size=256
    )

    launches, hook = _record_triton_launches()
    with torch.inference_mode():
        triton.knobs.runtime.launch_enter_hook.add(hook)
        try:
            prep_trellis = prepare_input(x_dec, w_trellis, input_gate=gate_dec)
            prep_int8 = prepare_input(x_dec, w_i8, input_gate=gate_dec)
            torch.cuda.synchronize()
        finally:
            triton.knobs.runtime.launch_enter_hook.remove(hook)
        assert launches.count("rms_norm_rotate_quantize_rows_kernel") == 2
        assert torch.equal(prep_trellis.data, prep_int8.data)
        assert prep_trellis.scale is not None
        assert prep_int8.scale is not None
        assert torch.equal(prep_trellis.scale, prep_int8.scale)
        # End-to-end Trellis linear_projections matches prepare_input + linear_prepared.
        (out_trellis_e2e,) = linear_projections(x_dec, [w_trellis], input_gate=gate_dec)
        out_trellis_ref = linear_prepared(prep_trellis, w_trellis)
        torch.testing.assert_close(out_trellis_e2e, out_trellis_ref, atol=0.0, rtol=0.0)

        # 1-D decode vector [K] + 1-D per-head gate [H] fuses cleanly on GPU.
        (out_1d_gpu,) = linear_projections(x_dec[0, 0], [w_i8], input_gate=gate_dec[0, 0, :24])
        exp_1d_gpu = linear_prepared(
            prepare_input(_reference_gate(x_dec[0, 0], gate_dec[0, 0, :24], "sigmoid"), w_i8), w_i8
        )
        torch.testing.assert_close(out_1d_gpu, exp_1d_gpu, atol=2e-2, rtol=2e-2)

        xs = torch.randn(2, 8, 512, device="cuda", dtype=torch.bfloat16) * 0.3
        gs = torch.randn(2, 8, 8, device="cuda", dtype=torch.float32) * 2.0
        w_dyn = ConvRotInt8Tensor.from_hp(
            torch.randn(128, 512, device="cuda", dtype=torch.bfloat16) * 0.05, group_size=64
        )
        w_3d = ConvRotInt8Tensor.from_hp(
            torch.randn(2, 128, 512, device="cuda", dtype=torch.bfloat16) * 0.05, group_size=64
        )
        prep_3d = prepare_input(xs, w_3d, input_gate=gs)
        prep_2d_ref = prepare_input(xs, w_dyn, input_gate=gs)
        assert torch.equal(prep_3d.data, prep_2d_ref.data)
        assert prep_3d.scale is not None
        assert prep_2d_ref.scale is not None
        assert torch.equal(prep_3d.scale, prep_2d_ref.scale)


@pytest.mark.gpu
@_REQUIRES_INT8_LINEAR
def test_gpu_input_gate_static_residual_wide_and_fallback() -> None:
    """Verify static scale, residual + heterogeneous siblings, wide two-pass K>8192, fallback."""
    torch.manual_seed(2350)
    with torch.inference_mode():
        w_static = ConvRotInt8Tensor.from_hp(
            torch.randn(128, 512, device="cuda", dtype=torch.bfloat16) * 0.05,
            group_size=64,
            act_per_tensor_scale=torch.tensor(0.02, device="cuda", dtype=torch.float32),
        )
        xs = torch.randn(2, 8, 512, device="cuda", dtype=torch.bfloat16) * 0.3
        gs = torch.randn(2, 8, 8, device="cuda", dtype=torch.float32) * 2.0
        gs[0, 0] = -math.inf
        gs[0, 1] = math.inf
        (out_static,) = linear_projections(xs, [w_static], input_gate=gs)
        exp_static = linear_prepared(
            prepare_input(_reference_gate(xs, gs, "sigmoid"), w_static), w_static
        )
        torch.testing.assert_close(out_static, exp_static, atol=2e-2, rtol=2e-2)

        w_dense = torch.randn(128, 512, device="cuda", dtype=torch.bfloat16) * 0.05
        w_dyn = ConvRotInt8Tensor.from_hp(w_dense, group_size=64)
        res_het = torch.randn_like(xs) * 0.2
        res_exp = (res_het.float() + xs.float()).to(xs.dtype)
        y_d, y_q = linear_projections(xs, [w_dense, w_dyn], residual=res_het, input_gate=gs)
        torch.testing.assert_close(res_het, res_exp, atol=0.0, rtol=0.0)
        gated_res = _reference_gate(res_exp, gs, "sigmoid")
        torch.testing.assert_close(y_d, functional.linear(gated_res, w_dense), atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(
            y_q, linear_prepared(prepare_input(gated_res, w_dyn), w_dyn), atol=2e-2, rtol=2e-2
        )

        k_wide = 9216
        xw = torch.randn(1, 8, k_wide, device="cuda", dtype=torch.bfloat16) * 0.3
        gw = torch.randn(1, 8, 72, device="cuda", dtype=torch.bfloat16) * 2.0
        ww_hp = torch.randn(128, k_wide, device="cuda", dtype=torch.bfloat16) * 0.02
        ww = ConvRotInt8Tensor.from_hp(ww_hp, group_size=64)
        (out_wide,) = linear_projections(xw, [ww], input_gate=gw)
        exp_wide = linear_prepared(prepare_input(_reference_gate(xw, gw, "sigmoid"), ww), ww)
        torch.testing.assert_close(out_wide, exp_wide, atol=3e-2, rtol=3e-2)

        g_non2d = torch.randn(8, 2, 512, device="cuda", dtype=torch.bfloat16).transpose(0, 1)
        (out_fb,) = linear_projections(xs, [w_dyn], input_gate=g_non2d)
        exp_fb = linear_prepared(
            prepare_input(_reference_gate(xs, g_non2d, "sigmoid"), w_dyn), w_dyn
        )
        torch.testing.assert_close(out_fb, exp_fb, atol=2e-2, rtol=2e-2)


@pytest.mark.gpu
@_REQUIRES_INT8_LINEAR
@pytest.mark.parametrize("gate_cols", [32, 4096])
def test_gpu_input_gate_torch_compile_dynamic_and_cuda_graph(gate_cols: int) -> None:
    """Verify dynamic fullgraph torch.compile (1 compile across Q) and CUDA/HIP Graph replay."""
    torch.manual_seed(2400 + gate_cols)
    k_features, out_features = 4096, 256
    w_hp = torch.randn(out_features, k_features, device="cuda", dtype=torch.bfloat16) * 0.05
    b = torch.randn(out_features, device="cuda", dtype=torch.bfloat16) * 0.1
    w = ConvRotInt8Tensor.from_hp(w_hp, group_size=64)

    inductor = torch._dynamo.lookup_backend("inductor")
    compile_count = 0

    def _counting_inductor(gm: torch.fx.GraphModule, example_inputs: list[object]):
        nonlocal compile_count
        compile_count += 1
        return inductor(gm, example_inputs)

    @torch.compile(backend=_counting_inductor, fullgraph=True, dynamic=True)
    def _compiled_fn(xt: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        return linear_projections(xt, [(w, b)], input_gate=gt, input_gate_type="sigmoid")[0]

    torch._dynamo.reset()
    try:
        with torch.inference_mode():
            for idx, seq in enumerate((17, 130, 257)):
                xt = torch.randn(1, seq, k_features, device="cuda", dtype=torch.bfloat16) * 0.3
                gt = torch.randn(1, seq, gate_cols, device="cuda", dtype=torch.bfloat16) * 2.0
                got = _compiled_fn(xt, gt)
                exp = linear_projections(xt, [(w, b)], input_gate=gt, input_gate_type="sigmoid")[0]
                torch.testing.assert_close(got, exp, atol=2e-2, rtol=2e-2)
                if idx == 0:
                    warmup_compiles = compile_count
            assert compile_count == warmup_compiles
            # Also verify static decode shape (seq=1) compiles cleanly under fullgraph=True.
            x1 = torch.randn(1, 1, k_features, device="cuda", dtype=torch.bfloat16) * 0.3
            g1 = torch.randn(1, 1, gate_cols, device="cuda", dtype=torch.bfloat16) * 2.0
            torch.testing.assert_close(
                _compiled_fn(x1, g1),
                linear_projections(x1, [(w, b)], input_gate=g1, input_gate_type="sigmoid")[0],
                atol=2e-2,
                rtol=2e-2,
            )
    finally:
        torch._dynamo.reset()

    # CUDA/HIP Graph capture & replay for QSA decode (B=1, Q=1).
    x_buf = torch.randn(1, 1, k_features, device="cuda", dtype=torch.bfloat16) * 0.3
    g_buf = torch.randn(1, 1, gate_cols, device="cuda", dtype=torch.bfloat16) * 2.0
    with torch.inference_mode():
        # Warmup before capture.
        for _ in range(2):
            _ = linear_projections(x_buf, [(w, b)], input_gate=g_buf)[0]
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out_buf = linear_projections(x_buf, [(w, b)], input_gate=g_buf)[0]
        for step in range(2):
            x_new = torch.randn_like(x_buf) * (0.3 + 0.1 * step)
            g_new = torch.randn_like(g_buf) * 2.0
            x_buf.copy_(x_new)
            g_buf.copy_(g_new)
            graph.replay()
            expected = linear_projections(x_new, [(w, b)], input_gate=g_new)[0]
            torch.testing.assert_close(out_buf, expected, atol=0.0, rtol=0.0)
