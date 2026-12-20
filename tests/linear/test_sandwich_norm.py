"""Tests for fused sandwich ``input_norm`` in ``prepare_input`` and ``linear_projections``."""

from __future__ import annotations

import math

import pytest
import torch
from _accelerators import convrot_int8_w8a8_available
from _trellis_fixtures import make_trellis_2d, make_trellis_3d
from _triton_inspection import capture_triton_launches
from torch._dynamo.testing import CompileCounterWithBackend
from torch.nn import functional as F  # noqa: N812

from piper_kernels._rms_norm.reference import rms_norm_reference
from piper_kernels.ops import Activation, Norm, linear, linear_projections, prepare_input
from piper_kernels.weights import ConvRotInt8Tensor

_REQUIRES_INT8_LINEAR = pytest.mark.skipif(
    not convrot_int8_w8a8_available(),
    reason="native ConvRot INT8 linear GPU required",
)


def _sandwich_reference(
    x: torch.Tensor,
    residual: torch.Tensor,
    input_norm: Norm,
    norm: Norm | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(output, updated_residual)`` without mutating ``residual``."""
    res_copy = residual.clone()
    out = rms_norm_reference(
        x,
        None if norm is None else norm._weight,
        gate=None if norm is None else norm._gate,
        gate_type="silu" if norm is None else norm._gate_type,
        norm_before_gate=True if norm is None else norm._norm_before_gate,
        eps=1e-6 if norm is None else norm._eps_value,
        weight_offset=0.0 if norm is None else norm._weight_offset_value,
        residual=res_copy,
        input_norm=input_norm,
        has_rms_norm=norm is not None,
    )
    return out, res_copy


def test_sandwich_input_norm_validation_errors() -> None:
    """Validate contracts, aliasing, autograd, and CPU rejection without mutation."""
    x = torch.randn(2, 4, 64, dtype=torch.bfloat16)
    res = torch.randn_like(x)
    w = torch.randn(32, 64, dtype=torch.bfloat16)
    in_w = torch.randn(64, dtype=torch.bfloat16)
    out_w = torch.randn(64, dtype=torch.bfloat16)
    gate = torch.randn_like(x)

    with pytest.raises(ValueError, match="input_norm requires residual"):
        prepare_input(x, w, input_norm=Norm.rms(in_w))
    with pytest.raises(ValueError, match="input_norm requires residual"):
        linear_projections(x, [w], input_norm=Norm.rms(in_w))
    with pytest.raises(TypeError, match="prepare_input input_norm must be a Norm"):
        prepare_input(x, w, residual=res, input_norm=in_w)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="does not support Norm\\.layer"):
        prepare_input(x, w, residual=res, input_norm=Norm.layer(in_w))
    with pytest.raises(ValueError, match="does not support gated Norm"):
        prepare_input(x, w, residual=res, input_norm=Norm.rms(in_w, gate=gate))
    with pytest.raises(ValueError, match="Cannot combine residual, norm, or input_gate"):
        prepare_input(
            x, w, residual=res, input_norm=Norm.rms(in_w), activation=Activation.gelu_tanh()
        )
    with pytest.raises(ValueError, match="input_norm\\.weight must have shape"):
        prepare_input(x, w, residual=res, input_norm=Norm.rms(torch.randn(32, dtype=x.dtype)))
    with pytest.raises(ValueError, match="input_norm\\.weight must have shape"):
        prepare_input(x, w, residual=res, input_norm=Norm.rms(torch.randn(4, 64, dtype=x.dtype)))
    with pytest.raises(ValueError, match="input_norm cannot be combined with 2-D grouped norm"):
        prepare_input(
            x,
            w,
            residual=res,
            input_norm=Norm.rms(in_w),
            norm=Norm.rms(torch.randn(4, 64, dtype=x.dtype)),
        )

    prep_plain = prepare_input(x, w)
    with pytest.raises(ValueError, match="Cannot combine PreparedActivation"):
        linear_projections(prep_plain, [w], residual=res, input_norm=Norm.rms(in_w))

    w_i8_cpu = ConvRotInt8Tensor.from_hp(torch.randn(64, 64, dtype=torch.bfloat16), group_size=64)
    with pytest.raises(TypeError, match="input_norm\\.weight must be an unquantized"):
        prepare_input(x, w, residual=res, input_norm=Norm.rms(w_i8_cpu))

    res_sentinel = torch.full_like(x, 3.0)
    alias_buf = torch.randn(2, 4, 64, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="norm_out must be disjoint from input_norm\\.weight"):
        prepare_input(
            x,
            w,
            residual=res_sentinel,
            input_norm=Norm.rms(alias_buf[0, 0]),
            norm=Norm.rms(out_w),
            norm_out=alias_buf,
        )
    assert torch.equal(res_sentinel, torch.full_like(res_sentinel, 3.0))

    with pytest.raises(ValueError, match="residual must be disjoint from input_norm\\.weight"):
        prepare_input(x, w, residual=res_sentinel, input_norm=Norm.rms(res_sentinel[0, 0]))
    assert torch.equal(res_sentinel, torch.full_like(res_sentinel, 3.0))

    in_w_grad = torch.randn(64, dtype=torch.bfloat16, requires_grad=True)
    with pytest.raises(RuntimeError, match="autograd"):
        prepare_input(x, w, residual=res.clone(), input_norm=Norm.rms(in_w_grad))

    # CPU is rejected before mutating residual across quantized, dense, and empty projections.
    for call in (
        lambda: prepare_input(x, w_i8_cpu, residual=res_sentinel, input_norm=Norm.rms(in_w)),
        lambda: prepare_input(x, w, residual=res_sentinel, input_norm=Norm.rms(in_w)),
        lambda: prepare_input(
            x, w, residual=res_sentinel, input_norm=Norm.rms(in_w), norm=Norm.rms(out_w)
        ),
        lambda: linear_projections(x, [], residual=res_sentinel, input_norm=Norm.rms(in_w)),
        lambda: linear_projections(x, [], residual=res_sentinel, norm=Norm.rms(out_w)),
    ):
        with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
            call()
        assert torch.equal(res_sentinel, torch.full_like(res_sentinel, 3.0))


def test_sandwich_input_norm_meta_tracing() -> None:
    """Verify meta tracing across dense 2-D, dense 3-D, quantized, and empty projections."""
    xm = torch.empty(2, 4, 64, device="meta", dtype=torch.bfloat16)
    rm = torch.empty_like(xm)
    wm = torch.empty(32, 64, device="meta", dtype=torch.bfloat16)
    wm3 = torch.empty(2, 32, 64, device="meta", dtype=torch.bfloat16)
    in_wm = torch.empty(64, device="meta", dtype=torch.bfloat16)
    out_wm = torch.empty(64, device="meta", dtype=torch.bfloat16)
    wi8_meta = ConvRotInt8Tensor.from_quantized(
        torch.empty(64, 64, device="meta", dtype=torch.int8),
        torch.empty(64, 1, device="meta", dtype=torch.float32),
        group_size=64,
        logical_dtype=torch.bfloat16,
    )
    in_cfg_m = Norm.rms(in_wm, eps=1e-5, weight_offset=1.0)
    out_cfg_m = Norm.rms(out_wm, eps=1e-5, weight_offset=1.0)
    assert prepare_input(xm, wm, residual=rm, input_norm=in_cfg_m, norm=out_cfg_m).data.shape == (
        2,
        4,
        64,
    )
    assert prepare_input(xm, wm, residual=rm, input_norm=in_cfg_m).data.shape == (2, 4, 64)
    assert prepare_input(xm, wm3, residual=rm, input_norm=in_cfg_m, norm=out_cfg_m).data.shape == (
        2,
        4,
        64,
    )
    p_i8_m = prepare_input(xm, wi8_meta, residual=rm, input_norm=in_cfg_m, norm=out_cfg_m)
    assert p_i8_m.data.shape == (2, 4, 64)
    assert p_i8_m.scale is not None
    assert p_i8_m.scale.shape == (2, 4)
    assert linear_projections(xm, [], residual=rm, input_norm=in_cfg_m) == ()


@pytest.mark.gpu
@_REQUIRES_INT8_LINEAR
@pytest.mark.parametrize("hidden_dim", [256, 9216], ids=["single-pass", "two-pass"])
def test_sandwich_input_norm_gpu_unquantized_and_empty_projections(hidden_dim: int) -> None:
    """Verify fused L0 rms_norm_kernel handles dense norm=None, input_gate, and empty projs."""
    device = "cuda"
    dtype = torch.bfloat16
    torch.manual_seed(2201 + hidden_dim)
    x = torch.randn(2, 3, hidden_dim, device=device, dtype=dtype)
    res_base = torch.randn_like(x)
    w1 = torch.randn(48, hidden_dim, device=device, dtype=dtype) * (1.0 / math.sqrt(hidden_dim))
    b1 = torch.randn(48, device=device, dtype=dtype) * 0.1
    w2 = torch.randn(32, hidden_dim, device=device, dtype=dtype) * (1.0 / math.sqrt(hidden_dim))
    in_w = torch.randn(hidden_dim, device=device, dtype=dtype)
    in_cfg = Norm.rms(in_w, eps=1e-5, weight_offset=1.0)
    exp_a, exp_res = _sandwich_reference(x, res_base, in_cfg)

    with torch.inference_mode():
        # Dense prepare_input with input_norm + residual (norm=None): fused kernel & disjoint data.
        res_a = res_base.clone()
        with capture_triton_launches() as launches_a:
            prep_a = prepare_input(x, w1, residual=res_a, input_norm=in_cfg)
        assert launches_a == ["rms_norm_kernel"], launches_a
        assert prep_a.data is not res_a
        torch.testing.assert_close(res_a, exp_res, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(
            linear(prep_a, w1, b1), F.linear(exp_a, w1, b1), rtol=2e-2, atol=2e-2
        )

        # Dense linear_projections with input_norm + residual + broadcast input_gate.
        g = torch.randn(2, 3, 8, device=device, dtype=dtype)
        res_g = res_base.clone()
        with capture_triton_launches() as launches_g:
            y1_g, y2_g = linear_projections(
                x,
                [(w1, b1), w2],
                residual=res_g,
                input_norm=in_cfg,
                input_gate=g,
                input_gate_type="sigmoid",
            )
        assert "rms_norm_kernel" in launches_g, launches_g
        torch.testing.assert_close(res_g, exp_res, rtol=1e-2, atol=1e-2)
        gated_exp = (
            exp_a.float() * torch.sigmoid(g.float().repeat_interleave(hidden_dim // 8, dim=-1))
        ).to(dtype)
        torch.testing.assert_close(y1_g, F.linear(gated_exp, w1, b1), rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(y2_g, F.linear(gated_exp, w2), rtol=2e-2, atol=2e-2)

        # Empty projections update residual in place via single fused kernel (no extra output).
        res_empty = res_base.clone()
        with capture_triton_launches() as launches_empty:
            assert linear_projections(x, [], residual=res_empty, input_norm=in_cfg) == ()
        assert launches_empty == ["rms_norm_kernel"], launches_empty
        torch.testing.assert_close(res_empty, exp_res, rtol=1e-2, atol=1e-2)


@pytest.mark.gpu
@_REQUIRES_INT8_LINEAR
@pytest.mark.parametrize(
    ("hidden_dim", "group_size"),
    [
        pytest.param(512, 256, id="d512-single"),
        pytest.param(6656, 256, id="d6656-muse-single"),
        pytest.param(9216, 256, id="d9216-twopass"),
    ],
)
@pytest.mark.parametrize("with_post_norm", [True, False], ids=["sandwich", "input-norm-only"])
def test_sandwich_input_norm_gpu_convrot_int8_and_trellis_fused(
    hidden_dim: int,
    group_size: int,
    with_post_norm: bool,
) -> None:
    """Verify fused single-kernel sandwich norm + ConvRot + INT8 across INT8, Trellis, and dense."""
    device = "cuda"
    dtype = torch.bfloat16
    torch.manual_seed(2300 + hidden_dim + int(with_post_norm))

    x = torch.randn(2, 3, hidden_dim, device=device, dtype=dtype)
    res_base = torch.randn_like(x)
    in_w = torch.randn(hidden_dim, device=device, dtype=dtype)
    out_w = torch.randn(hidden_dim, device=device, dtype=dtype)
    in_cfg = Norm.rms(in_w, eps=1e-5, weight_offset=1.0)
    out_cfg = Norm.rms(out_w, eps=1e-6, weight_offset=1.0) if with_post_norm else None

    w_hp = torch.randn(64, hidden_dim, device=device, dtype=dtype) * (1.0 / math.sqrt(hidden_dim))
    w_i8 = ConvRotInt8Tensor.from_hp(w_hp, group_size=group_size)
    w_trellis = make_trellis_2d(64, hidden_dim, dtype=dtype, device=device, group_size=group_size)
    w_i8_3d = ConvRotInt8Tensor.from_hp(
        torch.randn(2, 64, hidden_dim, device=device, dtype=dtype) * (1.0 / math.sqrt(hidden_dim)),
        group_size=group_size,
    )

    exp_normed, exp_res = _sandwich_reference(x, res_base, in_cfg, out_cfg)
    ref_prep = prepare_input(exp_normed, w_i8)

    with torch.inference_mode():
        # 1. ConvRotInt8Tensor 2-D: verify single fused kernel launch + norm_out + exact parity.
        res_i8 = res_base.clone()
        norm_out_buf = torch.empty_like(x) if with_post_norm else None
        with capture_triton_launches() as launches:
            prep_i8 = prepare_input(
                x,
                w_i8,
                residual=res_i8,
                input_norm=in_cfg,
                norm=out_cfg,
                norm_out=norm_out_buf,
            )
        assert launches == ["convrot_int8_rms_norm_rotate_quantize_rows_kernel"], launches
        torch.testing.assert_close(res_i8, exp_res, rtol=1e-2, atol=1e-2)
        if norm_out_buf is not None:
            torch.testing.assert_close(norm_out_buf, exp_normed, rtol=1e-2, atol=1e-2)
        assert prep_i8.scale is not None
        assert ref_prep.scale is not None
        assert int((prep_i8.data.int() - ref_prep.data.int()).abs().max().item()) <= 1
        torch.testing.assert_close(prep_i8.scale, ref_prep.scale, rtol=1e-3, atol=1e-3)
        torch.testing.assert_close(
            linear(prep_i8, w_i8), linear(ref_prep, w_i8), rtol=3e-2, atol=3e-2
        )

        # 2. ConvRotTrellisTensor 2-D shares identical rotated INT8 preparation.
        res_tr = res_base.clone()
        with capture_triton_launches() as tr_launches:
            prep_tr = prepare_input(x, w_trellis, residual=res_tr, input_norm=in_cfg, norm=out_cfg)
        assert tr_launches == ["convrot_int8_rms_norm_rotate_quantize_rows_kernel"], tr_launches
        torch.testing.assert_close(res_tr, exp_res, rtol=1e-2, atol=1e-2)
        assert int((prep_tr.data.int() - ref_prep.data.int()).abs().max().item()) <= 1
        torch.testing.assert_close(
            linear(prep_tr, w_trellis), linear(ref_prep, w_trellis), rtol=3e-2, atol=5e-2
        )

        # 3. 3-D MoE weight (ConvRotInt8Tensor).
        res_moe = res_base.clone()
        with capture_triton_launches() as moe_launches:
            prep_moe = prepare_input(x, w_i8_3d, residual=res_moe, input_norm=in_cfg, norm=out_cfg)
        assert moe_launches == ["convrot_int8_rms_norm_rotate_quantize_rows_kernel"], moe_launches
        torch.testing.assert_close(res_moe, exp_res, rtol=1e-2, atol=1e-2)
        assert prep_moe.data.shape == x.shape

        # 4. Heterogeneous linear_projections (dense + INT8 + Trellis): residual updated ONCE!
        res_mix = res_base.clone()
        y_dense, y_i8, y_tr = linear_projections(
            x, [w_hp, w_i8, w_trellis], residual=res_mix, input_norm=in_cfg, norm=out_cfg
        )
        torch.testing.assert_close(res_mix, exp_res, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(y_dense, F.linear(exp_normed, w_hp), rtol=3e-2, atol=3e-2)
        torch.testing.assert_close(y_i8, linear(ref_prep, w_i8), rtol=3e-2, atol=3e-2)
        torch.testing.assert_close(y_tr, linear(ref_prep, w_trellis), rtol=3e-2, atol=5e-2)


@pytest.mark.gpu
@_REQUIRES_INT8_LINEAR
def test_sandwich_input_norm_gpu_input_gate_and_moe_trellis() -> None:
    """Verify input_gate composition and 3-D MoE Trellis with input_norm."""
    device = "cuda"
    dtype = torch.bfloat16
    torch.manual_seed(2401)

    with torch.inference_mode():
        w_i8 = ConvRotInt8Tensor.from_hp(
            torch.randn(64, 512, device=device, dtype=dtype) * 0.05, group_size=256
        )
        x_ig = torch.randn(3, 512, device=device, dtype=dtype)
        r_ig = torch.randn_like(x_ig)
        g_ig = torch.randn(3, 8, device=device, dtype=dtype)
        in_w_ig = torch.randn(512, device=device, dtype=dtype)
        in_cfg_ig = Norm.rms(in_w_ig, eps=1e-5, weight_offset=1.0)
        exp_ig_res_out, exp_r_ig = _sandwich_reference(x_ig, r_ig, in_cfg_ig)
        exp_ig_gated = (
            exp_ig_res_out.float() * torch.sigmoid(g_ig.float().repeat_interleave(64, dim=-1))
        ).to(dtype)
        with capture_triton_launches() as ig_launches:
            prep_ig = prepare_input(
                x_ig,
                w_i8,
                residual=r_ig,
                input_norm=in_cfg_ig,
                input_gate=g_ig,
                input_gate_type="sigmoid",
            )
        assert ig_launches == ["convrot_int8_rms_norm_rotate_quantize_rows_kernel"], ig_launches
        torch.testing.assert_close(r_ig, exp_r_ig, rtol=1e-2, atol=1e-2)
        ref_prep_ig = prepare_input(exp_ig_gated, w_i8)
        torch.testing.assert_close(
            linear(prep_ig, w_i8), linear(ref_prep_ig, w_i8), rtol=2e-2, atol=2e-2
        )

        w_tr_3d = make_trellis_3d(2, 64, 512, dtype=dtype, device=device, group_size=256)
        r_tr3 = torch.randn(3, 512, device=device, dtype=dtype)
        exp_tr3, exp_r_tr3 = _sandwich_reference(x_ig, r_tr3, in_cfg_ig, Norm.rms(in_w_ig))
        prep_tr3 = prepare_input(
            x_ig, w_tr_3d, residual=r_tr3, input_norm=in_cfg_ig, norm=Norm.rms(in_w_ig)
        )
        torch.testing.assert_close(r_tr3, exp_r_tr3, rtol=1e-2, atol=1e-2)
        assert prep_tr3.data.shape == exp_tr3.shape

        # Strided input_norm.weight, norm_before_gate=False, and static act scale (1-pass & 2-pass).
        for dim in (512, 9216):
            xd = torch.randn(2, dim, device=device, dtype=dtype)
            rd0 = torch.randn_like(xd)
            gd = torch.randn_like(xd)
            in_w_strided = torch.randn(dim * 2, device=device, dtype=dtype)[::2]
            out_w_d = torch.randn(dim, device=device, dtype=dtype)
            in_d = Norm.rms(in_w_strided, eps=1e-5, weight_offset=0.5)
            out_d = Norm.rms(
                out_w_d,
                eps=1e-6,
                weight_offset=1.0,
                gate=gd,
                gate_type="sigmoid",
                norm_before_gate=False,
            )
            act_scale = torch.tensor(0.05, device=device, dtype=torch.float32)
            w_static = ConvRotInt8Tensor.from_hp(
                torch.randn(64, dim, device=device, dtype=dtype) * (1.0 / math.sqrt(dim)),
                group_size=256,
                act_per_tensor_scale=act_scale,
            )
            rd = rd0.clone()
            with capture_triton_launches() as d_launches:
                p_d = prepare_input(xd, w_static, residual=rd, input_norm=in_d, norm=out_d)
            assert d_launches == ["convrot_int8_rms_norm_rotate_quantize_rows_kernel"], d_launches
            exp_d, exp_rd = _sandwich_reference(xd, rd0, in_d, out_d)
            ref_d = prepare_input(exp_d, w_static)
            torch.testing.assert_close(rd, exp_rd, rtol=1e-2, atol=1e-2)
            assert int((p_d.data.int() - ref_d.data.int()).abs().max().item()) <= 1
            assert p_d.scale is not None
            assert ref_d.scale is not None
            torch.testing.assert_close(p_d.scale, ref_d.scale, rtol=0.0, atol=0.0)


@pytest.mark.gpu
@_REQUIRES_INT8_LINEAR
def test_sandwich_input_norm_gpu_compile_and_cudagraph() -> None:
    """Verify dynamic fullgraph torch.compile and CUDA/HIP Graph replay with input_norm."""
    device = "cuda"
    dtype = torch.bfloat16
    torch.manual_seed(2402)
    torch.compiler.reset()
    w_c = ConvRotInt8Tensor.from_hp(
        torch.randn(64, 512, device=device, dtype=dtype) * 0.05, group_size=256
    )
    wi_c = torch.randn(512, device=device, dtype=dtype)
    wo_c = torch.randn(512, device=device, dtype=dtype)
    in_c = Norm.rms(wi_c, eps=1e-5, weight_offset=1.0)
    out_c = Norm.rms(wo_c, eps=1e-6, weight_offset=1.0)
    counter = CompileCounterWithBackend("inductor")
    compiled = torch.compile(
        lambda inp, r_: linear_projections(inp, [w_c], residual=r_, input_norm=in_c, norm=out_c)[0],
        backend=counter,
        fullgraph=True,
        dynamic=True,
    )
    with torch.inference_mode():
        for rows in (2, 5, 9):
            xc = torch.randn(rows, 512, device=device, dtype=dtype)
            rc = torch.randn_like(xc)
            rc_eager = rc.clone()
            yc = compiled(xc, rc)
            (ye,) = linear_projections(xc, [w_c], residual=rc_eager, input_norm=in_c, norm=out_c)
            torch.testing.assert_close(rc, rc_eager, rtol=0.0, atol=0.0)
            torch.testing.assert_close(yc, ye, rtol=1e-2, atol=1e-2)
    assert counter.frame_count == 1

    with torch.inference_mode():
        sx = torch.randn(3, 512, device=device, dtype=dtype)
        sr = torch.randn_like(sx)
        _ = linear_projections(sx, [w_c], residual=sr.clone(), input_norm=in_c, norm=out_c)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            (sy,) = linear_projections(sx, [w_c], residual=sr, input_norm=in_c, norm=out_c)
        nx = torch.randn_like(sx)
        nr = torch.randn_like(sr)
        nr_eager = nr.clone()
        sx.copy_(nx)
        sr.copy_(nr)
        graph.replay()
        torch.cuda.synchronize()
        (ye_g,) = linear_projections(nx, [w_c], residual=nr_eager, input_norm=in_c, norm=out_c)
        torch.testing.assert_close(sr, nr_eager, rtol=0.0, atol=0.0)
        torch.testing.assert_close(sy, ye_g, rtol=0.0, atol=0.0)
