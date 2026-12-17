"""Core tensor, validation, reference, and tuning contracts for ``ConvRotTrellisTensor``."""

from __future__ import annotations

import io
from dataclasses import replace
from typing import Any

import pytest
import torch
from _compile_capture import TargetCapturePass
from _trellis_fixtures import uniform_to_variable
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.autograd import forward_ad
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch.nn import functional as F  # noqa: N812

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops import linear, linear_projections, prepare_input
from piper_kernels.ops._linear.convrot.trellis import reference as trellis_reference
from piper_kernels.ops._linear.convrot.trellis._nvidia import backend as nvidia_backend
from piper_kernels.ops._linear.convrot.trellis._nvidia import tuning as nvidia_tuning
from piper_kernels.ops._linear.convrot.trellis.contracts import LinearPlanInputs
from piper_kernels.weights import ConvRotTrellisTensor
from piper_kernels.weights.trellis import TrellisHessian

from ._helpers import (
    gpu_mark,
    make_trellis_inputs,
    make_weight,
    nvidia_mark,
    plan_nvidia_gemm,
    plan_nvidia_gemv,
    row_offsets_from_widths,
    tolerance,
    variable_row_widths,
)


def test_from_quantized_reuses_contiguous_storage_and_canonicalizes_strided() -> None:
    bitstreams, block_scales, scale, offsets = make_trellis_inputs(8, 256, block_size=128)
    flat_scale = scale.view(-1)
    reused = ConvRotTrellisTensor.from_quantized(
        bitstreams,
        block_scales,
        flat_scale,
        offsets,
        block_size=128,
        group_size=64,
        logical_dtype=torch.float16,
    )
    assert reused.shape == (8, 256)
    assert reused.dtype is torch.float16
    assert reused.scale.shape == (8, 1)
    assert reused.bitstreams.data_ptr() == bitstreams.data_ptr()
    assert reused.block_scales.data_ptr() == block_scales.data_ptr()
    assert reused.scale.data_ptr() == flat_scale.data_ptr()
    assert reused.row_offsets.data_ptr() == offsets.data_ptr()

    var_offsets = row_offsets_from_widths(variable_row_widths(8, 128))
    var_bs = torch.randint(0, 256, (2 * int(var_offsets[-1].item()),), dtype=torch.uint8)
    var_reused = ConvRotTrellisTensor.from_quantized(
        var_bs, block_scales, flat_scale, var_offsets, block_size=128, group_size=64
    )
    assert var_reused.bitstreams.data_ptr() == var_bs.data_ptr()
    assert var_reused.row_offsets.data_ptr() == var_offsets.data_ptr()

    strided_bs = torch.stack((bitstreams, bitstreams), dim=-1)[..., 0]
    strided_sc = block_scales.t().contiguous().t()
    strided_scale = torch.stack((flat_scale, flat_scale), dim=1)[:, 0]
    strided_offsets = torch.stack((offsets, offsets), dim=1)[:, 0]
    assert not strided_bs.is_contiguous()
    assert not strided_scale.is_contiguous()
    assert not strided_offsets.is_contiguous()
    canon = ConvRotTrellisTensor.from_quantized(
        strided_bs, strided_sc, strided_scale, strided_offsets, block_size=128, group_size=64
    )
    assert canon.bitstreams.is_contiguous()
    assert canon.block_scales.is_contiguous()
    assert canon.scale.is_contiguous()
    assert canon.row_offsets.is_contiguous()
    assert torch.equal(canon.dequantize(torch.float32), reused.dequantize(torch.float32))


def test_from_hp_cpu_rejection() -> None:
    with pytest.raises(ValueError, match="NVIDIA CUDA device"):
        ConvRotTrellisTensor.from_hp(
            torch.randn(4, 256, dtype=torch.bfloat16), group_size=64, code_bits=4.5
        )
    with pytest.raises(ValueError, match="NVIDIA CUDA device"):
        ConvRotTrellisTensor.from_hp(
            torch.randn(4, 256, dtype=torch.bfloat16),
            group_size=64,
            code_bits=torch.tensor([3.0, 4.0, 4.5, 5.0]),
        )
    with pytest.raises(ValueError, match="hessian_damping requires hessian"):
        ConvRotTrellisTensor.from_hp(
            torch.randn(4, 256, dtype=torch.bfloat16),
            group_size=64,
            code_bits=4.5,
            hessian_damping=0.01,
        )


@pytest.mark.gpu
@nvidia_mark
def test_gpu_from_hp_forwards_hessian() -> None:
    torch.manual_seed(995)
    weight = (torch.randn(16, 512, dtype=torch.bfloat16, device="cuda") * 0.02).contiguous()
    hessian = torch.eye(512, device="cuda") + 0.25
    factor = TrellisHessian.from_hessian(hessian, group_size=256)
    direct_pre = ConvRotTrellisTensor.from_hp(weight, group_size=256, code_bits=3.0, hessian=factor)
    direct_raw = ConvRotTrellisTensor.from_hp(
        weight, group_size=256, code_bits=3.0, hessian=hessian
    )
    assert torch.equal(direct_pre.bitstreams, direct_raw.bitstreams)
    assert torch.equal(direct_pre.block_scales, direct_raw.block_scales)
    assert torch.equal(direct_pre.scale, direct_raw.scale)
    x = torch.randn(4, 512, dtype=torch.bfloat16, device="cuda") * 0.1
    rtol, atol = tolerance(torch.bfloat16)
    torch.testing.assert_close(
        F.linear(x, direct_pre), F.linear(x, direct_pre.dequantize()), rtol=rtol, atol=atol
    )


def test_views_transpose_conversion_serialization_and_matmul_contracts() -> None:
    weight = make_weight(
        7,
        256,
        block_size=128,
        group_size=64,
        dtype=torch.bfloat16,
        row_widths=variable_row_widths(7, 128),
    )
    x = torch.randn(3, 256, dtype=torch.bfloat16)
    bias = torch.randn(7, dtype=torch.float32)

    assert weight.t().shape == (256, 7)
    assert weight.transpose(0, 1).transposed
    assert weight.mT.transposed
    assert weight.permute(1, 0).transposed
    assert torch._C._is_alias_of(weight.t(), weight)
    assert torch.equal(weight.t().dequantize(torch.float32), weight.dequantize(torch.float32).t())
    assert torch.equal(weight.view(weight.shape).dequantize(), weight.dequantize())
    assert torch.equal(
        weight.as_strided(weight.shape, weight.stride()).dequantize(), weight.dequantize()
    )
    assert torch.equal(weight.clone().dequantize(), weight.dequantize())
    assert torch.equal(weight.detach().dequantize(), weight.dequantize())

    fp16 = weight.to(torch.float16)
    assert fp16.dtype is torch.float16
    assert fp16.bitstreams is weight.bitstreams
    copied = weight.to(dtype=torch.float32, copy=True)
    assert copied.dtype is torch.float32
    assert not torch._C._is_alias_of(copied, weight)

    buf = io.BytesIO()
    torch.save(weight.t(), buf)
    buf.seek(0)
    loaded = torch.load(buf, weights_only=False)
    assert type(loaded) is ConvRotTrellisTensor
    assert loaded.transposed
    assert torch.equal(loaded.dequantize(torch.float32), weight.t().dequantize(torch.float32))

    for call in (
        lambda: F.linear(x, weight),
        lambda: x @ weight.t(),
        lambda: torch.mm(x, weight.t()),
        lambda: torch.addmm(bias, x, weight.t()),
    ):
        with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
            call()


@pytest.mark.gpu
@gpu_mark
def test_gpu_matmul_and_addmm_contracts() -> None:
    weight = make_weight(
        7,
        256,
        block_size=128,
        group_size=64,
        dtype=torch.bfloat16,
        device="cuda",
        row_widths=variable_row_widths(7, 128),
    )
    x = torch.randn(3, 256, dtype=torch.bfloat16, device="cuda")
    bias = torch.randn(7, dtype=torch.float32, device="cuda")

    expected = F.linear(x, weight)
    assert torch.equal(x @ weight.t(), expected)
    assert torch.equal(torch.mm(x, weight.t()), expected)
    assert torch.equal(torch.addmm(bias, x, weight.t()), F.linear(x, weight, bias))


def test_unsupported_block1_operations_raise_not_implemented() -> None:
    weight = make_weight(4, 256, block_size=256, group_size=64)
    x = torch.randn(2, 256, dtype=torch.bfloat16)

    for call in (
        lambda: F.embedding(torch.tensor([0, 2]), weight.t()),
        lambda: F.embedding(torch.tensor([0, 2]), weight, max_norm=1.0),
        lambda: weight.add_(torch.zeros(4, 256, dtype=torch.bfloat16)),
        lambda: weight.addmm_(torch.zeros(4, 2), torch.zeros(2, 256, dtype=torch.bfloat16)),
        lambda: torch.ops.aten.add_.Tensor(weight, torch.zeros(4, 256, dtype=torch.bfloat16)),
        lambda: torch.ops.aten.addmm_.default(
            weight,
            torch.zeros(4, 2, dtype=torch.bfloat16),
            torch.zeros(2, 256, dtype=torch.bfloat16),
        ),
        lambda: weight.split(2, dim=0),
        lambda: weight.new_zeros((2, 256)),
        lambda: weight.view(-1),
        lambda: weight[:2],
        lambda: F.linear(torch.randn(2, 4, dtype=torch.bfloat16), weight.t()),
        lambda: torch.addmm(torch.zeros(4), x, weight.t(), alpha=0.5, beta=1),
    ):
        with pytest.raises(NotImplementedError):
            call()


def test_boundary_validation_and_autograd_rejection() -> None:
    bitstreams, block_scales, scale, offsets = make_trellis_inputs(4, 256, block_size=128)

    with pytest.raises(ValueError, match="group size"):
        ConvRotTrellisTensor.from_quantized(
            bitstreams, block_scales, scale, offsets, block_size=128, group_size=32
        )
    with pytest.raises(ValueError, match="divisible by group size"):
        ConvRotTrellisTensor.from_quantized(
            bitstreams[: bitstreams.numel() // 2],
            block_scales[:, :1],
            scale,
            offsets,
            block_size=128,
            group_size=256,
        )
    with pytest.raises(ValueError, match="logical dtype"):
        ConvRotTrellisTensor.from_quantized(
            bitstreams,
            block_scales,
            scale,
            offsets,
            block_size=128,
            group_size=64,
            logical_dtype=torch.int8,
        )
    with pytest.raises(ValueError, match="share a device"):
        ConvRotTrellisTensor.from_quantized(
            bitstreams.to("meta"), block_scales, scale, offsets, block_size=128, group_size=64
        )
    with pytest.raises(ValueError, match="1-D uint8"):
        ConvRotTrellisTensor.from_quantized(
            bitstreams.view(4, 2, -1), block_scales, scale, offsets, block_size=128, group_size=64
        )
    with pytest.raises(ValueError, match="byte length must be a multiple of 4"):
        ConvRotTrellisTensor.from_quantized(
            bitstreams[:-1], block_scales, scale, offsets, block_size=128, group_size=64
        )
    unaligned_bs = torch.zeros(bitstreams.numel() + 4, dtype=torch.uint8)[
        1 : 1 + bitstreams.numel()
    ]
    with pytest.raises(ValueError, match="storage offset must be 4-byte aligned"):
        ConvRotTrellisTensor.from_quantized(
            unaligned_bs, block_scales, scale, offsets, block_size=128, group_size=64
        )
    with pytest.raises(ValueError, match="must be contiguous"):
        ConvRotTrellisTensor(
            torch.stack((bitstreams, bitstreams), dim=-1)[..., 0],
            block_scales,
            scale,
            block_size=128,
            group_size=64,
            row_offsets=offsets,
        )

    weight = ConvRotTrellisTensor.from_quantized(
        bitstreams,
        block_scales,
        scale,
        offsets,
        block_size=128,
        group_size=64,
        logical_dtype=torch.bfloat16,
    )
    with pytest.raises(ValueError, match="expected 256"):
        F.linear(torch.randn(2, 128, dtype=torch.bfloat16), weight)
    with pytest.raises(ValueError, match="logical dtype"):
        F.linear(torch.randn(2, 256, dtype=torch.float32), weight)
    with pytest.raises(ValueError, match="bias must have shape"):
        F.linear(torch.randn(2, 256, dtype=torch.bfloat16), weight, torch.zeros(3))
    with pytest.raises(ValueError, match="bias dtype"):
        F.linear(
            torch.randn(2, 256, dtype=torch.bfloat16),
            weight,
            torch.zeros(4, dtype=torch.int32),
        )
    with pytest.raises(ValueError, match="dequantization output dtype"):
        weight.dequantize(torch.int8)

    grad_input = torch.randn(2, 256, dtype=torch.bfloat16, requires_grad=True)
    with pytest.raises(RuntimeError, match="does not support autograd"):
        F.linear(grad_input, weight)

    grad_scale = scale.clone().requires_grad_(True)
    w_grad_scale = ConvRotTrellisTensor.from_quantized(
        bitstreams, block_scales, grad_scale, offsets, block_size=128, group_size=64
    )
    with pytest.raises(RuntimeError, match="does not support autograd"):
        F.linear(torch.randn(2, 256, dtype=torch.bfloat16), w_grad_scale)

    grad_bias = torch.zeros(4, dtype=torch.float32, requires_grad=True)
    with pytest.raises(RuntimeError, match="does not support autograd"):
        F.linear(torch.randn(2, 256, dtype=torch.bfloat16), weight, grad_bias)


@pytest.mark.parametrize("variable_rows", [False, True], ids=["uniform", "variable"])
def test_meta_and_fake_tensor_shape_inference(variable_rows: bool) -> None:
    row_widths = variable_row_widths(6, 128) if variable_rows else None
    meta_weight = make_weight(
        6,
        256,
        block_size=128,
        group_size=64,
        dtype=torch.bfloat16,
        device="meta",
        row_widths=row_widths,
    )
    meta_x = torch.empty(2, 3, 256, dtype=torch.bfloat16, device="meta")
    meta_bias = torch.empty(6, dtype=torch.float32, device="meta")

    assert meta_weight.dequantize(torch.float16).shape == (6, 256)
    assert meta_weight.dequantize(torch.float16).dtype is torch.float16
    assert meta_weight.t().dequantize().shape == (256, 6)
    meta_out = F.linear(meta_x, meta_weight, meta_bias)
    assert meta_out.device.type == "meta"
    assert meta_out.dtype is torch.bfloat16
    assert meta_out.shape == (2, 3, 6)

    with FakeTensorMode():
        fake_w = make_weight(
            6,
            256,
            block_size=128,
            group_size=64,
            dtype=torch.float16,
            device="cuda",
            row_widths=row_widths,
        )
        fake_x = torch.empty(5, 256, dtype=torch.float16, device="cuda")
        fake_out = F.linear(fake_x, fake_w)
        assert fake_out.shape == (5, 6)
        assert fake_out.dtype is torch.float16
        assert fake_w.dequantize().shape == (6, 256)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32], ids=str)
@pytest.mark.parametrize("variable_rows", [False, True], ids=["uniform", "variable"])
@pytest.mark.parametrize(
    ("block_size", "in_features", "group_size"),
    [(256, 256, 64), (128, 384, 16), (16, 64, 16)],
)
def test_reference_linear_matches_dequantized(
    dtype: torch.dtype,
    variable_rows: bool,
    block_size: int,
    in_features: int,
    group_size: int,
) -> None:
    out_features = 9
    row_widths = variable_row_widths(out_features, block_size) if variable_rows else None
    weight = make_weight(
        out_features,
        in_features,
        block_size=block_size,
        group_size=group_size,
        dtype=dtype,
        row_widths=row_widths,
        seed=out_features + block_size,
    )
    bias = torch.randn(out_features, dtype=torch.float32)

    for input_shape in ((in_features,), (2, 3, in_features)):
        x = torch.randn(input_shape, dtype=dtype) * 0.1
        actual = trellis_reference.linear_w8a8(
            x,
            weight.bitstreams,
            weight.block_scales,
            weight.scale,
            weight.row_offsets,
            bias,
            block_size,
            group_size,
        )
        assert actual.dtype is dtype
        assert actual.shape == (*input_shape[:-1], out_features)
        expected = F.linear(x.float(), weight.dequantize(torch.float32), bias).to(dtype)
        torch.testing.assert_close(actual, expected, rtol=5e-2, atol=5e-2)

    # Empty dimensions
    assert trellis_reference.linear_w8a8(
        torch.empty(0, in_features, dtype=dtype),
        weight.bitstreams,
        weight.block_scales,
        weight.scale,
        weight.row_offsets,
        None,
        block_size,
        group_size,
    ).shape == (0, out_features)
    empty_w = make_weight(
        out_features, 0, block_size=block_size, group_size=group_size, dtype=dtype
    )
    assert torch.equal(
        trellis_reference.linear_w8a8(
            torch.randn(2, 0, dtype=dtype),
            empty_w.bitstreams,
            empty_w.block_scales,
            empty_w.scale,
            empty_w.row_offsets,
            bias,
            block_size,
            group_size,
        ),
        bias.to(dtype).expand(2, out_features),
    )


@pytest.mark.gpu
@gpu_mark
def test_gpu_autocast_and_aot_eager_compile() -> None:
    weight = make_weight(6, 256, block_size=128, group_size=64, dtype=torch.float32, device="cuda")
    x = torch.randn(4, 256, dtype=torch.bfloat16, device="cuda")
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        auto_out = F.linear(x, weight)
    assert auto_out.dtype is torch.bfloat16
    torch.testing.assert_close(
        auto_out,
        F.linear(x, weight.to(torch.bfloat16)),
        rtol=0,
        atol=0,
    )

    torch.compiler.reset()
    bf16_weight = weight.to(torch.bfloat16)
    compiled = torch.compile(
        lambda inp: F.linear(inp, bf16_weight),
        backend="aot_eager",
        fullgraph=True,
        dynamic=True,
    )
    for rows in (3, 12):
        inp = torch.randn(rows, 256, dtype=torch.bfloat16, device="cuda")
        torch.testing.assert_close(compiled(inp), F.linear(inp, bf16_weight), rtol=0, atol=0)


@pytest.mark.gpu
@gpu_mark
def test_trellis_swiglu_ffn_compiles_with_trellis_linear_ops() -> None:
    device = "cuda"
    w_up = make_weight(
        64, 128, block_size=128, group_size=64, dtype=torch.bfloat16, device=device, seed=141
    )
    w_gate = make_weight(
        64, 128, block_size=128, group_size=64, dtype=torch.bfloat16, device=device, seed=142
    )
    w_down = make_weight(
        128, 64, block_size=64, group_size=64, dtype=torch.bfloat16, device=device, seed=143
    )

    def trellis_ffn(inp: torch.Tensor) -> torch.Tensor:
        return F.linear(F.silu(F.linear(inp, w_gate)) * F.linear(inp, w_up), w_down)

    torch.manual_seed(144)
    x = torch.randn(4, 128, dtype=torch.bfloat16, device=device) * 0.1
    eager = trellis_ffn(x)

    torch.compiler.reset()
    capture = TargetCapturePass()
    compiled = torch.compile(
        trellis_ffn,
        fullgraph=True,
        options={"post_grad_custom_pre_pass": capture},
    )
    actual = compiled(x)
    assert isinstance(actual, torch.Tensor)
    torch.testing.assert_close(actual, eager, rtol=1e-2, atol=1e-2)
    piper_targets = [
        target
        for target in capture.targets
        if getattr(target, "namespace", None) == "piper_kernels"
    ]
    assert piper_targets == [torch.ops.piper_kernels.convrot_trellis_linear.default] * 3


def test_trellis_linear_cpu_rejection() -> None:
    torch.manual_seed(149)
    bs = torch.randint(0, 256, (8 * 4 * 8,), dtype=torch.uint8)
    sc = torch.full((8, 4), 0x80, dtype=torch.uint8)
    scale = torch.full((8, 1), 0.05, dtype=torch.float32)
    row_offsets = torch.arange(9, dtype=torch.int32) * 8
    weight = ConvRotTrellisTensor.from_quantized(
        bs, sc, scale, row_offsets, block_size=16, group_size=16, logical_dtype=torch.bfloat16
    )
    x3 = torch.randn(3, 64, dtype=torch.bfloat16)
    bias = torch.randn(8, dtype=torch.float32)
    with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
        F.linear(x3, weight, bias)
    expected = trellis_reference.linear_w8a8(x3, bs, sc, scale, row_offsets, bias, 16, 16)
    assert expected.shape == (3, 8)


def _assert_gemm_contract(
    sched: Any,
    rows: int,
    out_features: int,
    block_size: int,
) -> None:
    assert sched is not None
    assert sched.block_m > 0
    assert sched.block_n > 0
    assert sched.block_k in (64, 128)
    assert block_size % sched.block_k == 0
    assert block_size // sched.block_k in (1, 2)
    assert sched.warps_m > 0
    assert sched.warps_n > 0
    assert sched.num_warps == sched.warps_m * sched.warps_n
    assert sched.split_k >= 1
    assert (sched.split_k & (sched.split_k - 1)) == 0
    assert sched.split_k * rows * out_features * 4 <= 32 * 1024 * 1024
    padded_rows = ((rows + sched.block_m - 1) // sched.block_m) * sched.block_m
    assert ((sched.split_k - 1) * rows + padded_rows) * out_features < 2**31


def _assert_gemv_contract(
    sched: Any,
    rows: int,
    out_features: int,
) -> None:
    assert sched is not None
    assert sched.block_m >= rows
    assert sched.block_n > 0
    assert sched.block_k > 0
    assert sched.num_warps > 0
    assert (sched.num_warps & (sched.num_warps - 1)) == 0
    assert sched.warps_k >= 1
    assert (sched.warps_k & (sched.warps_k - 1)) == 0
    assert sched.warps_n >= 1
    assert (sched.warps_n & (sched.warps_n - 1)) == 0
    assert sched.num_warps == sched.warps_n * sched.warps_k
    assert sched.warps_k == 1 or sched.warps_n == 1
    assert sched.rows_per_warp > 0
    assert sched.block_n == sched.warps_n * sched.rows_per_warp
    assert sched.split_k >= 1
    assert (sched.split_k & (sched.split_k - 1)) == 0
    assert sched.split_k * rows * out_features * 4 <= 32 * 1024 * 1024


def _assert_nvidia_gemv_schedule(
    sched: Any,
    *,
    accel: AcceleratorTarget,
    num_sms: int,
    rows: int,
    out_features: int,
    in_features: int,
    block_size: int,
) -> None:
    arch = nvidia_tuning.resolve_arch_tuning(accel)
    assert arch is not None
    cfg = nvidia_tuning.match_gemv_config(
        arch,
        block_size=block_size,
        rows=rows,
        out_features=out_features,
        num_sms=num_sms,
    )
    bpr = in_features // block_size
    exp_wk = min(cfg.warps_k, bpr & -bpr)
    exp_wn = 1 if exp_wk > 1 else cfg.warps_n
    exp_rpw = 1 if exp_wk != cfg.warps_k else cfg.rows_per_warp
    exp_maxnreg = cfg.maxnreg if exp_wk == cfg.warps_k else None
    assert (sched.rows_per_warp, sched.warps_n, sched.warps_k) == (
        exp_rpw,
        exp_wn,
        exp_wk,
    )
    assert 1 <= sched.split_k <= cfg.max_split_k
    assert sched.maxnreg == exp_maxnreg
    assert sched.use_pdl is arch.use_pdl


def test_sm12x_gluon_w8a8_policy_is_bounded() -> None:
    sm120_arch = nvidia_tuning.resolve_arch_tuning(AcceleratorTarget("cuda", "sm120"))
    assert sm120_arch is not None
    assert sm120_arch.gemv.max_rows == 8
    assert sm120_arch.gemm.max_rows == 256

    def _check_gemv(accel: AcceleratorTarget) -> None:
        for rows in (1, 2, 3, 4, 5, 8):
            for block_size, in_features in (
                (64, 4096),
                (128, 4096),
                (256, 4096),
                (256, 16384),
            ):
                for out_features in (64, 1024, 2048, 4096, 14336):
                    sched = plan_nvidia_gemv(
                        accel,
                        170,
                        rows,
                        out_features=out_features,
                        in_features=in_features,
                        block_size=block_size,
                    )
                    _assert_gemv_contract(sched, rows, out_features)
                    assert sched is not None
                    _assert_nvidia_gemv_schedule(
                        sched,
                        accel=accel,
                        num_sms=170,
                        rows=rows,
                        out_features=out_features,
                        in_features=in_features,
                        block_size=block_size,
                    )

        # Non-power-of-2 K clamps warps_k to the largest power-of-2 divisor of bpr; odd bpr stays 1.
        for sms, out_f, in_f, exp_wk, exp_sk_gt1 in (
            (170, 256, 7168, 4, False),
            (170, 512, 3072, 4, False),
            (170, 256, 1792, 1, False),
            (170, 2048, 1792, 1, False),
            (170, 64, 65536, 16, accel.architecture not in ("sm120", "sm121")),
            (80, 4096, 4096, 1, False),
        ):
            sched_k = plan_nvidia_gemv(
                accel,
                sms,
                1,
                out_features=out_f,
                in_features=in_f,
                block_size=256,
            )
            _assert_gemv_contract(sched_k, 1, out_f)
            assert sched_k is not None
            assert (in_f // 256) % sched_k.warps_k == 0
            assert sched_k.warps_k == exp_wk
            assert (sched_k.split_k > 1) is exp_sk_gt1
            _assert_nvidia_gemv_schedule(
                sched_k,
                accel=accel,
                num_sms=sms,
                rows=1,
                out_features=out_f,
                in_features=in_f,
                block_size=256,
            )

        for rows, out_f, in_f, bs in (
            (0, 4096, 4096, 256),
            (9, 4096, 4096, 256),
            (2, 4096, 4096, 32),
            (2, 4096, 4608, 192),
            (2, 4096, 4480, 224),
            (4, 4096, 2**30, 256),
        ):
            assert (
                plan_nvidia_gemv(
                    accel,
                    170,
                    rows,
                    out_features=out_f,
                    in_features=in_f,
                    block_size=bs,
                )
                is None
            )

    def _check_gemm(accel: AcceleratorTarget, cc: int) -> None:
        arch = nvidia_tuning.resolve_arch_tuning(accel)
        assert arch is not None
        assert nvidia_tuning.gemm_max_rows(arch) == (128 if cc == 89 else 256)
        assert nvidia_tuning.gemm_max_rows(arch, out_features=4096, in_features=4096) == (
            128 if cc == 89 else 256
        )
        assert nvidia_tuning.gemm_max_rows(arch, out_features=14336, in_features=4096) == 256
        for rows in (9, 16, 32, 64, 96, 128, 192, 256):
            for block_size, in_features in (
                (64, 4096),
                (128, 4096),
                (256, 4096),
                (256, 14336),
            ):
                for out_features in (4096, 14336):
                    if out_features == 14336 and in_features == 14336:
                        continue
                    shape_max_rows = nvidia_tuning.gemm_max_rows(
                        arch, out_features=out_features, in_features=in_features
                    )
                    sched = plan_nvidia_gemm(
                        accel,
                        170,
                        rows,
                        out_features=out_features,
                        in_features=in_features,
                        block_size=block_size,
                    )
                    if rows > shape_max_rows:
                        assert sched is None
                        continue
                    _assert_gemm_contract(sched, rows, out_features, block_size)
                    assert sched is not None
                    exp_mr = 128 if (cc in (120, 121) and block_size == 256) else None
                    assert sched.maxnreg == exp_mr

        for rows, out_f, in_f, bs, stream_bytes in (
            (8, 4096, 4096, 256, None),
            (257, 4096, 4096, 256, None),
            (257, 14336, 4096, 64, None),
            (257, 14336, 4096, 128, None),
            (16, 4096, 4608, 192, None),
            (16, 4096, 4480, 320, None),
            (16, 4096, 4096, 32, None),
            (129, 8, 8_388_608, 256, None),
            (16, 64, 512, 256, 4),
        ):
            assert (
                plan_nvidia_gemm(
                    accel,
                    170,
                    rows,
                    out_features=out_f,
                    in_features=in_f,
                    block_size=bs,
                    stream_bytes=stream_bytes,
                )
                is None
            )

    for cc in (80, 86, 89, 120, 121):
        accel = AcceleratorTarget("cuda", f"sm{cc}")
        _check_gemv(accel)
        _check_gemm(accel, cc)

    for unsupported_arch in ("sm75", "sm87", "sm90", "sm100"):
        other = AcceleratorTarget("cuda", unsupported_arch)
        assert (
            plan_nvidia_gemv(
                other,
                68,
                2,
                out_features=4096,
                in_features=4096,
                block_size=256,
            )
            is None
        )
        assert (
            plan_nvidia_gemm(
                other,
                68,
                16,
                out_features=4096,
                in_features=4096,
                block_size=256,
            )
            is None
        )


def test_nvidia_tuning_invariants_and_effective_maxnreg() -> None:
    """Verify NVIDIA plan.config maxnreg parity, alignment fallback, pinning, and SM8x PDL guard."""
    sm120 = AcceleratorTarget("cuda", "sm120")
    sm120_arch = nvidia_tuning.resolve_arch_tuning(sm120)
    assert sm120_arch is not None

    biased_cfg = plan_nvidia_gemv(
        sm120, 170, 1, out_features=4096, in_features=4096, block_size=128, has_bias=True
    )
    assert biased_cfg is not None
    assert biased_cfg.split_k == 1
    assert biased_cfg.maxnreg is None

    biased_splitk_cfg = plan_nvidia_gemv(
        sm120, 170, 8, out_features=256, in_features=16384, block_size=128, has_bias=True
    )
    nobias_splitk_cfg = plan_nvidia_gemv(
        sm120, 170, 8, out_features=256, in_features=16384, block_size=128, has_bias=False
    )
    assert biased_splitk_cfg is not None
    assert nobias_splitk_cfg is not None
    assert biased_splitk_cfg.split_k > 1
    assert biased_splitk_cfg.maxnreg == nobias_splitk_cfg.maxnreg
    assert biased_splitk_cfg.maxnreg is not None

    multi_plan = nvidia_backend.BACKEND.plan_multi(
        LinearPlanInputs(
            target=sm120,
            rows=1,
            out_features=8192,
            in_features=4096,
            block_size=128,
            num_sms=170,
            num_projs=2,
        )
    )
    assert multi_plan is not None
    multi_cfg: Any = multi_plan.config
    assert type(multi_cfg).__name__ == "NvidiaGemvLaunch"
    assert multi_cfg.maxnreg is None

    for sm8x in ("sm80", "sm86", "sm89"):
        with pytest.raises(ValueError, match="requires PDL"):
            nvidia_tuning.validate_tuning(
                replace(nvidia_tuning.ARCH_TUNINGS[sm8x], use_pdl=True),
                arch=sm8x,
            )

    # NVIDIA GEMV physical/ABI invariants: warps_k>1 requires warps_n=1, valid bs, catch-all end.
    nv_base_gemv_rule = sm120_arch.gemv.rules[0]
    for bad_gemv_rules in (
        (
            replace(
                nv_base_gemv_rule,
                cfg=nvidia_tuning.NvidiaGemvConfig(warps_n=2, rows_per_warp=1, warps_k=4),
            ),
            sm120_arch.gemv.rules[-1],
        ),
        (
            replace(nv_base_gemv_rule, block_size=32),
            sm120_arch.gemv.rules[-1],
        ),
        (nv_base_gemv_rule,),
    ):
        with pytest.raises(ValueError, match=r"NvidiaGemvRule|catch-all"):
            nvidia_tuning.validate_tuning(
                replace(sm120_arch, gemv=replace(sm120_arch.gemv, rules=bad_gemv_rules)),
                arch="sm120",
            )

    # NVIDIA physical/ABI invariants: mma_v2 warp minimums, opt-in SMEM cap, and scratch thresholds.
    nv_base_rule = sm120_arch.gemm.rules[0]
    for bad_cfg in (
        # mma_v2 m16n8k32 M-warp minimum: block_m < 16 * warps_m.
        replace(nv_base_rule.cfg, block_m=16, warps_m=2, warps_n=2),
        # mma_v2 m16n8k32 N-warp minimum: block_n < 8 * warps_n.
        replace(nv_base_rule.cfg, block_m=16, block_n=16, warps_m=1, warps_n=4),
        # Double-buffered SMEM overflow on SM120: 2 * (256 + 256) * 128 = 131,072 > 98,304.
        replace(nv_base_rule.cfg, block_m=256, block_n=256, warps_m=4, warps_n=4),
    ):
        bad_rules = (replace(nv_base_rule, cfg=bad_cfg), *sm120_arch.gemm.rules[1:])
        with pytest.raises(ValueError, match="NvidiaGemmRule"):
            nvidia_tuning.validate_tuning(
                replace(sm120_arch, gemm=replace(sm120_arch.gemm, rules=bad_rules)),
                arch="sm120",
            )
    # The same 128 KiB double-buffered tile fits SM80's 160 KiB opt-in SMEM cap.
    sm80_arch = nvidia_tuning.ARCH_TUNINGS["sm80"]
    sm80_128k_rule = replace(
        sm80_arch.gemm.rules[0],
        cfg=replace(sm80_arch.gemm.rules[0].cfg, block_m=256, block_n=256, warps_m=4, warps_n=4),
    )
    nvidia_tuning.validate_tuning(
        replace(
            sm80_arch,
            gemm=replace(sm80_arch.gemm, rules=(sm80_128k_rule, *sm80_arch.gemm.rules[1:])),
        ),
        arch="sm80",
    )
    with pytest.raises(ValueError, match="scratch"):
        nvidia_tuning.validate_tuning(
            replace(
                sm120_arch,
                scratch=nvidia_tuning.NvidiaScratchTuning(
                    tma_large_weight_decoded_bytes=128 * 1024 * 1024
                ),
            ),
            arch="sm120",
        )
    # SM120 enables 64 MiB large-weight TMA scratch; SM121 inherits SM120 but disables it.
    large_scratch_inp = LinearPlanInputs(
        target=sm120,
        rows=512,
        out_features=32768,
        in_features=8192,
        block_size=256,
        num_sms=170,
    )
    assert (
        nvidia_backend.BACKEND.plan_prepared(large_scratch_inp).scratch_budget == 64 * 1024 * 1024
    )
    sm121_plan = nvidia_backend.BACKEND.plan_prepared(
        replace(large_scratch_inp, target=AcceleratorTarget("cuda", "sm121"))
    )
    assert sm121_plan.scratch_budget == 32 * 1024 * 1024

    misaligned = nvidia_backend.BACKEND.plan_prepared(
        LinearPlanInputs(
            target=sm120,
            rows=1,
            out_features=4096,
            in_features=4096,
            block_size=256,
            num_sms=170,
            bs_ptr_align=4,
        )
    )
    assert misaligned.kernel is None
    pinned = nvidia_backend.make_backend(sm120_arch).plan_prepared(
        LinearPlanInputs(
            target=AcceleratorTarget("cuda", "sm80"),
            rows=1,
            out_features=4096,
            in_features=4096,
            block_size=256,
            num_sms=170,
        )
    )
    assert pinned.kernel is not None


def test_copy_and_pin_contracts() -> None:
    dst = make_weight(
        7,
        256,
        block_size=128,
        group_size=64,
        dtype=torch.bfloat16,
        bytes_per_block=72,
        seed=151,
    )
    src_fp16 = make_weight(
        7,
        256,
        block_size=128,
        group_size=64,
        dtype=torch.float16,
        bytes_per_block=72,
        seed=152,
    )
    ret = dst.copy_(src_fp16)
    assert ret is dst
    assert dst.dtype is torch.bfloat16
    assert not torch._C._is_alias_of(dst.bitstreams, src_fp16.bitstreams)
    assert torch.equal(dst.dequantize(torch.float32), src_fp16.dequantize(torch.float32))

    # Variable-row copy_ copies row_offsets as well as packed payloads.
    widths_dst = [48, 72, 96, 64, 72, 88, 72]
    widths_src = list(reversed(widths_dst))
    dst_var = make_weight(7, 256, block_size=128, group_size=64, row_widths=widths_dst, seed=153)
    src_var = make_weight(7, 256, block_size=128, group_size=64, row_widths=widths_src, seed=154)
    dst_var.copy_(src_var)
    assert dst_var.row_offsets is not None
    assert src_var.row_offsets is not None
    assert torch.equal(dst_var.row_offsets, src_var.row_offsets)
    assert torch.equal(dst_var.dequantize(torch.float32), src_var.dequantize(torch.float32))

    assert dst.is_pinned() is False
    assert dst_var.is_pinned() is False

    # Unsupported copies
    dense = torch.zeros(7, 256, dtype=torch.bfloat16)
    with pytest.raises(NotImplementedError):
        dst.copy_(dense)
    with pytest.raises(NotImplementedError):
        dense.copy_(dst)

    snap_bs = dst.bitstreams.clone()
    snap_sc = dst.block_scales.view(torch.uint8).clone()
    snap_scale = dst.scale.clone()
    snap_var_ro = dst_var.row_offsets.clone()
    snap_var_scale = dst_var.scale.clone()

    for bad_src, err in (
        (
            make_weight(7, 256, block_size=128, group_size=16, bytes_per_block=72),
            NotImplementedError,
        ),
        (
            make_weight(7, 256, block_size=64, group_size=64, bytes_per_block=36),
            NotImplementedError,
        ),
        (src_fp16.t(), NotImplementedError),
        (make_weight(7, 256, block_size=128, group_size=64, bytes_per_block=56), ValueError),
    ):
        with pytest.raises(err):
            dst.copy_(bad_src)

    with pytest.raises(ValueError, match="storage tensor"):
        dst_var.copy_(
            make_weight(
                7,
                256,
                block_size=128,
                group_size=64,
                row_widths=[48] * 7,
                seed=155,
            )
        )
    assert torch.equal(dst.bitstreams, snap_bs)
    assert torch.equal(dst.block_scales.view(torch.uint8), snap_sc)
    assert torch.equal(dst.scale, snap_scale)
    assert torch.equal(dst_var.row_offsets, snap_var_ro)
    assert torch.equal(dst_var.scale, snap_var_scale)


def test_forward_mode_ad_rejected_on_trellis_linear_entry_points() -> None:
    weight = make_weight(8, 256, block_size=128, group_size=64, dtype=torch.bfloat16)
    x = torch.randn(2, 256, dtype=torch.bfloat16)
    bias = torch.zeros(8, dtype=torch.float32)

    with forward_ad.dual_level():
        dual_x = forward_ad.make_dual(x, torch.ones_like(x))
        dual_bias = forward_ad.make_dual(bias, torch.ones_like(bias))
        with pytest.raises(RuntimeError, match="does not support autograd"):
            F.linear(dual_x, weight)
        with pytest.raises(RuntimeError, match="does not support autograd"):
            F.linear(x, weight, dual_bias)
        with pytest.raises(RuntimeError, match="does not support autograd"):
            linear(dual_x, weight)
        with pytest.raises(RuntimeError, match="does not support autograd"):
            prepare_input(dual_x, weight)
        with pytest.raises(RuntimeError, match="does not support autograd"):
            linear_projections(dual_x, [weight, weight])


def test_direct_custom_ops_cpu_validation_and_error_precedence() -> None:
    w0 = make_weight(8, 256, block_size=128, group_size=64, dtype=torch.bfloat16, seed=1601)
    w1 = make_weight(12, 256, block_size=128, group_size=64, dtype=torch.bfloat16, seed=1602)
    x_cpu = torch.randn(2, 256, dtype=torch.bfloat16)
    q_cpu = torch.randint(-127, 127, (2, 256), dtype=torch.int8)
    s_cpu = torch.ones(2, dtype=torch.float32)

    # Metadata errors precede CPU rejection on direct custom_op calls.
    with pytest.raises(ValueError, match="expected 256"):
        torch.ops.piper_kernels.convrot_trellis_linear.default(
            torch.randn(2, 128, dtype=torch.bfloat16),
            w0.bitstreams,
            w0.block_scales,
            w0.scale,
            w0.row_offsets,
            None,
            w0.block_size,
            w0.group_size,
        )
    with pytest.raises(ValueError, match="bias must have shape"):
        torch.ops.piper_kernels.convrot_trellis_linear.default(
            x_cpu,
            w0.bitstreams,
            w0.block_scales,
            w0.scale,
            w0.row_offsets,
            torch.zeros(3, dtype=torch.float32),
            w0.block_size,
            w0.group_size,
        )
    with pytest.raises(ValueError, match="logical_dtype"):
        torch.ops.piper_kernels.convrot_trellis_linear.default(
            q_cpu,
            w0.bitstreams,
            w0.block_scales,
            w0.scale,
            w0.row_offsets,
            None,
            w0.block_size,
            w0.group_size,
            s_cpu,
            None,
        )
    with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
        torch.ops.piper_kernels.convrot_trellis_linear.default(
            x_cpu,
            w0.bitstreams,
            w0.block_scales,
            w0.scale,
            w0.row_offsets,
            None,
            w0.block_size,
            w0.group_size,
        )
    with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
        torch.ops.piper_kernels.convrot_trellis_linear.default(
            q_cpu,
            w0.bitstreams,
            w0.block_scales,
            w0.scale,
            w0.row_offsets,
            None,
            w0.block_size,
            w0.group_size,
            s_cpu,
            torch.bfloat16,
        )
    with pytest.raises(ValueError, match="expected 256"):
        torch.ops.piper_kernels.convrot_trellis_linear_projections.default(
            torch.randint(-127, 127, (2, 128), dtype=torch.int8),
            s_cpu,
            [w0.bitstreams, w1.bitstreams],
            [w0.block_scales, w1.block_scales],
            [w0.scale, w1.scale],
            [w0.row_offsets, w1.row_offsets],
            [None, None],
            w0.block_size,
            torch.bfloat16,
        )
    with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
        torch.ops.piper_kernels.convrot_trellis_linear_projections.default(
            q_cpu,
            s_cpu,
            [w0.bitstreams, w1.bitstreams],
            [w0.block_scales, w1.block_scales],
            [w0.scale, w1.scale],
            [w0.row_offsets, w1.row_offsets],
            [None, None],
            w0.block_size,
            torch.bfloat16,
        )


def test_direct_custom_ops_dynamic_symint_fake_tracing() -> None:
    # Dynamic SymInt FakeTensor tracing must not specialize symbolic dims or block_size/group_size.
    shape_env = ShapeEnv(specialize_zero_one=False)
    with FakeTensorMode(shape_env=shape_env):
        sym_m = shape_env.create_unbacked_symint()
        sym_n0 = shape_env.create_unbacked_symint()
        sym_n1 = shape_env.create_unbacked_symint()
        sym_bpr = shape_env.create_unbacked_symint()
        sym_bs = shape_env.create_unbacked_symint()
        sym_gs = shape_env.create_unbacked_symint()
        sym_k = sym_bpr * sym_bs
        torch._check(sym_m >= 1)
        torch._check(sym_n0 >= 1)
        torch._check(sym_n1 >= 1)
        torch._check(sym_bpr >= 1)
        torch._check(sym_bs >= 16)
        torch._check(sym_gs >= 16)

        x_fake = torch.empty((sym_m, sym_k), dtype=torch.bfloat16, device="cuda")
        q_fake = torch.empty((sym_m, sym_k), dtype=torch.int8, device="cuda")
        s_fake = torch.empty((sym_m,), dtype=torch.float32, device="cuda")
        bs0 = torch.empty((1024,), dtype=torch.uint8, device="cuda")
        bs1 = torch.empty((1024,), dtype=torch.uint8, device="cuda")
        bsc0 = torch.empty((sym_n0, sym_bpr), dtype=torch.uint8, device="cuda")
        bsc1 = torch.empty((sym_n1, sym_bpr), dtype=torch.uint8, device="cuda")
        sc0 = torch.empty((sym_n0, 1), dtype=torch.float32, device="cuda")
        sc1 = torch.empty((sym_n1, 1), dtype=torch.float32, device="cuda")
        ro0 = torch.empty((sym_n0 + 1,), dtype=torch.int32, device="cuda")
        ro1 = torch.empty((sym_n1 + 1,), dtype=torch.int32, device="cuda")
        b0 = torch.empty((sym_n0,), dtype=torch.float32, device="cuda")

        out_unprep = torch.ops.piper_kernels.convrot_trellis_linear.default(
            x_fake, bs0, bsc0, sc0, ro0, b0, sym_bs, sym_gs
        )
        assert out_unprep.shape == (sym_m, sym_n0)
        assert out_unprep.dtype is torch.bfloat16

        out_prep = torch.ops.piper_kernels.convrot_trellis_linear.default(
            q_fake, bs0, bsc0, sc0, ro0, b0, sym_bs, sym_gs, s_fake, torch.float16
        )
        assert out_prep.shape == (sym_m, sym_n0)
        assert out_prep.dtype is torch.float16

        outs_multi = torch.ops.piper_kernels.convrot_trellis_linear_projections.default(
            q_fake,
            s_fake,
            [bs0, bs1],
            [bsc0, bsc1],
            [sc0, sc1],
            [ro0, ro1],
            [b0, None],
            sym_bs,
            torch.bfloat16,
        )
        assert [o.shape for o in outs_multi] == [(sym_m, sym_n0), (sym_m, sym_n1)]
        assert all(o.dtype is torch.bfloat16 for o in outs_multi)

        # Uniform 2-D bitstreams with row_offsets=None (single and mixed multi-projection).
        bs_u0 = torch.empty((sym_n0, sym_bpr * 64), dtype=torch.uint8, device="cuda")
        out_u = torch.ops.piper_kernels.convrot_trellis_linear.default(
            x_fake, bs_u0, bsc0, sc0, None, b0, sym_bs, sym_gs
        )
        assert out_u.shape == (sym_m, sym_n0)
        outs_mixed = torch.ops.piper_kernels.convrot_trellis_linear_projections.default(
            q_fake,
            s_fake,
            [bs_u0, bs1],
            [bsc0, bsc1],
            [sc0, sc1],
            [None, ro1],
            [b0, None],
            sym_bs,
            torch.bfloat16,
        )
        assert [o.shape for o in outs_mixed] == [(sym_m, sym_n0), (sym_m, sym_n1)]


def _make_uniform_and_var_pair(
    out_features: int,
    in_features: int,
    *,
    block_size: int,
    bytes_per_block: int,
    seed: int,
    group_size: int = 64,
) -> tuple[ConvRotTrellisTensor, ConvRotTrellisTensor]:
    w_u = make_weight(
        out_features,
        in_features,
        block_size=block_size,
        group_size=group_size,
        dtype=torch.bfloat16,
        device="cuda",
        bytes_per_block=bytes_per_block,
        uniform_2d=True,
        seed=seed,
    )
    return w_u, uniform_to_variable(w_u)


@pytest.mark.gpu
@gpu_mark
@pytest.mark.parametrize("block_size", [64, 128, 256])
def test_gpu_uniform_2d_linear_multiproj_and_compile(block_size: int) -> None:
    """Verify native row_offsets=None 2-D linear, prepared linear, multi-proj, and compile."""
    from _triton_inspection import record_triton_launches  # noqa: PLC0415

    in_features = 512
    out_features = 128
    bpb = {64: 28, 128: 56, 256: 112}[block_size]
    w_u, w_v = _make_uniform_and_var_pair(
        out_features,
        in_features,
        block_size=block_size,
        bytes_per_block=bpb,
        seed=76610 + block_size,
    )
    assert w_u.row_offsets is None
    assert w_u.bitstreams.ndim == 2
    assert w_v.row_offsets is not None
    assert w_v.bitstreams.ndim == 1
    bias = torch.randn(out_features, device="cuda", dtype=torch.bfloat16) * 0.1

    with torch.inference_mode():
        # GEMV (M=1, 4) and GEMM (M=32, 128) bit-exact parity + fused Gluon launch check.
        for rows in (1, 4, 32, 128):
            x = torch.randn(rows, in_features, device="cuda", dtype=torch.bfloat16) * 0.1
            out_u, launches = record_triton_launches(lambda x=x: F.linear(x, w_u, bias))
            out_v = F.linear(x, w_v, bias)
            torch.testing.assert_close(out_u, out_v, rtol=0, atol=0)
            assert any(
                ("gemv" in name or "gemm" in name) and "trellis" in name for name in launches
            ), f"expected fused Trellis kernel for bs={block_size}, rows={rows}, got {launches}"

        # Prepared linear + torch.compile(fullgraph=True, dynamic=True).
        x4 = torch.randn(4, in_features, device="cuda", dtype=torch.bfloat16) * 0.1
        compiled_lin = torch.compile(
            lambda inp: linear(prepare_input(inp, w_u), w_u, bias),
            fullgraph=True,
            dynamic=True,
        )
        torch.testing.assert_close(compiled_lin(x4), F.linear(x4, w_v, bias), rtol=0, atol=0)

        # Multi-projection: all-uniform (2..4 projs) and mixed (partitioned uniform + var-row).
        w_u2, w_v2 = _make_uniform_and_var_pair(
            96, in_features, block_size=block_size, bytes_per_block=bpb, seed=76620 + block_size
        )
        w_u3, w_v3_u = _make_uniform_and_var_pair(
            64, in_features, block_size=block_size, bytes_per_block=bpb, seed=76621 + block_size
        )
        w_u4, w_v4_u = _make_uniform_and_var_pair(
            32, in_features, block_size=block_size, bytes_per_block=bpb, seed=76622 + block_size
        )
        w_v3 = make_weight(
            64,
            in_features,
            block_size=block_size,
            group_size=64,
            dtype=torch.bfloat16,
            device="cuda",
            row_widths=variable_row_widths(64, block_size),
            seed=76630 + block_size,
        )
        for u_projs, v_projs in (
            ([(w_u, bias), (w_u2, None)], [(w_v, bias), (w_v2, None)]),
            (
                [(w_u, bias), (w_u2, None), (w_u3, None)],
                [(w_v, bias), (w_v2, None), (w_v3_u, None)],
            ),
            (
                [(w_u, bias), (w_u2, None), (w_u3, None), (w_u4, None)],
                [(w_v, bias), (w_v2, None), (w_v3_u, None), (w_v4_u, None)],
            ),
        ):
            ref_u = linear_projections(x4, v_projs)
            out_all_u, launches_u = record_triton_launches(
                lambda u_projs=u_projs: linear_projections(x4, u_projs)
            )
            for got, exp in zip(out_all_u, ref_u, strict=True):
                torch.testing.assert_close(got, exp, rtol=0, atol=0)
            assert any("trellis" in name and "multi" in name for name in launches_u), launches_u

        ref_mix = linear_projections(x4, [(w_v, bias), (w_v3, None), (w_v2, None)])
        out_mix, launches_m = record_triton_launches(
            lambda: linear_projections(x4, [(w_u, bias), (w_v3, None), (w_u2, None)])
        )
        for got, exp in zip(out_mix, ref_mix, strict=True):
            torch.testing.assert_close(got, exp, rtol=0, atol=0)
        assert any("trellis" in name and "multi" in name for name in launches_m), launches_m

        compiled_mix = torch.compile(
            lambda inp: linear_projections(inp, [(w_u, bias), (w_v3, None), (w_u2, None)]),
            fullgraph=True,
            dynamic=True,
        )
        for got, exp in zip(compiled_mix(x4), ref_mix, strict=True):
            torch.testing.assert_close(got, exp, rtol=0, atol=0)


def test_uniform_8gib_stream_bounds_route_to_64bit_decode() -> None:
    """Uniform >=8 GiB linear bitstreams must skip 32-bit word-offset GEMV/GEMM planners."""
    from piper_kernels.ops._linear.convrot.trellis._amd import (  # noqa: PLC0415
        backend as amd_backend,
    )

    below_8gib_rows = (1 << 27) - 1  # (1 << 33) - 64 bytes
    at_8gib_rows = 1 << 27  # 1 << 33 bytes (8 GiB exact)
    above_8gib_rows = (1 << 27) + 1  # (1 << 33) + 64 bytes

    nv_target = AcceleratorTarget("cuda", "sm120")
    amd_target = AcceleratorTarget("hip", "gfx1201")

    def _inp(target: AcceleratorTarget, rows_n: int, *, num_projs: int = 1) -> LinearPlanInputs:
        stream_bytes = rows_n * 64
        return LinearPlanInputs(
            target=target,
            rows=1,
            out_features=rows_n,
            in_features=256,
            block_size=256,
            num_sms=128,
            group_size=256,
            num_projs=num_projs,
            stream_bytes=stream_bytes,
            min_stream_bytes=stream_bytes,
            has_row_offsets=False,
        )

    assert nvidia_backend.BACKEND.plan_prepared(_inp(nv_target, below_8gib_rows)).kernel is not None
    assert amd_backend.BACKEND.plan_prepared(_inp(amd_target, below_8gib_rows)).kernel is not None
    for rows_n in (at_8gib_rows, above_8gib_rows):
        assert nvidia_backend.BACKEND.plan_prepared(_inp(nv_target, rows_n)).kernel is None
        assert nvidia_backend.BACKEND.plan_multi(_inp(nv_target, rows_n, num_projs=2)) is None
        assert amd_backend.BACKEND.plan_prepared(_inp(amd_target, rows_n)).kernel is None
        assert amd_backend.BACKEND.plan_unprepared(_inp(amd_target, rows_n)) is None
        assert amd_backend.BACKEND.plan_multi(_inp(amd_target, rows_n, num_projs=2)) is None


@pytest.mark.gpu
@gpu_mark
def test_gpu_uniform_2d_ffn_splitk_and_cudagraph() -> None:
    """Verify uniform 2-D FFN, deep-K Split-K GEMV, and CUDA Graph capture/replay."""
    from piper_kernels.ops import ffn  # noqa: PLC0415

    with torch.inference_mode():
        gu_u, gu_v = _make_uniform_and_var_pair(
            512, 256, block_size=256, bytes_per_block=112, seed=76640
        )
        dn_u, dn_v = _make_uniform_and_var_pair(
            256, 256, block_size=256, bytes_per_block=112, seed=76641
        )
        x_ffn = torch.randn(3, 256, device="cuda", dtype=torch.bfloat16) * 0.1
        torch.testing.assert_close(ffn(x_ffn, gu_u, dn_u), ffn(x_ffn, gu_v, dn_v), rtol=0, atol=0)

        # Deep-K small-N Split-K uniform GEMV.
        w_sk_u, w_sk_v = _make_uniform_and_var_pair(
            64, 32768, block_size=256, bytes_per_block=112, group_size=256, seed=76642
        )
        x_sk = torch.randn(1, 32768, device="cuda", dtype=torch.bfloat16) * 0.05
        torch.testing.assert_close(F.linear(x_sk, w_sk_u), F.linear(x_sk, w_sk_v), rtol=0, atol=0)

        # CUDA Graph capture/replay on uniform 2-D linear.
        w_cg_u, w_cg_v = _make_uniform_and_var_pair(
            128, 512, block_size=256, bytes_per_block=112, seed=76643
        )
        bias = torch.randn(128, device="cuda", dtype=torch.bfloat16) * 0.1
        x4 = torch.randn(4, 512, device="cuda", dtype=torch.bfloat16) * 0.1
        prep_cg = prepare_input(x4, w_cg_u)
        expected_cg = linear(prep_cg, w_cg_v, bias)
        out_cg = torch.empty_like(expected_cg)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            out_cg.copy_(linear(prep_cg, w_cg_u, bias))
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out_cg.copy_(linear(prep_cg, w_cg_u, bias))
        out_cg.zero_()
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(out_cg, expected_cg, rtol=0, atol=0)


def test_nvidia_scratch_tuning_invariants_and_sm121_clean_default() -> None:
    assert nvidia_tuning.ARCH_TUNINGS["sm121"].scratch == nvidia_tuning.NvidiaScratchTuning()
    sm120_base = nvidia_tuning.ARCH_TUNINGS["sm120"]
    sm89_base = nvidia_tuning.ARCH_TUNINGS["sm89"]

    # Half-populated TMA scratch overrides must fail validation loudly.
    half_populated = replace(
        sm120_base,
        scratch=nvidia_tuning.NvidiaScratchTuning(
            tma_large_weight_decoded_bytes=None,
            tma_large_weight_max_small_batch=128,
            tma_min_row_tile_product=9216,
        ),
    )
    with pytest.raises(ValueError, match="invalid scratch TMA tuning"):
        nvidia_tuning.validate_tuning(half_populated, arch="sm120")

    # Enabling TMA scratch overrides on pre-TMA SM80/SM89 hardware must fail validation.
    tma_scratch = sm120_base.scratch
    for non_tma_arch in ("sm80", "sm89"):
        with pytest.raises(ValueError, match="scratch TMA overrides require TMA hardware"):
            nvidia_tuning.validate_tuning(
                replace(sm89_base, scratch=tma_scratch), arch=non_tma_arch
            )
