"""Static-scale ConvRot INT8 convolution contracts and kernel correctness."""

import pytest
import torch
from torch.autograd import forward_ad

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops import (
    SpatialPaddingMode,
    conv3d,
)
from piper_kernels.ops._conv3d.convrot.int8 import (
    contracts,
    dispatch,
    reference,
)
from piper_kernels.weights import ConvRotInt8Tensor

_CAUSAL_PADDING: dict[str, tuple[tuple[int, int, int, int, int, int], SpatialPaddingMode]] = {
    "none": ((0, 0, 0, 0, 2, 0), "zeros"),
    "reflect": ((1, 1, 1, 1, 2, 0), "reflect"),
    "reflect_right": ((0, 1, 0, 1, 2, 0), "reflect"),
}


def _native_available() -> bool:
    return torch.cuda.is_available() and dispatch.supports_target(
        AcceleratorTarget.from_device(torch.device("cuda"))
    )


def _packed(qdata, scale, group_size=64, input_scale=0.02):
    return ConvRotInt8Tensor.from_quantized(
        qdata,
        scale,
        group_size=group_size,
        logical_dtype=torch.float16,
        act_per_tensor_scale=torch.tensor(input_scale, device=qdata.device),
    )


def _weight(
    output_channels: int,
    input_channels: int,
    *,
    device: str,
) -> ConvRotInt8Tensor:
    torch.manual_seed(1234)
    weight = torch.randn(
        output_channels,
        input_channels,
        3,
        3,
        3,
        device=device,
        dtype=torch.float16,
    ).mul_(0.02)
    group_size = 64 if input_channels <= 128 else 256
    return ConvRotInt8Tensor.from_hp(
        weight, group_size=group_size, act_per_tensor_scale=torch.tensor(0.02, device=device)
    )


@pytest.mark.parametrize(
    ("padding", "spatial_mode", "stride", "expected"),
    [
        ((1, 1, 1, 1, 2, 0), "reflect", (1, 1, 1), (2, 32, 5, 16, 18)),
        ((0, 1, 0, 1, 2, 0), "reflect", (1, 2, 2), (2, 32, 5, 8, 9)),
        ((0, 0, 0, 0, 2, 0), "zeros", (1, 1, 1), (2, 32, 5, 14, 16)),
        ((1, 1, 1), "zeros", (1, 1, 1), (2, 32, 5, 16, 18)),
        (1, "reflect", (1, 1, 1), (2, 32, 5, 16, 18)),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_fake_conv3d_preserves_shape_and_output_dtype(
    padding: int | tuple[int, int, int] | tuple[int, int, int, int, int, int],
    spatial_mode: SpatialPaddingMode,
    stride: tuple[int, int, int],
    expected: tuple[int, ...],
    dtype: torch.dtype,
) -> None:
    input = torch.empty(2, 128, 5, 16, 18, device="meta", dtype=dtype)  # noqa: A001
    qdata = torch.empty(32, 3, 3, 3, 128, device="meta", dtype=torch.int8)
    scale = torch.empty(32, device="meta", dtype=torch.float32)

    output = conv3d(
        input,
        _packed(qdata, scale, input_scale=0.01),
        stride=stride,
        padding=padding,
        spatial_padding_mode=spatial_mode,
    )

    assert output.shape == expected
    assert output.dtype is torch.float16


def test_conv3d_rejects_unsupported_input_dtype() -> None:
    qdata = torch.empty(32, 3, 3, 3, 128, dtype=torch.int8)
    scale = torch.ones(32, dtype=torch.float32)
    with pytest.raises(ValueError, match="input must be float16"):
        conv3d(
            torch.empty(1, 128, 3, 8, 8, dtype=torch.float64),
            _packed(qdata, scale, input_scale=0.01),
            padding=(1, 1, 1, 1, 2, 0),
            spatial_padding_mode="reflect",
        )


@pytest.mark.parametrize("device", ["cpu", "meta"])
@pytest.mark.parametrize(
    ("shape", "padding_key", "message"),
    [
        ((1, 128, 0, 4, 4), "reflect", "dimensions must be positive"),
        ((1, 128, 1, 1, 4), "reflect", "smaller than height and width"),
        ((1, 128, 1, 4, 1), "reflect_right", "smaller than height and width"),
        ((1, 128, 1, 2, 2), "none", "does not fit"),
        ((1, 768, 1, 4, 4), "reflect", "power-of-two"),
        ((1, 8192, 1, 4, 4), "reflect", "power-of-two"),
    ],
)
def test_eager_and_fake_reject_unsupported_shapes(device, shape, padding_key, message):
    pads, mode = _CAUSAL_PADDING[padding_key]
    with pytest.raises(ValueError, match=message):
        conv3d(
            torch.empty(shape, device=device, dtype=torch.float16),
            _packed(
                torch.empty(1, 3, 3, 3, shape[1], device=device, dtype=torch.int8),
                torch.ones(1, device=device),
            ),
            padding=pads,
            spatial_padding_mode=mode,
        )


@pytest.mark.gpu
@pytest.mark.skipif(not _native_available(), reason="requires a native Conv3D backend")
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_custom_ops_schema_fake_and_dynamic_compile_contracts(dtype):
    input = torch.randn(1, 64, 2, 3, 3, device="cuda", dtype=dtype)  # noqa: A001
    qdata = torch.zeros(4, 3, 3, 3, 64, device="cuda", dtype=torch.int8)
    scale = torch.ones(4, 1, device="cuda")
    conv_args = (
        qdata,
        scale,
        None,
        64,
        torch.tensor(0.02, device="cuda"),
        [1, 1, 1],
        [1, 1, 1, 1, 2, 0],
        True,
        None,
    )
    torch.library.opcheck(torch.ops.piper_kernels.convrot_int8_conv3d.default, (input, *conv_args))
    torch.library.opcheck(
        torch.ops.piper_kernels.convrot_int8_conv3d.default,
        (
            input,
            *conv_args,
            torch.ones(64, device="cuda"),
            torch.zeros(64, device="cuda"),
            8,
            1e-6,
        ),
    )


def test_merged_custom_op_rejects_partial_norm_arguments() -> None:
    x = torch.empty(1, 64, 2, 3, 3, device="meta", dtype=torch.float16)
    qdata = torch.empty(4, 3, 3, 3, 64, device="meta", dtype=torch.int8)
    scale = torch.empty(4, 1, device="meta")
    input_scale = torch.empty((), device="meta")
    base = (x, qdata, scale, None, 64, input_scale, [1, 1, 1], [1, 1, 1, 1, 2, 0], True, None)
    with pytest.raises(ValueError, match="norm_weight, norm_bias, and positive norm_groups"):
        torch.ops.piper_kernels.convrot_int8_conv3d.default(*base, torch.empty(64, device="meta"))
    with pytest.raises(ValueError, match="norm_weight, norm_bias, and positive norm_groups"):
        torch.ops.piper_kernels.convrot_int8_conv3d.default(*base, None, None, 8, 1e-6)


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("gradient", ["input", "weight_scale", "bias", "residual"])
def test_public_convolution_rejects_autograd_before_custom_op_dispatch(fused, gradient):
    tensors = {
        "input": torch.zeros(1, 64, 1, 3, 3, dtype=torch.float16),
        "weight_scale": torch.ones(4),
        "bias": torch.zeros(4, dtype=torch.float16),
        "residual": torch.zeros(1, 4, 1, 3, 3, dtype=torch.float16),
    }
    tensors[gradient].requires_grad_()
    weight = torch.zeros(4, 3, 3, 3, 64, dtype=torch.int8)
    args = (_packed(weight, tensors["weight_scale"]), tensors["bias"])
    pads, mode = _CAUSAL_PADDING["reflect"]

    def run():
        if fused:
            return conv3d(
                tensors["input"],
                *args,
                padding=pads,
                spatial_padding_mode=mode,
                norm_weight=torch.ones(64),
                norm_bias=torch.zeros(64),
                norm_groups=8,
                norm_eps=1e-6,
                activation="silu",
                residual=tensors["residual"],
            )
        return conv3d(
            tensors["input"],
            *args,
            padding=pads,
            spatial_padding_mode=mode,
            residual=tensors["residual"],
        )

    with torch.enable_grad(), pytest.raises(RuntimeError, match="inference-only"):
        run()
    with torch.no_grad(), pytest.raises(ValueError, match="requires a supported"):
        run()


@pytest.mark.parametrize("gradient", ["weight", "bias"])
def test_public_fusion_rejects_trainable_normalization(gradient):
    affine = {"weight": torch.ones(64), "bias": torch.zeros(64)}
    affine[gradient].requires_grad_()
    pads, mode = _CAUSAL_PADDING["reflect"]
    with torch.enable_grad(), pytest.raises(RuntimeError, match="inference-only"):
        conv3d(
            torch.zeros(1, 64, 1, 3, 3, dtype=torch.float16),
            _packed(torch.zeros(4, 3, 3, 3, 64, dtype=torch.int8), torch.ones(4)),
            padding=pads,
            spatial_padding_mode=mode,
            norm_weight=affine["weight"],
            norm_bias=affine["bias"],
            norm_groups=8,
            norm_eps=1e-6,
            activation="silu",
        )


def test_conv3d_rejects_forward_mode_ad() -> None:
    pads, mode = _CAUSAL_PADDING["reflect"]
    x = torch.zeros(1, 64, 1, 3, 3, dtype=torch.float16)
    w = _packed(torch.zeros(4, 3, 3, 3, 64, dtype=torch.int8), torch.ones(4))
    with forward_ad.dual_level(), torch.no_grad():
        dual_x = forward_ad.make_dual(x, torch.ones_like(x))
        with pytest.raises(RuntimeError, match=r"is inference-only and does not support autograd"):
            conv3d(dual_x, w, padding=pads, spatial_padding_mode=mode)


@pytest.mark.gpu
@pytest.mark.skipif(not _native_available(), reason="requires a native Conv3D backend")
@pytest.mark.parametrize(
    ("shape", "outputs", "padding_key", "stride", "residual_mode"),
    [
        ((1, 128, 3, 16, 16), 128, "reflect", (1, 1, 1), "strided"),
        ((1, 128, 3, 17, 19), 256, "reflect_right", (1, 2, 2), None),
        ((2, 256, 5, 7, 9), 128, "none", (2, 2, 2), "strided"),
        ((1, 512, 3, 5, 7), 65, "reflect", (2, 1, 1), None),
        ((1, 1024, 2, 3, 3), 32, "reflect", (1, 1, 1), "strided"),
        ((1, 64, 1, 2, 2), 7, "reflect", (1, 1, 1), None),
        ((2, 256, 2, 48, 64), 256, "reflect", (1, 1, 1), "contiguous"),
        ((1, 64, 4, 64, 64), 64, "reflect", (1, 1, 1), "contiguous"),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_triton_conv3d_matches_reference(
    shape: tuple[int, ...],
    outputs: int,
    padding_key: str,
    stride: tuple[int, int, int],
    residual_mode: str | None,
    dtype: torch.dtype,
) -> None:
    torch.manual_seed(5678)
    batch, channels, frames, height, width = shape
    input = torch.randn(  # noqa: A001
        batch, channels, frames, width, height, device="cuda", dtype=dtype
    ).transpose(3, 4)
    weight = _weight(outputs, channels, device="cuda")
    bias = torch.randn(outputs * 2, device="cuda", dtype=torch.float16)[::2].mul_(0.01)
    group_size = 64 if channels <= 128 else 256
    pads, mode = _CAUSAL_PADDING[padding_key]
    output_frames = (frames + pads[4] + pads[5] - 3) // stride[0] + 1
    output_height = (input.shape[3] + pads[2] + pads[3] - 3) // stride[1] + 1
    output_width = (input.shape[4] + pads[0] + pads[1] - 3) // stride[2] + 1
    if residual_mode == "contiguous":
        residual = torch.randn(
            batch,
            outputs,
            output_frames,
            output_height,
            output_width,
            device="cuda",
            dtype=torch.float16,
        ).mul_(0.1)
    elif residual_mode == "strided":
        residual = (
            torch.randn(
                batch,
                outputs,
                output_frames,
                output_width,
                output_height,
                device="cuda",
                dtype=torch.float16,
            )
            .transpose(3, 4)
            .mul_(0.1)
        )
    else:
        residual = None

    with torch.no_grad():
        actual = conv3d(
            input,
            weight,
            bias,
            stride=stride,
            padding=pads,
            spatial_padding_mode=mode,
            residual=residual,
        )
        expected = reference.conv3d(
            input,
            weight.qdata,
            weight.scale,
            bias,
            group_size,
            weight.act_per_tensor_scale,
            stride,
            padding=pads,
            spatial_reflection=mode == "reflect",
            residual=residual,
        )

    torch.testing.assert_close(actual, expected, atol=4e-3, rtol=4e-3)


@pytest.mark.gpu
@pytest.mark.skipif(not _native_available(), reason="requires a native Conv3D backend")
@pytest.mark.parametrize(
    ("padding", "pad6", "spatial_mode"),
    [
        (1, (1, 1, 1, 1, 1, 1), "zeros"),
        ((1, 1, 1), (1, 1, 1, 1, 1, 1), "reflect"),
        ((0, 1, 1), (1, 1, 1, 1, 0, 0), "zeros"),
    ],
)
def test_triton_conv3d_symmetric_and_non_causal_padding_matches_reference(
    padding, pad6, spatial_mode
) -> None:
    torch.manual_seed(404)
    input = torch.randn(1, 64, 4, 6, 7, device="cuda", dtype=torch.float16)  # noqa: A001
    weight = _weight(32, 64, device="cuda")
    bias = torch.randn(32, device="cuda", dtype=torch.float16).mul_(0.01)
    with torch.no_grad():
        actual = conv3d(
            input,
            weight,
            bias,
            padding=padding,
            spatial_padding_mode=spatial_mode,
        )
        expected = reference.conv3d(
            input,
            weight.qdata,
            weight.scale,
            bias,
            64,
            weight.act_per_tensor_scale,
            (1, 1, 1),
            padding=pad6,
            spatial_reflection=spatial_mode == "reflect",
            residual=None,
        )
    torch.testing.assert_close(actual, expected, atol=4e-3, rtol=4e-3)


@pytest.mark.gpu
@pytest.mark.skipif(not _native_available(), reason="requires a native Conv3D backend")
@pytest.mark.parametrize(
    ("channels", "height", "width"), [(128, 16, 16), (256, 33, 35), (512, 5, 7), (1024, 3, 3)]
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_triton_group_norm_silu_conv3d_matches_reference(channels, height, width, dtype) -> None:
    torch.manual_seed(9012)
    input = torch.randn(  # noqa: A001
        2, channels, 3, width, height, device="cuda", dtype=dtype
    ).transpose(3, 4)
    norm_weight = torch.randn(channels * 2, device="cuda")[::2]
    norm_bias = torch.randn(channels * 2, device="cuda")[::2]
    weight = _weight(32, channels, device="cuda")
    bias = torch.randn(64, device="cuda", dtype=torch.float16)[::2].mul_(0.01)
    group_size = 64 if channels <= 128 else 256
    pads, mode = _CAUSAL_PADDING["reflect"]

    with torch.no_grad():
        actual = conv3d(
            input,
            weight,
            bias,
            padding=pads,
            spatial_padding_mode=mode,
            norm_weight=norm_weight,
            norm_bias=norm_bias,
            norm_groups=32,
            norm_eps=1e-6,
            activation="silu",
        )
        expected = reference.group_norm_silu_conv3d(
            input,
            norm_weight,
            norm_bias,
            32,
            1e-6,
            weight.qdata,
            weight.scale,
            bias,
            group_size,
            weight.act_per_tensor_scale,
            (1, 1, 1),
            padding=pads,
            spatial_reflection=True,
            residual=None,
        )

    torch.testing.assert_close(actual, expected, atol=4e-3, rtol=4e-3)


@pytest.mark.gpu
@pytest.mark.skipif(not _native_available(), reason="requires a native Conv3D backend")
def test_group_norm_preserves_small_variance_at_large_frame_offsets():
    torch.manual_seed(31415)
    offsets = torch.tensor([1000.0, -1000.0], device="cuda").view(1, 1, 2, 1, 1)
    activation = (offsets + 0.5 * torch.randn(1, 128, 2, 33, 35, device="cuda")).half()
    weight, bias = torch.ones(128, device="cuda"), torch.zeros(128, device="cuda")
    target = AcceleratorTarget.from_device(activation.device)
    plan = dispatch.select_execution_plan(
        target,
        contracts.Conv3dPlanInputs(
            channels=128,
            outputs=128,
            output_rows=2 * 33 * 35,
        ),
    )
    actual = dispatch.prepare_group_norm_silu_input(
        activation,
        weight,
        bias,
        32,
        1e-6,
        64,
        torch.tensor(0.02, device="cuda"),
        plan=plan.preparation,
    )
    expected = reference._prepare_group_norm_silu_input(
        activation, weight, bias, 32, 1e-6, 64, torch.tensor(0.02, device="cuda")
    )
    # Tiny FP32 reduction differences may cross a quantization rounding boundary.
    torch.testing.assert_close(actual, expected, atol=1, rtol=0)
    assert (actual != expected).float().mean().item() < 0.01


@pytest.mark.gpu
@pytest.mark.skipif(not _native_available(), reason="requires a native Conv3D backend")
def test_unaligned_contiguous_weight_uses_pointer_loads():
    activation = torch.randn(1, 128, 2, 3, 3, device="cuda", dtype=torch.float16)
    weight = _weight(256, 128, device="cuda")
    qdata, scale = weight.qdata, weight.scale
    unaligned = torch.empty(qdata.numel() + 1, device="cuda", dtype=torch.int8)[1:].view_as(qdata)
    unaligned.copy_(qdata)
    assert unaligned.is_contiguous()
    assert unaligned.data_ptr() % 16 != 0
    args = (activation, unaligned, scale, None, 64, weight.act_per_tensor_scale, (1, 1, 1))
    pads, mode = _CAUSAL_PADDING["reflect"]
    actual = conv3d(activation, _packed(unaligned, scale), padding=pads, spatial_padding_mode=mode)
    expected = reference.conv3d(*args, padding=pads, spatial_reflection=True, residual=None)
    torch.testing.assert_close(actual, expected, atol=4e-3, rtol=4e-3)


def _nvidia_native_available() -> bool:
    return (
        _native_available() and AcceleratorTarget.from_device(torch.device("cuda")).is_nvidia_cuda
    )


@pytest.mark.gpu
@pytest.mark.skipif(not _nvidia_native_available(), reason="requires a native NVIDIA backend")
@pytest.mark.parametrize(
    ("shape", "outputs", "padding_key", "stride", "fused"),
    [
        ((1, 128, 3, 32, 32), 256, "reflect", (1, 1, 1), False),
        ((1, 256, 3, 16, 16), 128, "reflect", (1, 1, 1), True),
        ((2, 256, 5, 17, 19), 130, "reflect_right", (1, 2, 2), False),
        ((1, 512, 2, 8, 8), 48, "reflect", (1, 1, 1), True),
    ],
)
def test_sm8x_tiles_match_reference_and_production_on_any_nvidia_gpu(
    shape, outputs, padding_key, stride, fused
):
    torch.manual_seed(2718)
    channels = shape[1]
    activation = torch.randn(shape, device="cuda", dtype=torch.float16)
    weight = _weight(outputs, channels, device="cuda")
    bias = torch.randn(outputs, device="cuda", dtype=torch.float16).mul_(0.01)
    norm_weight = 1 + 0.1 * torch.randn(channels, device="cuda")
    norm_bias = 0.1 * torch.randn(channels, device="cuda")
    group_size = 64 if channels <= 128 else 256
    pads, mode = _CAUSAL_PADDING[padding_key]
    operands = (weight.qdata, weight.scale, bias, group_size, weight.act_per_tensor_scale, stride)
    flags = {"padding": pads, "spatial_reflection": mode == "reflect"}
    norm = (activation, norm_weight, norm_bias, 32, 1e-6)
    sm8x = dispatch.default_execution_plan(
        activation,
        weight.qdata,
        stride,
        target=AcceleratorTarget("cuda", "sm89"),
        padding=pads,
    )

    conv_operands = contracts.Conv3dOperands(
        weight_qdata=weight.qdata,
        weight_scale=weight.scale,
        bias=bias,
        input_scale=weight.act_per_tensor_scale,
        stride=stride,
        padding=pads,
        spatial_reflection=mode == "reflect",
        residual=None,
    )
    with torch.no_grad():
        if fused:
            actual = dispatch.conv3d(
                activation,
                conv_operands,
                group_size=group_size,
                norm_weight=norm_weight,
                norm_bias=norm_bias,
                norm_groups=32,
                norm_epsilon=1e-6,
                execution_plan=sm8x,
                target=AcceleratorTarget("cuda", "sm89"),
            )
            production = conv3d(
                activation,
                weight,
                bias,
                stride=stride,
                padding=pads,
                spatial_padding_mode=mode,
                norm_weight=norm_weight,
                norm_bias=norm_bias,
                norm_groups=32,
                norm_eps=1e-6,
                activation="silu",
            )
            expected = reference.group_norm_silu_conv3d(*norm, *operands, residual=None, **flags)
        else:
            actual = dispatch.conv3d(
                activation,
                conv_operands,
                group_size=group_size,
                execution_plan=sm8x,
                target=AcceleratorTarget("cuda", "sm89"),
            )
            production = conv3d(
                activation,
                weight,
                bias,
                stride=stride,
                padding=pads,
                spatial_padding_mode=mode,
            )
            expected = reference.conv3d(activation, *operands, residual=None, **flags)

    # INT32 accumulation is exact, so every NVIDIA tile gives the production bits.
    assert torch.equal(actual, production)
    torch.testing.assert_close(actual, expected, atol=4e-3, rtol=4e-3)


@pytest.mark.gpu
@pytest.mark.skipif(not _nvidia_native_available(), reason="requires a native NVIDIA backend")
@pytest.mark.parametrize("residual_contiguous", [True, False])
@pytest.mark.parametrize("outputs", [128, 130])
def test_nvidia_split_n_128x128_residual_and_wide_channel_2d_prepare(
    residual_contiguous: bool,
    outputs: int,
) -> None:
    """Exercise split_n>=128x128 residual epilogue and 2D-tiled group_size=16/ch=4096 prepare."""
    torch.manual_seed(777)
    x = torch.randn(1, 128, 2, 16, 16, device="cuda", dtype=torch.float16)
    weight = _weight(outputs, 128, device="cuda")
    bias = torch.randn(outputs, device="cuda", dtype=torch.float16).mul_(0.01)
    residual = (
        torch.randn(1, outputs, 2, 16, 16, device="cuda", dtype=torch.float16).mul_(0.1)
        if residual_contiguous
        else torch.randn(1, outputs, 2, 16, 16, device="cuda", dtype=torch.float16)
        .transpose(3, 4)
        .mul_(0.1)
    )
    pads = (1, 1, 1, 1, 2, 0)
    plan = contracts.ConvolutionExecutionPlan(
        preparation=contracts.PreparationPlan(32, 8),
        convolution=contracts.ConvolutionPlan(128, 128, 64, 8, 4),
    )
    operands = contracts.Conv3dOperands(
        weight_qdata=weight.qdata,
        weight_scale=weight.scale,
        bias=bias,
        input_scale=weight.act_per_tensor_scale,
        stride=(1, 1, 1),
        padding=pads,
        spatial_reflection=True,
        residual=residual,
    )
    with torch.no_grad():
        actual = dispatch.conv3d(x, operands, group_size=64, execution_plan=plan)
        expected = reference.conv3d(
            x,
            weight.qdata,
            weight.scale,
            bias,
            64,
            weight.act_per_tensor_scale,
            (1, 1, 1),
            padding=pads,
            spatial_reflection=True,
            residual=residual,
        )
    torch.testing.assert_close(actual, expected, atol=4e-3, rtol=4e-3)

    if residual_contiguous and outputs == 128:
        for ch, gs in ((64, 16), (4096, 256)):
            act = torch.randn(1, ch, 1, 4, 8, device="cuda", dtype=torch.float16)
            scale = torch.tensor(0.05, device="cuda")
            got = dispatch.prepare_input(act, gs, scale, plan=plan.preparation)
            ref = reference._prepare_input(act, gs, scale)
            torch.testing.assert_close(got, ref, atol=1, rtol=0)
            assert (got != ref).float().mean().item() < 1e-3


@pytest.mark.gpu
@pytest.mark.skipif(not _native_available(), reason="requires a native Conv3D backend")
@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("with_residual", [False, True])
def test_triton_conv3d_inductor_fullgraph_dynamic_compile(fused: bool, with_residual: bool) -> None:
    torch._dynamo.reset()
    weight = _weight(16, 64, device="cuda")
    bias = torch.randn(16, device="cuda", dtype=torch.float16).mul_(0.01)
    norm_weight = torch.ones(64, device="cuda")
    norm_bias = torch.zeros(64, device="cuda")

    def run(activation: torch.Tensor, residual: torch.Tensor | None) -> torch.Tensor:
        if fused:
            return conv3d(
                activation,
                weight,
                bias,
                padding=(1, 1, 1, 1, 2, 0),
                spatial_padding_mode="reflect",
                norm_weight=norm_weight,
                norm_bias=norm_bias,
                norm_groups=8,
                norm_eps=1e-6,
                activation="silu",
                residual=residual,
            )
        return conv3d(
            activation,
            weight,
            bias,
            padding=(1, 1, 1, 1, 2, 0),
            spatial_padding_mode="reflect",
            residual=residual,
        )

    compiled = torch.compile(run, fullgraph=True, dynamic=True)
    with torch.no_grad():
        for frames, height, width in ((2, 5, 7), (3, 7, 9)):
            activation = torch.randn(
                1, 64, frames, height, width, device="cuda", dtype=torch.float16
            )
            residual = (
                torch.randn(1, 16, frames, height, width, device="cuda", dtype=torch.float16).mul_(
                    0.1
                )
                if with_residual
                else None
            )
            torch.testing.assert_close(
                compiled(activation, residual), run(activation, residual), atol=0, rtol=0
            )
