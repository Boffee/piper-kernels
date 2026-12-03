"""RDNA4 preparation, exact integer accumulation, and graph-capture regressions."""

from dataclasses import replace

import pytest
import torch
from _accelerators import rdna4_available
from torch.nn import functional

from piper_kernels.ops import conv3d
from piper_kernels.ops._conv3d.convrot.int8 import (
    _policy,
    reference,
)
from piper_kernels.ops._conv3d.convrot.int8 import triton as shared
from piper_kernels.weights import ConvRotInt8Tensor

_CAUSAL_PADDING = {
    "none": (0, 0, 0, 0, 2, 0),
    "reflect": (1, 1, 1, 1, 2, 0),
    "reflect_right": (0, 1, 0, 1, 2, 0),
}

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not rdna4_available(),
        reason="requires RDNA4 ROCm",
    ),
]


@pytest.mark.parametrize(
    ("channels", "group_size"),
    [
        (channels, group_size)
        for channels in (64, 128, 256, 512, 1024, 2048, 4096)
        for group_size in (16, 64, 256)
        if group_size <= channels
    ],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_preparation_matches_reference(channels, group_size, dtype):
    torch.manual_seed(19)
    # Exact binary values exercise saturation and nearest-even quantization ties.
    activation = (torch.randint(-32, 33, (2, channels, 3, 5, 7), device="cuda") / 16).to(dtype)
    activation[:, :, 0, 0, 0] = 32
    activation[:, :, 0, 0, 1] = -32
    activation = activation.transpose(3, 4)
    scale = torch.tensor(0.125, device="cuda")
    schedule = _policy._amd_preparation_schedule(channels)
    actual = shared._prepare_input(
        activation, group_size, scale, schedule=schedule, accelerator_backend="hip"
    )
    expected = reference._prepare_input(activation, group_size, scale)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert actual.min() == -128
    assert actual.max() == 127
    actual = shared._prepare_input(
        torch.zeros_like(activation),
        group_size,
        scale,
        schedule=schedule,
        accelerator_backend="hip",
    )
    assert torch.count_nonzero(actual) == 0


@pytest.mark.parametrize("channels", [64, 128, 256, 512, 1024, 2048, 4096])
@pytest.mark.parametrize("padding", ["reflect", "reflect_right", "none"])
def test_prepared_convolution_matches_exact_integer_accumulation(channels, padding):
    torch.manual_seed(23)
    batch, frames, height, width, outputs = 2, 3, 3, 5, 7
    prepared = torch.randint(
        -128, 128, (batch, frames, height, width, channels), device="cuda", dtype=torch.int8
    )
    weight = torch.randint(-128, 128, (outputs, 3, 3, 3, channels), device="cuda", dtype=torch.int8)
    input_scale = torch.tensor(0.003, device="cuda")
    weight_scale = torch.full((outputs, 1), 0.004, device="cuda")
    stride = (2, 2, 1)
    pads = _CAUSAL_PADDING[padding]
    actual = shared._conv3d_prepared(
        prepared,
        weight,
        weight_scale,
        None,
        input_scale,
        stride,
        execution_plan=_policy.default_execution_plan(
            prepared.permute(0, 4, 1, 2, 3),
            weight,
            stride,
            group_norm=False,
            padding=pads,
        ),
        padding=pads,
        spatial_reflection=padding != "none",
        residual=None,
    )
    padded = prepared.permute(0, 4, 1, 2, 3).float()
    if padding != "none":
        spatial_pads = (1, 1, 1, 1, 0, 0) if padding == "reflect" else (0, 1, 0, 1, 0, 0)
        padded = functional.pad(padded, spatial_pads, mode="reflect")
    padded = functional.pad(padded, (0, 0, 0, 0, 2, 0)).to(torch.int8)
    windows = padded.unfold(2, 3, stride[0]).unfold(3, 3, stride[1]).unfold(4, 3, stride[2])
    matrix = windows.permute(0, 2, 3, 4, 5, 6, 7, 1).reshape(-1, 27 * channels)
    rows = matrix.shape[0]
    accumulator = torch._int_mm(
        functional.pad(matrix, (0, 0, 0, (-rows) % 32)),
        functional.pad(weight.flatten(1), (0, 0, 0, (-outputs) % 8)).T,
    )[:rows, :outputs]
    expected = accumulator.float() * input_scale * weight_scale.T
    expected = expected.view(batch, *actual.shape[2:], outputs).permute(0, 4, 1, 2, 3).half()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("channels", [64, 2048, 4096])
def test_native_dispatch_and_graph_capture_use_live_scale(monkeypatch, fused, channels):
    torch.manual_seed(31)
    activation = torch.randn(1, channels, 2, 3, 3, device="cuda", dtype=torch.float32)
    weight = ConvRotInt8Tensor.from_quantized(
        torch.randint(-16, 16, (7, 3, 3, 3, channels), device="cuda", dtype=torch.int8),
        torch.full((7,), 0.001, device="cuda"),
        group_size=64,
        logical_dtype=torch.float16,
        act_per_tensor_scale=torch.tensor(0.02, device="cuda"),
    )
    norm_weight = torch.randn(channels, device="cuda")
    norm_bias = torch.randn(channels, device="cuda")

    def run():
        if fused:
            return conv3d(
                activation,
                weight,
                padding=(1, 1, 1, 1, 2, 0),
                spatial_padding_mode="reflect",
                norm_weight=norm_weight,
                norm_bias=norm_bias,
                norm_groups=8,
                norm_eps=1e-6,
                activation_fn="silu",
            )
        return conv3d(
            activation,
            weight,
            padding=(1, 1, 1, 1, 2, 0),
            spatial_padding_mode="reflect",
        )

    operands = (weight.qdata, weight.scale, None, 64, weight.act_per_tensor_scale, (1, 1, 1))
    flags = {"padding": (1, 1, 1, 1, 2, 0), "spatial_reflection": True, "residual": None}
    expected = (
        reference.group_norm_silu_conv3d(
            activation, norm_weight, norm_bias, 8, 1e-6, *operands, **flags
        )
        if fused
        else reference.conv3d(activation, *operands, **flags)
    )
    torch.testing.assert_close(run(), expected, atol=4e-3, rtol=4e-3)

    def reject_fallback(*args, **kwargs):
        pytest.fail("native convolution fell back to the portable reference")

    monkeypatch.setattr(reference, "conv3d", reject_fallback)
    monkeypatch.setattr(reference, "group_norm_silu_conv3d", reject_fallback)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = run()
    graph.replay()
    torch.testing.assert_close(captured, run(), atol=0, rtol=0)
    before = captured.clone()
    weight.act_per_tensor_scale.fill_(0.05)
    graph.replay()
    torch.testing.assert_close(captured, run(), atol=0, rtol=0)
    assert not torch.equal(before, captured)


@pytest.mark.parametrize(("channels", "fused_epilogue"), [(256, False), (512, True)])
def test_wide_seeded_convolution_matches_exact_integer_accumulation(channels, fused_epilogue):
    torch.manual_seed(29)
    batch, frames, height, width, outputs = 1, 2, 64, 64, 256
    prepared = torch.randint(
        -128, 128, (batch, frames, height, width, channels), device="cuda", dtype=torch.int8
    )
    weight = torch.randint(-128, 128, (outputs, 3, 3, 3, channels), device="cuda", dtype=torch.int8)
    # Power-of-two scales avoid non-dyadic FP32 rounding ties across 2M FP16 outputs.
    input_scale = torch.tensor(1.0 / 256.0, device="cuda")
    weight_scale = torch.full((outputs, 1), 1.0 / 256.0, device="cuda")
    bias = None
    residual = None
    if fused_epilogue:
        bias = torch.full((outputs,), 0.25, device="cuda", dtype=torch.float16)
        residual = torch.full(
            (batch, outputs, frames, height, width), 0.5, device="cuda", dtype=torch.float16
        )
    pads = _CAUSAL_PADDING["reflect"]
    production_plan = _policy.default_execution_plan(
        prepared.permute(0, 4, 1, 2, 3),
        weight,
        (1, 1, 1),
        group_norm=False,
        padding=pads,
    )
    wide_seeded_plan = replace(
        production_plan,
        convolution=_policy.ConvolutionSchedule(128, 256, 64, 8, 2),
        accumulator_seed=0x155555,
    )
    wide_unseeded_plan = replace(wide_seeded_plan, accumulator_seed=0)
    kwargs = {
        "padding": pads,
        "spatial_reflection": True,
        "residual": residual,
    }
    seeded = shared._conv3d_prepared(
        prepared,
        weight,
        weight_scale,
        bias,
        input_scale,
        (1, 1, 1),
        execution_plan=wide_seeded_plan,
        **kwargs,
    )
    unseeded = shared._conv3d_prepared(
        prepared,
        weight,
        weight_scale,
        bias,
        input_scale,
        (1, 1, 1),
        execution_plan=wide_unseeded_plan,
        **kwargs,
    )
    production = shared._conv3d_prepared(
        prepared,
        weight,
        weight_scale,
        bias,
        input_scale,
        (1, 1, 1),
        execution_plan=production_plan,
        **kwargs,
    )
    torch.testing.assert_close(seeded, unseeded, atol=0, rtol=0)
    padded = functional.pad(
        prepared.permute(0, 4, 1, 2, 3).float(), (1, 1, 1, 1, 0, 0), mode="reflect"
    )
    padded = functional.pad(padded, (0, 0, 0, 0, 2, 0)).to(torch.int8)
    windows = padded.unfold(2, 3, 1).unfold(3, 3, 1).unfold(4, 3, 1)
    matrix = windows.permute(0, 2, 3, 4, 5, 6, 7, 1).reshape(-1, 27 * channels)
    expected = torch._int_mm(matrix, weight.flatten(1).T).float() * input_scale * weight_scale.T
    expected = expected.view(batch, frames, height, width, outputs).permute(0, 4, 1, 2, 3)
    if bias is not None:
        expected = expected + bias.view(1, outputs, 1, 1, 1).float()
    if residual is not None:
        expected = expected + residual.float()
    expected = expected.half()
    torch.testing.assert_close(seeded, expected, atol=0, rtol=0)
    torch.testing.assert_close(production, expected, atol=0, rtol=0)


@pytest.mark.parametrize("fused", [False, True])
def test_dynamic_fullgraph_convolution(fused):
    weight = ConvRotInt8Tensor.from_quantized(
        torch.randint(-8, 8, (7, 3, 3, 3, 64), device="cuda", dtype=torch.int8),
        torch.full((7,), 0.001, device="cuda"),
        group_size=64,
        logical_dtype=torch.float16,
        act_per_tensor_scale=torch.tensor(0.02, device="cuda"),
    )
    norm_weight, norm_bias = torch.ones(64, device="cuda"), torch.zeros(64, device="cuda")

    def run(activation):
        if fused:
            return conv3d(
                activation,
                weight,
                padding=(1, 1, 1, 1, 2, 0),
                spatial_padding_mode="reflect",
                norm_weight=norm_weight,
                norm_bias=norm_bias,
                norm_groups=8,
                norm_eps=1e-6,
                activation_fn="silu",
            )
        return conv3d(
            activation,
            weight,
            padding=(1, 1, 1, 1, 2, 0),
            spatial_padding_mode="reflect",
        )

    compiled = torch.compile(run, dynamic=True, fullgraph=True)
    for frames, height, width in ((2, 5, 7), (3, 7, 9)):
        activation = torch.randn(1, 64, frames, height, width, device="cuda", dtype=torch.float16)
        torch.testing.assert_close(compiled(activation), run(activation), atol=0, rtol=0)
