"""Tests for the Triton ConvRot rotation shared by weights and activations."""

import pytest
import torch
from _oracles import rotate_groups

from piper_kernels.ops import Activation
from piper_kernels.weights import ConvRotInt8Tensor
from piper_kernels.weights._convrot import dispatch as rotation_triton
from piper_kernels.weights._convrot.int8 import dispatch as int8_weight_triton


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm GPU is not available")
@pytest.mark.parametrize("group_size", [16, 64, 256])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_factorized_h4_rotation_matches_gpu_reference(
    group_size: int,
    dtype: torch.dtype,
) -> None:
    torch.manual_seed(41 + group_size)
    activation = torch.randn(5, 2 * group_size, dtype=dtype, device="cuda")
    actual = torch.empty_like(activation)

    rotation_triton.rotate_input(activation, actual, group_size)
    expected = rotate_groups(activation, group_size)

    torch.testing.assert_close(actual, expected)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm GPU is not available")
@pytest.mark.parametrize("group_size", [16, 64, 256])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_factorized_h4_rotation_handles_rounding_boundary_values(
    group_size: int,
    dtype: torch.dtype,
) -> None:
    one = torch.tensor(1.0, dtype=dtype, device="cuda")
    positive = torch.nextafter(one, torch.tensor(float("inf"), dtype=dtype, device="cuda"))
    negative = torch.nextafter(one, torch.tensor(float("-inf"), dtype=dtype, device="cuda"))
    pattern = torch.stack((one, positive, negative, -one, -positive, -negative, one, -one))
    width = 2 * group_size
    activation = pattern.repeat((width + pattern.numel() - 1) // pattern.numel())[:width]
    activation = activation.reshape(1, width)
    actual = torch.empty_like(activation)

    rotation_triton.rotate_input(activation, actual, group_size)
    expected = rotate_groups(activation, group_size)

    torch.testing.assert_close(actual, expected)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm GPU is not available")
@pytest.mark.parametrize(
    ("width", "group_size", "activation", "static"),
    [
        (128, 64, None, False),
        (128, 64, Activation.swiglu(), True),
        (5376, 256, Activation.gelu_tanh(), False),
        (5376, 256, Activation.relu2(), True),
        (8192, 256, Activation.relu2(), False),
        (8192, 256, None, True),
        (12288, 256, Activation.swiglu(), False),
        (12288, 256, Activation.gelu_tanh(), True),
        (16384, 256, None, False),
        (16384, 256, Activation.swiglu(), True),
        (28672, 256, Activation.gelu_tanh(), False),
        (28672, 256, Activation.relu2(), True),
    ],
)
def test_rotate_quantize_rows_multi_chunk_matches_split(
    width: int,
    group_size: int,
    activation: Activation | None,
    static: bool,
) -> None:
    torch.manual_seed(313)
    rows = 5
    raw_width = width * (2 if activation is not None and activation.is_gated else 1)
    x = torch.randn(rows, raw_width, dtype=torch.bfloat16, device="cuda")
    input_scale = torch.tensor(0.03, dtype=torch.float32, device="cuda") if static else None

    fused_q = torch.empty((rows, width), dtype=torch.int8, device="cuda")
    fused_s = torch.empty(rows, dtype=torch.float32, device="cuda")
    split_q = torch.empty_like(fused_q)
    split_s = torch.empty_like(fused_s)

    int8_weight_triton.fused_rotate_quantize_input(
        x,
        fused_q,
        fused_s,
        group_size,
        activation=activation,
        input_scale=input_scale,
    )
    int8_weight_triton.split_rotate_quantize_input(
        x,
        split_q,
        split_s,
        group_size,
        activation=activation,
        input_scale=input_scale,
    )

    assert torch.equal(fused_q, split_q)
    assert torch.equal(fused_s, split_s)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm GPU is not available")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_rotate_quantize_rows_preserves_fp32_range(dtype: torch.dtype) -> None:
    """Verify per-stage 0.5 H4 normalization prevents FLT_MAX overflow on wide prep."""
    rows, width, group_size = 2, 8192, 256
    hi = torch.full((rows, width), 1.0e38, dtype=dtype, device="cuda")
    hi[1, 1::2] = -1.0e38
    fused_q = torch.empty((rows, width), dtype=torch.int8, device="cuda")
    fused_s = torch.empty(rows, dtype=torch.float32, device="cuda")

    int8_weight_triton.fused_rotate_quantize_input(hi, fused_q, fused_s, group_size)
    assert fused_s.isfinite().all()
    assert (fused_s > 0).all()


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm GPU is not available")
@pytest.mark.parametrize("group_size", [16, 64, 256])
def test_rotate_input_multi_tile_matches_reference(group_size: int) -> None:
    torch.manual_seed(700 + group_size)
    activation = torch.randn(4, 1280, dtype=torch.bfloat16, device="cuda")
    actual = torch.empty_like(activation)

    rotation_triton.rotate_input(activation, actual, group_size)
    expected = rotate_groups(activation, group_size)

    torch.testing.assert_close(actual, expected)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm GPU is not available")
def test_convrot_int8_dequantize_3d_chunks_beyond_grid_z_limit() -> None:
    gen = torch.Generator().manual_seed(777)
    qdata = torch.randint(-127, 128, (65_536, 1, 16), generator=gen, dtype=torch.int8).cuda()
    scale = torch.linspace(0.01, 0.25, 65_536, dtype=torch.float32, device="cuda").reshape(
        65_536, 1, 1
    )
    weight = ConvRotInt8Tensor.from_quantized(
        qdata, scale, group_size=16, logical_dtype=torch.bfloat16
    )
    actual = weight.dequantize().cpu()
    expected = weight.to("cpu").dequantize()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm GPU is not available")
def test_convrot_wide_row_beyond_65535_tiles_matches_reference() -> None:
    wide_cols = 65_536 * 1024
    tail_start = 65_535 * 1024
    group_vals = torch.arange(-8, 8, dtype=torch.int8, device="cuda")

    qdata = torch.zeros((1, wide_cols), dtype=torch.int8, device="cuda")
    qdata[0, :16] = group_vals
    qdata[0, tail_start : tail_start + 16] = -group_vals
    scale = torch.tensor([[0.25]], dtype=torch.float32, device="cuda")
    weight = ConvRotInt8Tensor.from_quantized(
        qdata, scale, group_size=16, logical_dtype=torch.bfloat16
    )
    deq = weight.dequantize()
    expected_head = rotate_groups((group_vals.float() * 0.25).unsqueeze(0), 16).to(torch.bfloat16)
    torch.testing.assert_close(deq[:, :16], expected_head)
    torch.testing.assert_close(deq[:, tail_start : tail_start + 16], -expected_head)
    del qdata, weight, deq

    act = torch.zeros((1, wide_cols), dtype=torch.bfloat16, device="cuda")
    act[0, :16] = group_vals.to(torch.bfloat16)
    act[0, tail_start : tail_start + 16] = (-group_vals).to(torch.bfloat16)
    rotated = torch.empty_like(act)
    rotation_triton.rotate_input(act, rotated, 16)
    expected_rot = rotate_groups(group_vals.to(torch.bfloat16).unsqueeze(0), 16)
    torch.testing.assert_close(rotated[:, :16], expected_rot)
    torch.testing.assert_close(rotated[:, tail_start : tail_start + 16], -expected_rot)
    del act, rotated
