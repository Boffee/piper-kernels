"""AMD RDNA4 GPU tests for ``ConvRotTrellisTensor`` W8A8 linear execution."""

from __future__ import annotations

import math
from typing import Any

import pytest
import torch
import triton
from _accelerators import rdna4_available, sm80_plus_available
from _trellis_fixtures import decode_trellis_to_int8
from _triton_inspection import capture_triton_launches, record_triton_launches
from torch._dynamo.testing import CompileCounterWithBackend
from torch.nn import functional as F  # noqa: N812

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops import linear, linear_projections, prepare_input
from piper_kernels.ops._linear.convrot.trellis import reference as trellis_reference
from piper_kernels.ops._linear.convrot.trellis._amd import tuning as amd_tuning
from piper_kernels.weights import ConvRotTrellisTensor

from ._helpers import (
    assert_gpu_small_batch_matches,
    convrot_int8_mark,
    gpu_mark,
    make_trellis_inputs,
    make_weight,
    rdna4_mark,
    tolerance,
    variable_row_widths,
)

pytestmark = [pytest.mark.gpu, gpu_mark]


@pytest.mark.parametrize(
    (
        "rows",
        "out_features",
        "in_features",
        "block_size",
        "group_size",
        "bytes_per_block",
        "variable_rows",
        "dtype",
    ),
    [
        (1, 1, 64, 16, 16, 12, False, torch.float16),
        (2, 63, 256, 64, 64, 48, False, torch.bfloat16),
        (3, 65, 512, 128, 256, 72, False, torch.float16),
        (1, 65, 512, 256, 64, 64, False, torch.bfloat16),
        (2, 65, 512, 256, 64, 80, False, torch.bfloat16),
        (4, 65, 512, 256, 64, 96, False, torch.float16),
        (1, 65, 512, 256, 64, 112, False, torch.bfloat16),
        (1, 65, 512, 256, 64, 128, False, torch.bfloat16),
        (1, 65, 512, 256, 64, 144, False, torch.bfloat16),
        (2, 65, 512, 256, 64, 160, False, torch.bfloat16),
        (1, 65, 512, 256, 64, 176, False, torch.float16),
        (4, 129, 512, 256, 64, 192, False, torch.bfloat16),
        (8, 129, 512, 256, 64, 192, False, torch.bfloat16),
        (2, 77, 512, 32, 16, None, True, torch.bfloat16),
        (3, 65, 512, 128, 16, None, True, torch.float16),
        (4, 129, 512, 256, 256, None, True, torch.bfloat16),
        (8, 129, 512, 256, 256, None, True, torch.float32),
        (1, 65, 512, 128, 64, 96, False, torch.bfloat16),
    ],
    ids=[
        "m1-n1-bs16-6bpw-fp16",
        "m2-n63-bs64-6bpw-bf16",
        "m3-n65-bs128-gs256-45bpw-fp16",
        "m1-n65-bs256-2bpw-onewin-bf16",
        "m2-n65-bs256-25bpw-win64-bf16",
        "m4-n65-bs256-3bpw-win64-fp16",
        "m1-n65-bs256-35bpw-b32-bf16",
        "m1-n65-bs256-4bpw-w128-bf16",
        "m1-n65-bs256-45bpw-b64-bf16",
        "m2-n65-bs256-5bpw-b64-bf16",
        "m1-n65-bs256-55bpw-b64-fp16",
        "m4-n129-bs256-gs64-6bpw-bf16",
        "m8-n129-bs256-gs64-6bpw-bf16",
        "m2-n77-bs32-var-bf16",
        "m3-n65-bs128-var-fp16",
        "m4-n129-bs256-var-bf16",
        "m8-n129-bs256-var-fp32",
        "m1-n65-bs128-bpb96-6bpw-bf16",
    ],
)
def test_gpu_rdna4_int8_gemv_edge_cases_match_reference(
    rows: int,
    out_features: int,
    in_features: int,
    block_size: int,
    group_size: int,
    bytes_per_block: int | None,
    variable_rows: bool,
    dtype: torch.dtype,
) -> None:
    row_widths = variable_row_widths(out_features, block_size) if variable_rows else None
    bitstreams, block_scales, scale, offsets = make_trellis_inputs(
        out_features,
        in_features,
        block_size=block_size,
        bytes_per_block=bytes_per_block,
        row_widths=row_widths,
        seed=560 + rows + out_features + block_size,
    )
    block_scales[0, 0] = 0
    block_scales[-1, -1] = 255
    weight = ConvRotTrellisTensor.from_quantized(
        bitstreams.cuda(),
        block_scales.cuda(),
        scale.cuda(),
        offsets.cuda(),
        block_size=block_size,
        group_size=group_size,
        logical_dtype=dtype,
    )
    w_int8 = (
        decode_trellis_to_int8(
            weight.bitstreams,
            weight.block_scales,
            weight.scale,
            weight.row_offsets,
            block_size=block_size,
            group_size=group_size,
            logical_dtype=dtype,
        )
        if rdna4_available() or sm80_plus_available(weight.device)
        else None
    )
    torch.manual_seed(570 + rows)
    x = torch.randn(rows, in_features, dtype=dtype, device="cuda") * 0.1
    biases: list[torch.Tensor | None] = [
        None,
        torch.randn(out_features, dtype=dtype, device="cuda"),
        torch.randn(out_features, dtype=torch.float32, device="cuda"),
    ]
    rtol, atol = tolerance(dtype)
    for active_bias in biases:
        actual, launched = record_triton_launches(lambda b=active_bias: F.linear(x, weight, b))
        if rdna4_available() or sm80_plus_available(x.device):
            if rdna4_available():
                assert "trellis_int8_dot4_gemv_amd_kernel" in launched
            assert w_int8 is not None
            expected_i8 = F.linear(x, w_int8, active_bias)
            if sm80_plus_available(x.device) or dtype != torch.float32:
                assert torch.equal(actual, expected_i8)
            else:
                torch.testing.assert_close(actual, expected_i8, rtol=1e-5, atol=1e-5)
        expected = trellis_reference.linear_w8a8(
            x.cpu(),
            bitstreams,
            block_scales,
            scale,
            offsets,
            None if active_bias is None else active_bias.cpu(),
            block_size,
            group_size,
        )
        torch.testing.assert_close(actual.cpu(), expected, rtol=rtol, atol=atol)


@pytest.mark.parametrize(
    ("mode", "rows", "out_features", "in_features", "dtype"),
    [
        ("zeros", 2, 65, 512, torch.bfloat16),
        ("tiny", 2, 129, 512, torch.bfloat16),
        ("large", 2, 129, 512, torch.bfloat16),
        ("spike-k65536", 1, 65, 65536, torch.float16),
    ],
    ids=["zeros", "tiny-1e-6", "large-1e4", "spike-k65536"],
)
def test_gpu_rdna4_int8_gemv_extreme_magnitudes_and_spike(
    mode: str,
    rows: int,
    out_features: int,
    in_features: int,
    dtype: torch.dtype,
) -> None:
    block_size, group_size = 256, 256
    bitstreams, block_scales, scale, offsets = make_trellis_inputs(
        out_features,
        in_features,
        block_size=block_size,
        bytes_per_block=144,
        seed=580 + rows + out_features,
    )
    block_scales[0, 0] = 0
    block_scales[-1, -1] = 255
    weight = ConvRotTrellisTensor.from_quantized(
        bitstreams.cuda(),
        block_scales.cuda(),
        scale.cuda(),
        offsets.cuda(),
        block_size=block_size,
        group_size=group_size,
        logical_dtype=dtype,
    )
    torch.manual_seed(590 + rows)
    bias = torch.randn(out_features, dtype=dtype, device="cuda") * 0.1
    if mode == "zeros":
        x = torch.zeros(rows, in_features, dtype=dtype, device="cuda")
    elif mode == "tiny":
        x = torch.randn(rows, in_features, dtype=dtype, device="cuda") * 1e-6
    elif mode == "large":
        x = torch.randn(rows, in_features, dtype=dtype, device="cuda") * 1e4
        bias = bias * 1e4
    else:
        x = torch.zeros(rows, in_features, dtype=dtype, device="cuda")
        x[:, ::block_size] = 1.0

    assert_gpu_small_batch_matches(x, weight, bias, atol_scale=1e4 if mode == "large" else 1.0)


@pytest.mark.parametrize(
    ("rows", "out_features", "in_features", "block_size", "group_size", "bytes_per_block"),
    [
        (1, 1, 16, 16, 16, 12),
        (2, 3, 256, 256, 256, 144),
    ],
    ids=["bs16-exact-repro", "bs256-wide-block"],
)
def test_gpu_rdna4_int8_gemv_large_bf16_unbiased_no_overflow(
    rows: int,
    out_features: int,
    in_features: int,
    block_size: int,
    group_size: int,
    bytes_per_block: int,
) -> None:
    blocks_per_row = in_features // block_size
    bitstreams = torch.full(
        (out_features * blocks_per_row * bytes_per_block,), 0x44, dtype=torch.uint8
    )
    block_scales = torch.full((out_features, blocks_per_row), 0xF0, dtype=torch.uint8)
    scale = torch.ones((out_features, 1), dtype=torch.float32)
    row_offsets = torch.arange(out_features + 1, dtype=torch.int32) * bytes_per_block
    weight = ConvRotTrellisTensor.from_quantized(
        bitstreams.cuda(),
        block_scales.cuda(),
        scale.cuda(),
        row_offsets.cuda(),
        block_size=block_size,
        group_size=group_size,
        logical_dtype=torch.bfloat16,
    )
    x = torch.full((rows, in_features), float(2**114), dtype=torch.bfloat16, device="cuda")
    assert_gpu_small_batch_matches(x, weight, None)


@convrot_int8_mark
@pytest.mark.parametrize(
    ("rows", "out_features", "block_size", "bytes_per_block", "variable_rows", "dtype"),
    [
        (5, 1, 64, 36, False, torch.bfloat16),
        (16, 63, 64, 48, False, torch.float16),
        (17, 77, 128, 72, False, torch.float32),
        (32, 129, 128, 96, False, torch.bfloat16),
        (33, 63, 64, 40, False, torch.float16),
        (64, 77, 128, 80, False, torch.bfloat16),
        (5, 129, 256, 64, False, torch.bfloat16),
        (5, 129, 256, 144, False, torch.float32),
        (32, 77, 256, 160, False, torch.bfloat16),
        (32, 77, 256, 192, False, torch.float16),
        (64, 129, 256, 192, False, torch.bfloat16),
        (16, 1, 256, 144, False, torch.bfloat16),
        (17, 129, 64, 36, False, torch.float16),
        (33, 1, 128, 96, False, torch.float32),
        (65, 65, 64, 48, False, torch.bfloat16),
        (129, 129, 128, 72, False, torch.float16),
        (200, 129, 256, 144, False, torch.bfloat16),
        (256, 77, 256, 192, False, torch.float32),
        (512, 129, 256, 144, False, torch.bfloat16),
        (16, 77, 256, None, True, torch.bfloat16),
        (32, 129, 128, None, True, torch.float16),
        (64, 77, 64, None, True, torch.bfloat16),
        (128, 129, 256, None, True, torch.bfloat16),
        (256, 77, 64, None, True, torch.float16),
        (300, 128, 256, None, True, torch.bfloat16),
        (384, 129, 256, None, True, torch.bfloat16),
        (384, 77, 64, None, True, torch.float16),
        (512, 129, 256, None, True, torch.bfloat16),
    ],
    ids=[
        "m5-n1-bs64-bf16",
        "m16-n63-bs64-6bpw-fp16",
        "m17-n77-bs128-fp32",
        "m32-n129-bs128-6bpw-bf16",
        "m33-n63-bs64-fp16",
        "m64-n77-bs128-5bpw-bf16",
        "m5-n129-bs256-2bpw-bf16",
        "m5-n129-bs256-fp32",
        "m32-n77-bs256-5bpw-bf16",
        "m32-n77-bs256-6bpw-fp16",
        "m64-n129-bs256-6bpw-bf16",
        "m16-n1-bs256-bf16",
        "m17-n129-bs64-fp16",
        "m33-n1-bs128-6bpw-fp32",
        "m65-n65-bs64-6bpw-bf16",
        "m129-n129-bs128-fp16",
        "m200-n129-bs256-bf16",
        "m256-n77-bs256-6bpw-fp32",
        "m512-n129-bs256-bf16",
        "m16-n77-bs256-var-bf16",
        "m32-n129-bs128-var-fp16",
        "m64-n77-bs64-var-bf16",
        "m128-n129-bs256-var-bf16",
        "m256-n77-bs64-var-fp16",
        "m300-n128-bs256-var-bf16",
        "m384-n129-bs256-var-bf16",
        "m384-n77-bs64-var-fp16",
        "m512-n129-bs256-var-bf16",
    ],
)
def test_gpu_rdna4_gluon_w8a8_edge_cases_match_int8(
    rows: int,
    out_features: int,
    block_size: int,
    bytes_per_block: int | None,
    variable_rows: bool,
    dtype: torch.dtype,
) -> None:
    in_features = block_size * 3
    group_size = 256 if block_size == 256 else 64
    row_widths = variable_row_widths(out_features, block_size) if variable_rows else None
    bitstreams, block_scales, scale, offsets = make_trellis_inputs(
        out_features,
        in_features,
        block_size=block_size,
        bytes_per_block=bytes_per_block,
        row_widths=row_widths,
        seed=750 + rows + out_features + block_size,
    )
    block_scales[0, 0] = 0
    block_scales[-1, -1] = 255
    gpu_bs = bitstreams.cuda()
    gpu_sc = block_scales.cuda()
    gpu_scale = scale.cuda()
    gpu_offsets = offsets.cuda()

    w_trellis = ConvRotTrellisTensor.from_quantized(
        gpu_bs,
        gpu_sc,
        gpu_scale,
        gpu_offsets,
        block_size=block_size,
        group_size=group_size,
        logical_dtype=dtype,
    )
    w_int8 = decode_trellis_to_int8(
        gpu_bs,
        gpu_sc,
        gpu_scale,
        gpu_offsets,
        block_size=block_size,
        group_size=group_size,
        logical_dtype=dtype,
    )
    torch.manual_seed(760 + rows)
    x = torch.randn(rows, in_features, dtype=dtype, device="cuda") * 0.05
    biases: list[torch.Tensor | None] = [
        None,
        torch.randn(out_features, dtype=dtype, device="cuda"),
    ]
    if dtype != torch.float32:
        biases.append(torch.randn(out_features, dtype=torch.float32, device="cuda"))

    for active_bias in biases:
        actual = F.linear(x, w_trellis, active_bias)
        expected = F.linear(x, w_int8, active_bias)
        assert torch.equal(actual, expected)


@convrot_int8_mark
@pytest.mark.parametrize(
    ("rows", "out_features", "block_size", "blocks_per_row", "half_rates"),
    [
        (32, 128, 256, 1, True),
        (64, 128, 128, 1, True),
        (64, 128, 64, 1, True),
        (128, 128, 256, 2, True),
        (512, 4096, 256, 2, True),
    ],
    ids=[
        "m32-bs256-bpr1-4b-aligned",
        "m64-bs128-bpr1-4b-aligned",
        "m64-bs64-bpr1-4b-aligned",
        "m128-bs256-bpr2-4b-aligned",
        "m512-n4096-bs256-halfbpw-4b-aligned",
    ],
)
def test_gpu_rdna4_gluon_w8a8_4b_aligned_and_single_block_match_int8(
    rows: int,
    out_features: int,
    block_size: int,
    blocks_per_row: int,
    half_rates: bool,
) -> None:
    """Verify bit-exact parity for 4B-aligned non-8B bitstreams, bpr=1, and half-integer bpw."""
    in_features = block_size * blocks_per_row
    group_size = 256 if block_size == 256 else 64
    if half_rates:
        half_widths = {
            256: (80, 112, 144, 176),
            128: (40, 56, 72, 88),
            64: (20, 28, 36, 44),
        }[block_size]
        row_widths = [half_widths[i % len(half_widths)] for i in range(out_features)]
    else:
        row_widths = variable_row_widths(out_features, block_size)
    bitstreams, block_scales, scale, offsets = make_trellis_inputs(
        out_features,
        in_features,
        block_size=block_size,
        bytes_per_block=None,
        row_widths=row_widths,
        seed=880 + rows + block_size + blocks_per_row,
    )
    # Force bitstreams.data_ptr() % 8 == 4 (4-byte aligned, non-8-byte aligned).
    padded = torch.empty(bitstreams.numel() + 4, dtype=torch.uint8, device="cuda")
    gpu_bs = padded[4:]
    assert gpu_bs.data_ptr() % 8 == 4
    gpu_bs.copy_(bitstreams)
    gpu_sc = block_scales.cuda()
    gpu_scale = scale.cuda()
    gpu_offsets = offsets.cuda()

    w_trellis = ConvRotTrellisTensor.from_quantized(
        gpu_bs,
        gpu_sc,
        gpu_scale,
        gpu_offsets,
        block_size=block_size,
        group_size=group_size,
        logical_dtype=torch.bfloat16,
    )
    w_int8 = decode_trellis_to_int8(
        gpu_bs,
        gpu_sc,
        gpu_scale,
        gpu_offsets,
        block_size=block_size,
        group_size=group_size,
        logical_dtype=torch.bfloat16,
    )
    torch.manual_seed(890 + rows)
    x = torch.randn(rows, in_features, dtype=torch.bfloat16, device="cuda") * 0.05
    assert torch.equal(F.linear(x, w_trellis), F.linear(x, w_int8))


@convrot_int8_mark
@pytest.mark.parametrize(
    (
        "rows",
        "out_features",
        "in_features",
        "block_size",
        "bytes_per_block",
        "variable_rows",
        "dtype",
    ),
    [
        (16, 2048, 8192, 256, 144, False, torch.bfloat16),
        (19, 1797, 8192, 256, 192, False, torch.float16),
        (32, 2048, 8192, 256, 144, False, torch.float32),
        # Variable rows include 1.0/1.5 bpw widths; use in_features=10240 so bitstream bytes
        # stay above INT8_MIN_SPLITK_WEIGHT_BYTES (8 MiB) and exercise Gluon W8A8 Split-K.
        (16, 2048, 10240, 256, None, True, torch.bfloat16),
        (32, 1921, 10240, 256, None, True, torch.float16),
    ],
    ids=[
        "m16-n2048-w1-bf16",
        "m19-n1797-w2-fp16",
        "m32-n2048-w1-fp32",
        "m16-n2048-var-bf16",
        "m32-n1921-var-fp16",
    ],
)
def test_gpu_rdna4_gluon_w8a8_splitk_matches_int8(
    rows: int,
    out_features: int,
    in_features: int,
    block_size: int,
    bytes_per_block: int | None,
    variable_rows: bool,
    dtype: torch.dtype,
) -> None:
    row_widths = variable_row_widths(out_features, block_size) if variable_rows else None
    bitstreams, block_scales, scale, offsets = make_trellis_inputs(
        out_features,
        in_features,
        block_size=block_size,
        bytes_per_block=bytes_per_block,
        row_widths=row_widths,
        seed=810 + rows + out_features,
    )
    block_scales[0, 0] = 0
    block_scales[-1, -1] = 255
    gpu_bs = bitstreams.cuda()
    gpu_sc = block_scales.cuda()
    gpu_scale = scale.cuda()
    gpu_offsets = offsets.cuda()

    w_trellis = ConvRotTrellisTensor.from_quantized(
        gpu_bs,
        gpu_sc,
        gpu_scale,
        gpu_offsets,
        block_size=block_size,
        group_size=256,
        logical_dtype=dtype,
    )
    w_int8 = decode_trellis_to_int8(
        gpu_bs,
        gpu_sc,
        gpu_scale,
        gpu_offsets,
        block_size=block_size,
        group_size=256,
        logical_dtype=dtype,
    )
    torch.manual_seed(820 + rows)
    x = torch.randn(rows, in_features, dtype=dtype, device="cuda") * 0.05
    biases: list[torch.Tensor | None] = [
        None,
        torch.randn(out_features, dtype=dtype, device="cuda"),
    ]
    if dtype != torch.float32:
        biases.append(torch.randn(out_features, dtype=torch.float32, device="cuda"))

    for active_bias in biases:
        F.linear(x, w_trellis, active_bias)
        with capture_triton_launches() as launched:
            actual = F.linear(x, w_trellis, active_bias)
        expected = F.linear(x, w_int8, active_bias)
        assert torch.equal(actual, expected)
        if rdna4_available():
            assert "trellis_w8a8_gemm_amd_kernel" in launched
            assert "int8_splitk_reduce_kernel" not in launched


@rdna4_mark
@pytest.mark.parametrize("rows", [1, 16])
def test_rdna4_wide_k_trellis_linear_uses_split_k_preparation(rows: int) -> None:
    torch.manual_seed(1409 + rows)
    out_features = 128
    rtol, atol = tolerance(torch.bfloat16)

    # K <= 32768 uses single-pass multi-chunk row preparation; K > 32768 uses Split-K preparation.
    for in_features, expect_split_k in ((18944, False), (36864, True)):
        weight = make_weight(
            out_features,
            in_features,
            block_size=256,
            group_size=64,
            dtype=torch.bfloat16,
            device="cuda",
            seed=1410 + in_features,
        )
        decoded_int8 = decode_trellis_to_int8(
            weight.bitstreams,
            weight.block_scales,
            weight.scale,
            weight.row_offsets,
            block_size=256,
            group_size=64,
            logical_dtype=torch.bfloat16,
        )
        x = torch.randn(rows, in_features, dtype=torch.bfloat16, device="cuda") * 0.1
        bias = torch.randn(out_features, dtype=torch.bfloat16, device="cuda") * 0.05

        actual, launched = record_triton_launches(
            lambda x_=x, w_=weight, b_=bias: F.linear(x_, w_, b_)
        )
        expected = F.linear(x, decoded_int8, bias)
        if expect_split_k:
            assert "convrot_int8_rotate_quantize_split_k_kernel" in launched
            assert "convrot_int8_quantize_split_k_rows_kernel" in launched
            assert "convrot_int8_rotate_quantize_rows_kernel" not in launched
        else:
            assert "convrot_int8_rotate_quantize_rows_kernel" in launched
            assert "convrot_int8_rotate_quantize_split_k_kernel" not in launched
        torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)


@rdna4_mark
@pytest.mark.parametrize(
    ("out_features", "in_features", "rows", "expected_kernel", "expected_grid_n"),
    [
        (1024, 512, 1, "trellis_int8_dot4_gemv_amd_kernel", 1024),
        (2048, 512, 1, "trellis_int8_dot4_gemv_amd_kernel", 2304),
        (2048, 512, 4, "trellis_int8_dot4_gemv_amd_kernel", 2304),
        (2048, 512, 8, "trellis_w8a8_gemm_amd_kernel", None),
        (4096, 2048, 1, "trellis_int8_dot4_lds_gemv_amd_kernel", 260),
        (4096, 2048, 8, "trellis_int8_dot4_lds_gemv_amd_kernel", 260),
        (6144, 2048, 1, "trellis_int8_dot4_lds_gemv_amd_kernel", 384),
        (6144, 2048, 8, "trellis_int8_dot4_lds_gemv_amd_kernel", 384),
    ],
    ids=[
        "unpadded-1024x512-m1-fast-bpr2",
        "padded-2048x512-m1-fast-bpr2",
        "padded-2048x512-m4-gemv",
        "shallow-2048x512-m8-wmma",
        "padded-4096x2048-m1-lds-gemv",
        "padded-4096x2048-m8-lds-gemv",
        "unpadded-6144x2048-m1-lds-gemv",
        "unpadded-6144x2048-m8-lds-gemv",
    ],
)
def test_gpu_rdna4_padded_grid_dispatch_and_int8_parity(
    monkeypatch: pytest.MonkeyPatch,
    out_features: int,
    in_features: int,
    rows: int,
    expected_kernel: str,
    expected_grid_n: int | None,
) -> None:
    weight = make_weight(
        out_features,
        in_features,
        block_size=256,
        group_size=256,
        dtype=torch.bfloat16,
        device="cuda",
        row_widths=variable_row_widths(out_features, 256),
        seed=1420 + out_features + rows,
    )
    decoded_int8 = decode_trellis_to_int8(
        weight.bitstreams,
        weight.block_scales,
        weight.scale,
        weight.row_offsets,
        block_size=256,
        group_size=256,
        logical_dtype=torch.bfloat16,
    )
    torch.manual_seed(1430 + rows)
    x = torch.randn(rows, in_features, dtype=torch.bfloat16, device="cuda") * 0.1
    bias = torch.randn(out_features, dtype=torch.bfloat16, device="cuda") * 0.05

    captured_grids: list[tuple[str, tuple[int, ...]]] = []
    orig_run: Any = triton.runtime.JITFunction.run

    def _recording_run(self: object, *args: object, grid: object, **kwargs: object) -> object:
        name = getattr(getattr(self, "fn", None), "__name__", "")
        if isinstance(grid, tuple):
            captured_grids.append((str(name), tuple(int(g) for g in grid)))
        return orig_run(self, *args, grid=grid, **kwargs)

    monkeypatch.setattr(triton.runtime.JITFunction, "run", _recording_run)
    # K in (1024, 2048, 4096) M<=8 now takes the single-launch fused kernel on F.linear;
    # exercise the prepared GEMV grid contract explicitly via linear(prepared, ...) there.
    use_prepared = (
        expected_kernel
        in ("trellis_int8_dot4_gemv_amd_kernel", "trellis_int8_dot4_lds_gemv_amd_kernel")
        and in_features
        in (
            1024,
            2048,
            4096,
        )
        and rows <= 8
    )
    if use_prepared:
        prepared = prepare_input(x, weight)
        actual, launched = record_triton_launches(lambda: linear(prepared, weight, bias))
    else:
        actual, launched = record_triton_launches(lambda: F.linear(x, weight, bias))
    assert expected_kernel in launched
    if expected_grid_n is not None:
        gemv_grids = [g for name, g in captured_grids if name == expected_kernel]
        assert gemv_grids, f"expected {expected_kernel} launch grid capture"
        assert gemv_grids[-1][0] == expected_grid_n
    assert torch.equal(actual, F.linear(x, decoded_int8, bias))


@rdna4_mark
@pytest.mark.parametrize(
    ("out_features", "in_features", "rows", "dtype"),
    [
        (2048, 4096, 1, torch.bfloat16),
        (2048, 4096, 2, torch.bfloat16),
        (2048, 4096, 3, torch.bfloat16),
        (2048, 4096, 4, torch.bfloat16),
        (2048, 4096, 5, torch.bfloat16),
        (2048, 4096, 6, torch.bfloat16),
        (2048, 4096, 7, torch.bfloat16),
        (2048, 4096, 8, torch.bfloat16),
        (2051, 4096, 1, torch.float16),
        (2051, 4096, 4, torch.float32),
        (2051, 4096, 6, torch.float16),
        (17, 2048, 4, torch.bfloat16),
        (17, 2048, 7, torch.bfloat16),
        (6144, 2048, 1, torch.bfloat16),
        (6144, 2048, 4, torch.float16),
        (6144, 2048, 6, torch.bfloat16),
        (6144, 2048, 8, torch.float32),
        (2048, 1024, 4, torch.bfloat16),
        (2048, 1024, 5, torch.bfloat16),
        (2048, 1024, 8, torch.float16),
    ],
    ids=[
        "out-proj-m1-bf16",
        "out-proj-m2-bf16",
        "out-proj-m3-bf16",
        "out-proj-m4-bf16",
        "out-proj-m5-bf16",
        "out-proj-m6-bf16",
        "out-proj-m7-bf16",
        "out-proj-m8-bf16",
        "odd-n2051-k4096-m1-fp16",
        "odd-n2051-k4096-m4-fp32",
        "odd-n2051-k4096-m6-fp16",
        "tiny-n17-k2048-m4-bf16",
        "tiny-n17-k2048-m7-bf16",
        "wide-n6144-k2048-m1-bf16",
        "wide-n6144-k2048-m4-fp16",
        "wide-n6144-k2048-m6-bf16",
        "wide-n6144-k2048-m8-fp32",
        "k1024-n2048-m4-bf16",
        "k1024-n2048-m5-bf16",
        "k1024-n2048-m8-fp16",
    ],
)
def test_gpu_rdna4_fused_rotquant_gemv_bit_exact_parity(
    out_features: int,
    in_features: int,
    rows: int,
    dtype: torch.dtype,
) -> None:
    weight = make_weight(
        out_features,
        in_features,
        block_size=256,
        group_size=256,
        dtype=dtype,
        device="cuda",
        row_widths=variable_row_widths(out_features, 256),
        seed=1500 + out_features + in_features + rows,
    )
    decoded_int8 = decode_trellis_to_int8(
        weight.bitstreams,
        weight.block_scales,
        weight.scale,
        weight.row_offsets,
        block_size=256,
        group_size=256,
        logical_dtype=dtype,
    )
    torch.manual_seed(1520 + rows)
    x = torch.randn(rows, in_features, dtype=dtype, device="cuda") * 0.1
    biases: list[torch.Tensor | None] = [
        None,
        torch.randn(out_features, dtype=dtype, device="cuda") * 0.05,
    ]
    if dtype is not torch.float32:
        biases.append(torch.randn(out_features, dtype=torch.float32, device="cuda") * 0.05)

    for bias in biases:
        actual, launched = record_triton_launches(lambda b=bias: F.linear(x, weight, b))
        assert launched == ["trellis_fused_rotquant_gemv_amd_kernel"], launched
        expected_prep = linear(prepare_input(x, weight), weight, bias)
        assert torch.equal(actual, expected_prep)
        expected_i8 = F.linear(x, decoded_int8, bias)
        if dtype is torch.float32:
            torch.testing.assert_close(actual, expected_i8, rtol=1e-5, atol=1e-5)
        else:
            assert torch.equal(actual, expected_i8)


@rdna4_mark
def test_gpu_rdna4_fused_rotquant_gemv_edge_cases_compile_and_hip_graph() -> None:
    out_features, in_features = 2048, 4096
    row_widths = variable_row_widths(out_features, 256)
    weight = make_weight(
        out_features,
        in_features,
        block_size=256,
        group_size=256,
        dtype=torch.bfloat16,
        device="cuda",
        row_widths=row_widths,
        seed=1540,
    )
    decoded_int8 = decode_trellis_to_int8(
        weight.bitstreams,
        weight.block_scales,
        weight.scale,
        weight.row_offsets,
        block_size=256,
        group_size=256,
        logical_dtype=torch.bfloat16,
    )
    bias = torch.randn(out_features, dtype=torch.bfloat16, device="cuda") * 0.05

    # 1. Non-zero row_offsets[0] slice invariance via row_slice_plan.
    plan = weight.row_slice_plan(17, 1043, cpu_slots={"row_offsets": weight.row_offsets.cpu()})
    tensors, _ = weight.as_storage()
    sliced_slots = {
        name: (
            tensors[name]
            if span is None
            else tensors[name]
            .reshape(-1)
            .narrow(0, span.offset, math.prod(span.shape))
            .view(span.shape)
        )
        for name, span in plan.slots.items()
    }
    sliced = ConvRotTrellisTensor.from_storage(sliced_slots, plan.metadata)
    assert int(sliced.row_offsets[0].item()) > 0
    x4 = torch.randn(4, in_features, dtype=torch.bfloat16, device="cuda") * 0.1
    sliced_out, sliced_launched = record_triton_launches(
        lambda: F.linear(x4, sliced, bias[17:1043])
    )
    assert sliced_launched == ["trellis_fused_rotquant_gemv_amd_kernel"]
    assert torch.equal(sliced_out, F.linear(x4, decoded_int8, bias)[:, 17:1043])

    # 2. Unaligned contiguous input view runs bit-exact directly on the fused kernel.
    unaligned_buf = torch.randn(in_features + 1, dtype=torch.bfloat16, device="cuda") * 0.1
    unaligned_x = unaligned_buf[1:].view(1, in_features)
    assert unaligned_x.is_contiguous()
    assert unaligned_x.data_ptr() % 8 != 0
    unaligned_out, unaligned_launched = record_triton_launches(
        lambda: F.linear(unaligned_x, weight, bias)
    )
    assert unaligned_launched == ["trellis_fused_rotquant_gemv_amd_kernel"]
    assert torch.equal(unaligned_out, F.linear(unaligned_x, decoded_int8, bias))

    # 3. torch.compile(fullgraph=True, dynamic=True) across M=1..8 (fused) and M=12 (WMMA).
    torch._dynamo.reset()
    counter = CompileCounterWithBackend("inductor")
    compiled = torch.compile(
        lambda t: F.linear(t, weight, bias),
        backend=counter,
        fullgraph=True,
        dynamic=True,
    )
    for rows in (2, 6, 8, 12):
        x = torch.randn(rows, in_features, dtype=torch.bfloat16, device="cuda") * 0.1
        torch._dynamo.mark_dynamic(x, 0)
        assert torch.equal(compiled(x), F.linear(x, weight, bias))
    assert counter.frame_count == 1
    x1 = torch.randn(1, in_features, dtype=torch.bfloat16, device="cuda") * 0.1
    assert torch.equal(compiled(x1), F.linear(x1, weight, bias))

    # 4. HIP graph capture and replay for M=1, M=4, M=6, and M=8 out_proj.
    for rows in (1, 4, 6, 8):
        static_x = torch.randn(rows, in_features, dtype=torch.bfloat16, device="cuda") * 0.1
        static_out = torch.empty(rows, out_features, dtype=torch.bfloat16, device="cuda")
        F.linear(static_x, weight, bias)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_out.copy_(F.linear(static_x, weight, bias))
        for step in range(2):
            torch.manual_seed(1560 + rows * 10 + step)
            static_x.copy_(
                torch.randn(rows, in_features, dtype=torch.bfloat16, device="cuda") * 0.1
            )
            graph.replay()
            assert torch.equal(static_out, F.linear(static_x, decoded_int8, bias))


@rdna4_mark
@pytest.mark.parametrize(
    ("out_features", "in_features", "rows", "dtype"),
    [
        (256, 8192, 1, torch.bfloat16),
        (256, 8192, 3, torch.bfloat16),
        (256, 8192, 5, torch.bfloat16),
        (256, 8192, 6, torch.float16),
        (256, 8192, 8, torch.float32),
        (256, 4096, 1, torch.float16),
        (256, 4096, 4, torch.float32),
        (512, 4096, 1, torch.bfloat16),
        (256, 3072, 1, torch.bfloat16),
        (17, 2048, 2, torch.bfloat16),
        (128, 8192, 3, torch.bfloat16),
        (128, 8192, 7, torch.bfloat16),
        (2048, 4096, 1, torch.bfloat16),
        (2048, 4096, 3, torch.bfloat16),
        (2048, 4096, 4, torch.float16),
        (2048, 4096, 5, torch.bfloat16),
        (2048, 4096, 6, torch.bfloat16),
        (2048, 4096, 7, torch.float16),
        (2048, 4096, 8, torch.float32),
        (2051, 1024, 1, torch.bfloat16),
        (517, 1024, 6, torch.bfloat16),
        (1024, 3072, 1, torch.bfloat16),
        (4096, 4096, 1, torch.bfloat16),
        (8192, 2048, 1, torch.float32),
        (6144, 2048, 6, torch.bfloat16),
        (2048, 8192, 1, torch.bfloat16),
        (2048, 6144, 1, torch.bfloat16),
        (517, 768, 1, torch.bfloat16),
        (2048, 2560, 4, torch.bfloat16),
        (517, 3840, 8, torch.float16),
        (1024, 5376, 4, torch.bfloat16),
        (4640, 6656, 1, torch.bfloat16),
        (10001, 6656, 1, torch.bfloat16),
        (1029, 6656, 6, torch.float16),
        (20480, 2560, 1, torch.bfloat16),
        (1024, 8448, 1, torch.bfloat16),
        (1024, 12544, 1, torch.bfloat16),
        (1024, 13056, 1, torch.bfloat16),
        (1024, 14336, 4, torch.bfloat16),
        (1024, 16384, 1, torch.bfloat16),
        (1029, 19968, 1, torch.bfloat16),
        (1024, 19968, 4, torch.float32),
        (1024, 19968, 6, torch.bfloat16),
        (256, 6656, 1, torch.bfloat16),
        (256, 19968, 4, torch.bfloat16),
        (256, 19968, 8, torch.bfloat16),
    ],
    ids=[
        "wgp-scaled-256x8192-m1-bf16",
        "wgp-scaled-256x8192-m3-bf16",
        "wgp-scaled-256x8192-m5-bf16",
        "wgp-scaled-256x8192-m6-fp16",
        "wgp-scaled-256x8192-m8-fp32",
        "wgp-scaled-256x4096-m1-fp16",
        "wgp-scaled-256x4096-m4-fp32",
        "wgp-scaled-512x4096-m1-bf16",
        "wgp-scaled-256x3072-bpw3-bf16",
        "splitk-odd-n17-k2048-m2",
        "splitk-128x8192-m3-bf16",
        "splitk-128x8192-m7-bf16",
        "lds-r1-2048x4096-m1-bf16",
        "lds-r1-2048x4096-m3-bf16",
        "lds-r1-2048x4096-m4-fp16",
        "lds-r1-2048x4096-m5-bf16",
        "lds-r1-2048x4096-m6-bf16",
        "lds-r1-2048x4096-m7-fp16",
        "lds-r1-2048x4096-m8-fp32",
        "lds-r1-odd-n2051-k1024-bf16",
        "lds-r1-odd-n517-k1024-m6-bf16",
        "lds-r1-1024x3072-bpr12-bf16",
        "lds-r2-4096x4096-m1-bf16",
        "lds-r2-8192x2048-m1-fp32",
        "lds-r1-6144x2048-m6-bf16",
        "lds-r2-2048x8192-bpr32-bf16",
        "lds-r2-2048x6144-bpr24-bf16",
        "lds-bpr3-odd-n517-k768-m1",
        "lds-bpr10-k2560-m4",
        "lds-bpr15-odd-n517-k3840-m8",
        "lds-bpr21-k5376-m4",
        "lds-bpr26-k6656-m1",
        "lds-bpr26-odd-n10001-r2-m1",
        "lds-tiled-bpr26-odd-n1029-m6",
        "lds-large-n20480-k2560-m1",
        "lds-tiled-bpr33-rem1-k8448-m1",
        "lds-tiled-bpr49-h2-rem1-k12544-m1",
        "lds-tiled-bpr51-h2-k13056-m1",
        "lds-tiled-bpr56-k14336-m4",
        "lds-tiled-bpr64-rem0-k16384-m1",
        "lds-tiled-bpr78-odd-n1029-k19968-m1",
        "lds-tiled-bpr78-k19968-m4-fp32",
        "lds-tiled-bpr78-k19968-m6",
        "splitk-gen-bpr26-n256-m1",
        "splitk-gen-bpr78-n256-m4",
        "splitk-gen-bpr78-n256-m8",
    ],
)
def test_gpu_rdna4_multiwarp_prepared_gemv_bit_exact_parity(
    out_features: int,
    in_features: int,
    rows: int,
    dtype: torch.dtype,
) -> None:
    weight = make_weight(
        out_features,
        in_features,
        block_size=256,
        group_size=256,
        dtype=dtype,
        device="cuda",
        row_widths=variable_row_widths(out_features, 256),
        seed=1600 + out_features + in_features + rows,
    )
    decoded_int8 = decode_trellis_to_int8(
        weight.bitstreams,
        weight.block_scales,
        weight.scale,
        weight.row_offsets,
        block_size=256,
        group_size=256,
        logical_dtype=dtype,
    )
    torch.manual_seed(1620 + rows)
    x = torch.randn(rows, in_features, dtype=dtype, device="cuda") * 0.1
    prepared = prepare_input(x, weight)
    biases: list[torch.Tensor | None] = [
        None,
        torch.randn(out_features, dtype=dtype, device="cuda") * 0.05,
    ]
    if dtype is not torch.float32:
        biases.append(torch.randn(out_features, dtype=torch.float32, device="cuda") * 0.05)

    num_wgps = torch.cuda.get_device_properties(x.device).multi_processor_count
    arch = amd_tuning.resolve_arch_tuning(AcceleratorTarget.from_device(x.device))
    assert arch is not None
    matched = amd_tuning.match_gemv_config(
        arch,
        block_size=256,
        rows=rows,
        out_features=out_features,
        in_features=in_features,
        num_sms=num_wgps,
    )
    if isinstance(matched, amd_tuning.AmdGemvSplitkConfig):
        resolved_kernel = "trellis_int8_dot4_splitk_gemv_amd_kernel"
    elif isinstance(matched, amd_tuning.AmdGemvLdsConfig):
        resolved_kernel = "trellis_int8_dot4_lds_gemv_amd_kernel"
    else:
        resolved_kernel = "trellis_int8_dot4_gemv_amd_kernel"
    for bias in biases:
        actual, launched = record_triton_launches(lambda b=bias: linear(prepared, weight, b))
        assert launched == [resolved_kernel], launched
        expected_i8 = F.linear(x, decoded_int8, bias)
        if dtype is torch.float32:
            torch.testing.assert_close(actual, expected_i8, rtol=1e-5, atol=1e-5)
        else:
            assert torch.equal(actual, expected_i8)


@rdna4_mark
def test_gpu_rdna4_multiwarp_prepared_edge_cases_and_fallback() -> None:
    # 1. Non-zero row_offsets[0] slice invariance on Split-K, whole-LDS (including odd-aligned
    #    non-div4 bpr=26 block_scales slice), and K-tiled LDS (bpr=78).
    for out_features, in_features, expected_kernel, sl_start, sl_end in (
        (128, 8192, "trellis_int8_dot4_splitk_gemv_amd_kernel", 13, 109),
        (128, 6656, "trellis_int8_dot4_splitk_gemv_amd_kernel", 11, 97),
        (2048, 4096, "trellis_int8_dot4_lds_gemv_amd_kernel", 19, 1061),
        (2048, 6656, "trellis_int8_dot4_lds_gemv_amd_kernel", 17, 1043),
        (1024, 19968, "trellis_int8_dot4_lds_gemv_amd_kernel", 15, 783),
    ):
        weight = make_weight(
            out_features,
            in_features,
            block_size=256,
            group_size=256,
            dtype=torch.bfloat16,
            device="cuda",
            row_widths=variable_row_widths(out_features, 256),
            seed=1650 + out_features,
        )
        decoded_int8 = decode_trellis_to_int8(
            weight.bitstreams,
            weight.block_scales,
            weight.scale,
            weight.row_offsets,
            block_size=256,
            group_size=256,
            logical_dtype=torch.bfloat16,
        )
        bias = torch.randn(out_features, dtype=torch.bfloat16, device="cuda") * 0.05
        x = torch.randn(2, in_features, dtype=torch.bfloat16, device="cuda") * 0.1
        prep = prepare_input(x, weight)

        full_out, full_launched = record_triton_launches(
            lambda p=prep, w=weight, b=bias: linear(p, w, b)
        )
        assert full_launched == [expected_kernel], full_launched
        assert torch.equal(full_out, F.linear(x, decoded_int8, bias))

        plan = weight.row_slice_plan(
            sl_start, sl_end, cpu_slots={"row_offsets": weight.row_offsets.cpu()}
        )
        tensors, _ = weight.as_storage()
        sliced_slots = {
            name: (
                tensors[name]
                if span is None
                else tensors[name]
                .reshape(-1)
                .narrow(0, span.offset, math.prod(span.shape))
                .view(span.shape)
            )
            for name, span in plan.slots.items()
        }
        sliced = ConvRotTrellisTensor.from_storage(sliced_slots, plan.metadata)
        assert int(sliced.row_offsets[0].item()) > 0
        sliced_out, sliced_launched = record_triton_launches(
            lambda p=prep, s=sliced, b=bias[sl_start:sl_end]: linear(p, s, b)
        )
        assert sliced_launched == [expected_kernel], sliced_launched
        assert torch.equal(sliced_out, F.linear(x, decoded_int8, bias)[:, sl_start:sl_end])

    # 2. 4B-aligned (non-8B) bitstream view falls back cleanly to 1-warp GEMV.
    w_mis_base = make_weight(
        256,
        4096,
        block_size=256,
        group_size=256,
        dtype=torch.bfloat16,
        device="cuda",
        row_widths=variable_row_widths(256, 256),
        seed=1688,
    )
    bs_pad = torch.empty(w_mis_base.bitstreams.numel() + 4, dtype=torch.uint8, device="cuda")
    bs_view = bs_pad[4:]
    bs_view.copy_(w_mis_base.bitstreams)
    assert bs_view.data_ptr() % 8 == 4
    w_mis = ConvRotTrellisTensor.from_quantized(
        bs_view,
        w_mis_base.block_scales,
        w_mis_base.scale,
        w_mis_base.row_offsets,
        block_size=256,
        group_size=256,
        logical_dtype=torch.bfloat16,
    )
    x_mis = torch.randn(1, 4096, dtype=torch.bfloat16, device="cuda") * 0.1
    prep_mis = prepare_input(x_mis, w_mis)
    mis_out, mis_launched = record_triton_launches(lambda: linear(prep_mis, w_mis))
    assert mis_launched == ["trellis_int8_dot4_gemv_amd_kernel"], mis_launched
    assert torch.equal(mis_out, linear(prep_mis, w_mis_base))

    # 2b. 1B/2B-aligned block_scales still runs Split-K bpw_k=4 (no bscale alignment fallback).
    w_sk_base = make_weight(
        256,
        8192,
        block_size=256,
        group_size=256,
        dtype=torch.bfloat16,
        device="cuda",
        row_widths=variable_row_widths(256, 256),
        seed=1689,
    )
    bsc_pad = torch.empty(w_sk_base.block_scales.numel() + 2, dtype=torch.uint8, device="cuda")
    bsc_view = bsc_pad[2:].view_as(w_sk_base.block_scales)
    bsc_view.copy_(w_sk_base.block_scales)
    assert bsc_view.data_ptr() % 4 == 2
    w_sk_mis = ConvRotTrellisTensor.from_quantized(
        w_sk_base.bitstreams,
        bsc_view,
        w_sk_base.scale,
        w_sk_base.row_offsets,
        block_size=256,
        group_size=256,
        logical_dtype=torch.bfloat16,
    )
    x_sk = torch.randn(1, 8192, dtype=torch.bfloat16, device="cuda") * 0.1
    prep_sk = prepare_input(x_sk, w_sk_mis)
    sk_out, sk_launched = record_triton_launches(lambda: linear(prep_sk, w_sk_mis))
    assert sk_launched == ["trellis_int8_dot4_splitk_gemv_amd_kernel"], sk_launched
    assert torch.equal(sk_out, linear(prep_sk, w_sk_base))

    # 3. Native uniform row_offsets=None parity across whole-LDS (bpr=26), tiled-LDS (bpr=78),
    #    and generalized Split-K (narrow N, bpr=78).
    for out_f, in_f, rows_u, expected_k in (
        (1029, 6656, 4, "trellis_int8_dot4_lds_gemv_amd_kernel"),
        (1024, 19968, 4, "trellis_int8_dot4_lds_gemv_amd_kernel"),
        (256, 19968, 4, "trellis_int8_dot4_splitk_gemv_amd_kernel"),
    ):
        w_base = make_weight(
            out_f,
            in_f,
            block_size=256,
            group_size=256,
            dtype=torch.bfloat16,
            device="cuda",
            bytes_per_block=128,
            seed=1695 + out_f + in_f,
        )
        w_u = ConvRotTrellisTensor.from_quantized(
            w_base.bitstreams.view(out_f, -1),
            w_base.block_scales,
            w_base.scale,
            None,
            block_size=256,
            group_size=256,
            logical_dtype=torch.bfloat16,
        )
        assert w_u.row_offsets is None
        dec_u = decode_trellis_to_int8(
            w_u.bitstreams,
            w_u.block_scales,
            w_u.scale,
            None,
            block_size=256,
            group_size=256,
            logical_dtype=torch.bfloat16,
        )
        x_u = torch.randn(rows_u, in_f, dtype=torch.bfloat16, device="cuda") * 0.1
        prep_u = prepare_input(x_u, w_u)
        out_u, launched_u = record_triton_launches(lambda p=prep_u, w=w_u: linear(p, w))
        assert launched_u == [expected_k], launched_u
        assert torch.equal(out_u, F.linear(x_u, dec_u))


@rdna4_mark
def test_gpu_rdna4_multiwarp_multi_proj_compile_and_hip_graph() -> None:
    # 1. Sibling linear_projections (multi-LDS): partial mixed bias (small b0, None b1, b2)
    #    and odd projection sizes across M=1..8.
    for ns, in_features, rows, bias_flags in (
        ((4096, 512, 512), 2048, 1, (True, False, True)),
        ((517, 1031, 259), 2048, 1, (True, False, False)),
        ((4096, 4096, 2048), 2048, 1, (False, True, False)),
        ((2048, 2048), 4096, 3, (True, True)),
        ((4096, 512, 512), 2048, 5, (True, False, True)),
        ((4096, 4096, 2048), 2048, 6, (False, True, False)),
        ((2048, 2048), 4096, 8, (True, True)),
        ((10240, 10240), 6656, 1, (True, False)),
        ((2048, 2048), 6656, 4, (True, True)),
        ((1024, 1029), 19968, 1, (False, True)),
        ((1024, 1024), 19968, 4, (True, True)),
    ):
        ws = [
            make_weight(
                n_i,
                in_features,
                block_size=256,
                group_size=256,
                dtype=torch.bfloat16,
                device="cuda",
                row_widths=variable_row_widths(n_i, 256),
                seed=1700 + in_features + n_i + idx,
            )
            for idx, n_i in enumerate(ns)
        ]
        bs: list[torch.Tensor | None] = [
            (torch.randn(n_i, dtype=torch.bfloat16, device="cuda") * 0.05 if flag else None)
            for n_i, flag in zip(ns, bias_flags, strict=True)
        ]
        x = torch.randn(rows, in_features, dtype=torch.bfloat16, device="cuda") * 0.1
        projs = list(zip(ws, bs, strict=True))
        outs, launched = record_triton_launches(lambda x=x, ps=projs: linear_projections(x, ps))
        assert "trellis_int8_dot4_multi_lds_gemv_amd_kernel" in launched, launched
        for out, w, b_i in zip(outs, ws, bs, strict=True):
            ref_i8 = F.linear(
                x,
                decode_trellis_to_int8(
                    w.bitstreams,
                    w.block_scales,
                    w.scale,
                    w.row_offsets,
                    block_size=256,
                    group_size=256,
                    logical_dtype=torch.bfloat16,
                ),
                b_i,
            )
            assert torch.equal(out, ref_i8)

    # 3. torch.compile(fullgraph=True, dynamic=True) across M=1,2,4 (multiwarp) and M=8 (1-warp).
    w_sk = make_weight(
        256,
        8192,
        block_size=256,
        group_size=256,
        dtype=torch.bfloat16,
        device="cuda",
        row_widths=variable_row_widths(256, 256),
        seed=1750,
    )
    w_lds = make_weight(
        2048,
        4096,
        block_size=256,
        group_size=256,
        dtype=torch.bfloat16,
        device="cuda",
        row_widths=variable_row_widths(2048, 256),
        seed=1751,
    )
    bias_lds = torch.randn(2048, dtype=torch.bfloat16, device="cuda") * 0.05
    torch._dynamo.reset()
    counter = CompileCounterWithBackend("inductor")
    compiled_prep = torch.compile(
        lambda t: linear(prepare_input(t, w_lds), w_lds, bias_lds),
        backend=counter,
        fullgraph=True,
        dynamic=True,
    )
    for rows in (2, 4, 8):
        x = torch.randn(rows, 4096, dtype=torch.bfloat16, device="cuda") * 0.1
        torch._dynamo.mark_dynamic(x, 0)
        assert torch.equal(compiled_prep(x), linear(prepare_input(x, w_lds), w_lds, bias_lds))
    assert counter.frame_count == 1
    x1 = torch.randn(1, 4096, dtype=torch.bfloat16, device="cuda") * 0.1
    assert torch.equal(compiled_prep(x1), linear(prepare_input(x1, w_lds), w_lds, bias_lds))

    # 4. HIP Graph capture and replay on Split-K (256x8192) and LDS (2048x4096) at M=1 and M=6.
    for rows_g in (1, 6):
        for w_g, bias_g, in_f in ((w_sk, None, 8192), (w_lds, bias_lds, 4096)):
            decoded_g = decode_trellis_to_int8(
                w_g.bitstreams,
                w_g.block_scales,
                w_g.scale,
                w_g.row_offsets,
                block_size=256,
                group_size=256,
                logical_dtype=torch.bfloat16,
            )
            static_x = torch.randn(rows_g, in_f, dtype=torch.bfloat16, device="cuda") * 0.1
            static_out = torch.empty(rows_g, w_g.shape[0], dtype=torch.bfloat16, device="cuda")
            linear(prepare_input(static_x, w_g), w_g, bias_g)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                static_out.copy_(linear(prepare_input(static_x, w_g), w_g, bias_g))
            for step in range(2):
                torch.manual_seed(1770 + in_f + rows_g * 10 + step)
                static_x.copy_(torch.randn(rows_g, in_f, dtype=torch.bfloat16, device="cuda") * 0.1)
                graph.replay()
                assert torch.equal(static_out, F.linear(static_x, decoded_g, bias_g))


@rdna4_mark
def test_gpu_rdna4_padded_grid_compile_and_hip_graph() -> None:
    out_features, in_features = 2048, 512
    weight = make_weight(
        out_features,
        in_features,
        block_size=256,
        group_size=256,
        dtype=torch.bfloat16,
        device="cuda",
        row_widths=variable_row_widths(out_features, 256),
        seed=1450,
    )
    bias = torch.randn(out_features, dtype=torch.bfloat16, device="cuda") * 0.05

    torch._dynamo.reset()
    counter = CompileCounterWithBackend("inductor")
    compiled = torch.compile(
        lambda t: F.linear(t, weight, bias),
        backend=counter,
        fullgraph=True,
        dynamic=True,
    )
    for rows in (2, 4, 8):
        x = torch.randn(rows, in_features, dtype=torch.bfloat16, device="cuda") * 0.1
        torch._dynamo.mark_dynamic(x, 0)
        torch.testing.assert_close(compiled(x), F.linear(x, weight, bias), rtol=1e-2, atol=1e-2)
    assert counter.frame_count == 1
    x1 = torch.randn(1, in_features, dtype=torch.bfloat16, device="cuda") * 0.1
    torch.testing.assert_close(compiled(x1), F.linear(x1, weight, bias), rtol=1e-2, atol=1e-2)

    # Capture and replay padded-grid fast_bpr2 M=1 in a HIP graph.
    static_x = torch.randn(1, in_features, dtype=torch.bfloat16, device="cuda") * 0.1
    static_out = torch.empty(1, out_features, dtype=torch.bfloat16, device="cuda")
    F.linear(static_x, weight, bias)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_out.copy_(F.linear(static_x, weight, bias))
    for step in range(2):
        torch.manual_seed(1460 + step)
        static_x.copy_(torch.randn(1, in_features, dtype=torch.bfloat16, device="cuda") * 0.1)
        graph.replay()
        assert torch.equal(static_out, F.linear(static_x, weight, bias))
