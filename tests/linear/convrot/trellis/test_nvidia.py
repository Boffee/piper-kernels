"""Cross-vendor and NVIDIA GPU linear and CUDA-graph tests for ``ConvRotTrellisTensor``."""

from __future__ import annotations

import math

import pytest
import torch
from _accelerators import (
    convrot_int8_w8a8_available,
    exact_sm120_available,
    rdna4_available,
    sm80_plus_available,
)
from _trellis_fixtures import decode_trellis_to_int8, make_trellis_2d_components
from _triton_inspection import capture_triton_launches, record_triton_launches
from torch._dynamo.testing import CompileCounterWithBackend
from torch.nn import functional as F  # noqa: N812

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops import GraphWorkspace, Norm, linear, linear_projections, prepare_input
from piper_kernels.ops._linear.convrot.trellis import reference as trellis_reference
from piper_kernels.ops._linear.convrot.trellis._nvidia import tuning as nvidia_tuning
from piper_kernels.weights import ConvRotTrellisTensor

from ._helpers import (
    assert_gpu_small_batch_matches,
    convrot_int8_mark,
    gpu_mark,
    make_trellis_inputs,
    make_weight,
    multi_gpu_mark,
    plan_nvidia_gemm,
    plan_nvidia_gemv,
    sm80_plus_mark,
    tolerance,
    variable_row_widths,
)

pytestmark = [pytest.mark.gpu, gpu_mark]


def _assert_nvidia_splitk_launch(
    launched: list[str],
    device: torch.device,
    rows: int,
    *,
    out_features: int,
    in_features: int,
    block_size: int,
    stream_bytes: int,
    require_splitk: bool = False,
    gemm: bool = False,
) -> None:
    if not exact_sm120_available():
        return
    plan_fn = plan_nvidia_gemm if gemm else plan_nvidia_gemv
    planned = plan_fn(
        AcceleratorTarget.from_device(device),
        int(torch.cuda.get_device_properties(device).multi_processor_count),
        rows,
        out_features=out_features,
        in_features=in_features,
        block_size=block_size,
        stream_bytes=stream_bytes,
    )
    planned_sk = planned is not None and planned.split_k > 1
    assert not require_splitk or planned_sk
    assert "int8_splitk_reduce_kernel" not in launched


@pytest.mark.parametrize("variable_rows", [False, True], ids=["uniform", "variable"])
@pytest.mark.parametrize("block_size", [256, 128], ids=["bs256", "bs128"])
def test_gpu_dequantize_matches_cpu_reference(variable_rows: bool, block_size: int) -> None:
    out_features, in_features = 16, block_size * 4
    row_widths = variable_row_widths(out_features, block_size) if variable_rows else None
    bitstreams, block_scales, scale, offsets = make_trellis_inputs(
        out_features, in_features, block_size=block_size, row_widths=row_widths, seed=303
    )
    gpu_bs = bitstreams.cuda()
    gpu_sc = block_scales.cuda()
    gpu_scale = scale.cuda()
    gpu_offsets = offsets.cuda()

    w_trellis = ConvRotTrellisTensor.from_quantized(
        gpu_bs, gpu_sc, gpu_scale, gpu_offsets, block_size=block_size, group_size=16
    )
    w_cpu = ConvRotTrellisTensor.from_quantized(
        bitstreams, block_scales, scale, offsets, block_size=block_size, group_size=16
    )
    torch.testing.assert_close(
        w_trellis.dequantize(torch.float32).cpu(),
        w_cpu.dequantize(torch.float32),
        rtol=1e-5,
        atol=1e-5,
    )
    torch.testing.assert_close(
        w_trellis.t().dequantize(torch.float32).cpu(),
        w_cpu.t().dequantize(torch.float32),
        rtol=1e-5,
        atol=1e-5,
    )
    w_int8 = decode_trellis_to_int8(
        gpu_bs, gpu_sc, gpu_scale, gpu_offsets, block_size=block_size, group_size=16
    )
    torch.testing.assert_close(
        w_trellis.dequantize(torch.float32),
        w_int8.dequantize(torch.float32),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize(
    ("dtype", "rows", "use_bias"),
    [
        (torch.bfloat16, 1, False),
        (torch.float16, 1, True),
        (torch.float32, 2, False),
        (torch.bfloat16, 2, True),
        (torch.float16, 3, False),
        (torch.float32, 3, True),
        (torch.bfloat16, 4, True),
        (torch.float16, 4, False),
    ],
)
def test_gpu_small_batch_w8a8_gemv_matches_reference(
    dtype: torch.dtype, rows: int, use_bias: bool
) -> None:
    out_features, in_features = 77, 512  # unaligned N tail
    weight = make_weight(
        out_features,
        in_features,
        block_size=256,
        group_size=256,
        dtype=dtype,
        device="cuda",
        bytes_per_block=144,
        seed=400 + rows,
    )
    torch.manual_seed(400 + rows)
    x = torch.randn(rows, in_features, dtype=dtype, device="cuda") * 0.1
    bias = torch.randn(out_features, dtype=torch.float32, device="cuda") if use_bias else None

    assert_gpu_small_batch_matches(x, weight, bias)


@pytest.mark.parametrize(
    ("dtype", "rows"),
    [
        (torch.bfloat16, 1),
        (torch.float16, 2),
        (torch.float32, 3),
        (torch.bfloat16, 4),
        (torch.float16, 1),
        (torch.float32, 4),
    ],
)
def test_gpu_sm120_aligned_w8a8_gemv_matches_reference(dtype: torch.dtype, rows: int) -> None:
    out_features, in_features = 128, 512
    weight = make_weight(
        out_features,
        in_features,
        block_size=256,
        group_size=256,
        dtype=dtype,
        device="cuda",
        bytes_per_block=144,
        seed=420 + rows,
    )
    torch.manual_seed(420 + rows)
    x = torch.randn(rows, in_features, dtype=dtype, device="cuda") * 0.1
    bias = torch.randn(out_features, dtype=dtype, device="cuda")

    assert_gpu_small_batch_matches(x, weight, bias)


@pytest.mark.parametrize(
    (
        "out_features",
        "in_features",
        "block_size",
        "group_size",
        "bytes_per_block",
        "variable_rows",
        "rows",
    ),
    [
        (256, 512, 256, 256, 64, False, 1),
        (256, 512, 256, 256, 64, False, 4),
        (256, 512, 256, 256, 192, False, 1),
        (256, 512, 256, 256, 192, False, 4),
        (192, 2688, 128, 16, None, True, 4),
        (4101, 256, 256, 64, None, True, 4),
        (64, 65536, 256, 256, 144, False, 4),
    ],
    ids=[
        "m1-2.0bpw",
        "m4-2.0bpw",
        "m1-6.0bpw",
        "m4-6.0bpw",
        "m4-bs128-var-aligned",
        "m4-bs256-var-large-n",
        "m4-splitk-n64-k65536",
    ],
)
def test_gpu_sm120_aligned_w8a8_rates_var_and_splitk(
    out_features: int,
    in_features: int,
    block_size: int,
    group_size: int,
    bytes_per_block: int | None,
    variable_rows: bool,
    rows: int,
) -> None:
    row_widths = variable_row_widths(out_features, block_size) if variable_rows else None
    weight = make_weight(
        out_features,
        in_features,
        block_size=block_size,
        group_size=group_size,
        dtype=torch.bfloat16,
        device="cuda",
        bytes_per_block=bytes_per_block,
        row_widths=row_widths,
        seed=520 + rows,
    )
    assert weight.bitstreams.numel() % 4 == 0
    torch.manual_seed(520 + rows)
    x = torch.randn(rows, in_features, dtype=torch.bfloat16, device="cuda") * 0.05
    bias = torch.randn(out_features, dtype=torch.bfloat16, device="cuda")

    assert_gpu_small_batch_matches(x, weight, bias)


@pytest.mark.parametrize(
    ("out_features", "in_features", "block_size", "group_size", "bytes_per_block", "variable_rows"),
    [
        (128, 512, 256, 256, 64, False),  # 2.0 code bpw
        (301, 512, 256, 64, 112, False),  # 3.5 code bpw + N tail
        (128, 512, 256, 256, 176, False),  # 5.5 code bpw
        (96, 2688, 128, 16, None, True),  # bs=128 + variable-row
        (64, 64, 16, 16, 8, False),  # minimal block_size=16 at 4.0 code bpw
        (64, 64, 16, 16, 12, False),  # minimal block_size=16
        (64, 65536, 256, 256, 144, False),  # triggers Split-K > 1 (> 2 MiB, low N)
    ],
    ids=[
        "2.0bpw",
        "3.5bpw-tail",
        "5.5bpw",
        "bs128-variable",
        "bs16-4bpw",
        "bs16",
        "splitk-n64-k65536",
    ],
)
def test_gpu_gemv_variants_rates_nonpow2_and_splitk(
    out_features: int,
    in_features: int,
    block_size: int,
    group_size: int,
    bytes_per_block: int | None,
    variable_rows: bool,
) -> None:
    row_widths = variable_row_widths(out_features, block_size) if variable_rows else None
    weight = make_weight(
        out_features,
        in_features,
        block_size=block_size,
        group_size=group_size,
        dtype=torch.bfloat16,
        device="cuda",
        bytes_per_block=bytes_per_block,
        row_widths=row_widths,
        seed=501,
    )
    torch.manual_seed(502)
    x_full = torch.randn(4, 2 * in_features, dtype=torch.bfloat16, device="cuda")[..., ::2] * 0.05
    bias = torch.randn(out_features, dtype=torch.bfloat16, device="cuda")

    biases = (bias, None) if in_features >= 65536 else (bias,)
    for active_bias in biases:
        for x in (x_full[0], x_full.view(2, 2, in_features)):
            assert_gpu_small_batch_matches(x, weight, active_bias)


def test_gpu_xmul4_false_tail_and_splitk_odd_n() -> None:
    rtol, atol = tolerance(torch.bfloat16)

    # Rejection of unaligned GPU bitstreams + odd N=77 at small block_size=16.
    bs_x, sc_x, scale_x, off_x = make_trellis_inputs(
        77, 256, block_size=16, bytes_per_block=12, seed=540
    )
    padded = torch.empty(bs_x.numel() + 4, dtype=torch.uint8, device="cuda")
    bs_unaligned = padded[1 : 1 + bs_x.numel()]
    with pytest.raises(ValueError, match="storage offset must be 4-byte aligned"):
        ConvRotTrellisTensor.from_quantized(
            bs_unaligned,
            sc_x.cuda(),
            scale_x.cuda(),
            off_x.cuda(),
            block_size=16,
            group_size=16,
            logical_dtype=torch.bfloat16,
        )
    w_odd = ConvRotTrellisTensor.from_quantized(
        bs_x.cuda(),
        sc_x.cuda(),
        scale_x.cuda(),
        off_x.cuda(),
        block_size=16,
        group_size=16,
        logical_dtype=torch.bfloat16,
    )
    bias_x = torch.randn(77, dtype=torch.bfloat16, device="cuda")
    for rows in (1, 4):
        torch.manual_seed(541 + rows)
        x = torch.randn(rows, 256, dtype=torch.bfloat16, device="cuda") * 0.1
        assert_gpu_small_batch_matches(x, w_odd, bias_x)

    # Odd out_features=77 across small-batch cutoffs with minimal aligned blocks.
    w_tail = make_weight(
        77,
        16,
        block_size=16,
        group_size=16,
        bytes_per_block=12,
        dtype=torch.bfloat16,
        device="cuda",
        seed=545,
    )
    assert w_tail.bitstreams.numel() % 4 == 0
    bias_tail = torch.randn(77, dtype=torch.bfloat16, device="cuda")
    for rows in (1, 4, 8):
        torch.manual_seed(546 + rows)
        x = torch.randn(rows, 16, dtype=torch.bfloat16, device="cuda") * 0.1
        actual = F.linear(x, w_tail, bias_tail)
        expected = trellis_reference.linear_w8a8(
            x.cpu(),
            w_tail.bitstreams.cpu(),
            w_tail.block_scales.cpu(),
            w_tail.scale.cpu(),
            w_tail.row_offsets.cpu(),
            bias_tail.cpu(),
            16,
            16,
        )
        torch.testing.assert_close(
            actual.cpu(), expected, rtol=max(rtol, 2e-2), atol=max(atol, 5e-3)
        )

    # M=8, odd out_features=65, deep K=65536 (exercises Split-K > 1).
    w_sk = make_weight(
        65,
        65536,
        block_size=256,
        group_size=256,
        bytes_per_block=144,
        dtype=torch.bfloat16,
        device="cuda",
        seed=550,
    )
    torch.manual_seed(551)
    x_sk = torch.randn(8, 65536, dtype=torch.bfloat16, device="cuda") * 0.05
    bias_sk = torch.randn(65, dtype=torch.bfloat16, device="cuda")
    if convrot_int8_w8a8_available(x_sk.device):
        w_sk_int8 = decode_trellis_to_int8(
            w_sk.bitstreams,
            w_sk.block_scales,
            w_sk.scale,
            w_sk.row_offsets,
            block_size=256,
            group_size=256,
            logical_dtype=torch.bfloat16,
        )
        assert torch.equal(F.linear(x_sk, w_sk, bias_sk), F.linear(x_sk, w_sk_int8, bias_sk))


@convrot_int8_mark
@pytest.mark.parametrize(
    ("rows", "variable_rows", "dtype"),
    [
        (5, False, torch.bfloat16),
        (5, True, torch.float16),
        (8, False, torch.float32),
        (8, True, torch.bfloat16),
        (9, False, torch.float16),
        (9, True, torch.float32),
        (16, False, torch.bfloat16),
        (16, True, torch.float16),
        (32, False, torch.float32),
        (64, True, torch.bfloat16),
    ],
)
def test_gpu_large_batch_w8a8_prefill_matches_int8(
    rows: int, variable_rows: bool, dtype: torch.dtype
) -> None:
    block_size, out_features, in_features, group_size = (
        (128, 160, 384, 16) if variable_rows else (256, 320, 512, 256)
    )
    row_widths = variable_row_widths(out_features, block_size) if variable_rows else None
    bitstreams, block_scales, scale, offsets = make_trellis_inputs(
        out_features, in_features, block_size=block_size, row_widths=row_widths, seed=600 + rows
    )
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
    torch.manual_seed(600 + rows)
    x = torch.randn(rows, in_features, dtype=dtype, device="cuda") * 0.1
    bias_tensor = torch.randn(out_features, dtype=torch.float32, device="cuda")

    rtol, atol = tolerance(dtype)
    for active_bias in (None, bias_tensor):
        actual = F.linear(x, w_trellis, active_bias)
        expected_int8 = F.linear(x, w_int8, active_bias)
        assert torch.equal(actual, expected_int8)

        expected_ref = trellis_reference.linear_w8a8(
            x.cpu(),
            bitstreams,
            block_scales,
            scale,
            offsets,
            None if active_bias is None else active_bias.cpu(),
            block_size,
            group_size,
        )
        # Dynamic INT8 activation quantization can flip +/-0.5 ties between GPU and CPU FWHT.
        torch.testing.assert_close(
            actual.cpu(), expected_ref, rtol=max(rtol, 2e-2), atol=max(atol, 5e-3)
        )


@convrot_int8_mark
@pytest.mark.parametrize(
    ("rows", "out_features", "in_features"),
    [
        (16, 9000, 4096),
        (1024, 9000, 4096),
        (256, 4096, 8448),
        (512, 8192, 8192),
    ],
    ids=["m16-32mib", "m1024-64mib", "m256-widek", "m512-64mib-sm120"],
)
@pytest.mark.parametrize("variable_rows", [False, True], ids=["uniform", "variable"])
def test_gpu_large_batch_w8a8_multi_chunk_matches_int8(
    rows: int, out_features: int, in_features: int, variable_rows: bool
) -> None:
    # Exercises both 32 MiB multi-chunk and 64 MiB single-chunk scratch budgets across targets.
    block_size, group_size = 256, 256
    row_widths = variable_row_widths(out_features, block_size) if variable_rows else None
    bitstreams, block_scales, scale, offsets = make_trellis_inputs(
        out_features, in_features, block_size=block_size, row_widths=row_widths, seed=707 + rows
    )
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
    )
    w_int8 = decode_trellis_to_int8(
        gpu_bs,
        gpu_sc,
        gpu_scale,
        gpu_offsets,
        block_size=block_size,
        group_size=group_size,
    )
    torch.manual_seed(708 + rows)
    x = torch.randn(rows, in_features, dtype=torch.bfloat16, device="cuda") * 0.05
    bias = torch.randn(out_features, dtype=torch.bfloat16, device="cuda")

    actual = F.linear(x, w_trellis, bias)
    expected = F.linear(x, w_int8, bias)
    assert torch.equal(actual, expected)


@sm80_plus_mark
@pytest.mark.parametrize(
    (
        "rows",
        "out_features",
        "in_features",
        "block_size",
        "bytes_per_block",
        "variable_rows",
        "dtype",
        "splitk",
    ),
    [
        (9, 77, 64, 64, 48, False, torch.bfloat16, False),
        (9, 77, 128, 64, 40, False, torch.bfloat16, False),
        (16, 77, 192, 64, 40, False, torch.bfloat16, False),
        (9, 77, 128, 128, 96, False, torch.bfloat16, False),
        (16, 65, 512, 128, 96, False, torch.float16, False),
        (32, 129, 768, 256, 144, False, torch.bfloat16, False),
        (9, 77, 256, 256, 144, False, torch.bfloat16, False),
        (33, 65, 768, 256, 192, False, torch.float16, False),
        (64, 129, 512, 128, 72, False, torch.bfloat16, False),
        (65, 14336, 4096, 256, 144, False, torch.bfloat16, False),
        (128, 14336, 4096, 128, 96, False, torch.float16, False),
        (192, 4096, 4096, 64, 40, False, torch.bfloat16, False),
        (192, 4096, 4096, 128, 96, False, torch.bfloat16, False),
        (192, 4096, 4096, 256, 144, False, torch.bfloat16, False),
        (256, 2048, 4096, 256, 192, False, torch.float16, True),
        # Split-K: blocks_per_row=17 w/ split_k=8 tests empty tails; M=64/96/128 exercise Split-K.
        (16, 1024, 4352, 256, 144, False, torch.bfloat16, True),
        (64, 14336, 4096, 256, 144, False, torch.bfloat16, True),
        (96, 2048, 8448, 256, 144, False, torch.bfloat16, True),
        (128, 4096, 4096, 64, 40, False, torch.bfloat16, True),
        # Variable-row SM120 across all 3 block sizes, unsplit & Split-K, M=9..256.
        (9, 77, 192, 64, None, True, torch.bfloat16, False),
        (16, 65, 512, 128, None, True, torch.float16, False),
        (32, 129, 768, 256, None, True, torch.bfloat16, False),
        (64, 14336, 4096, 256, None, True, torch.bfloat16, True),
        (128, 4096, 4096, 128, None, True, torch.float16, True),
        (256, 2048, 4096, 256, None, True, torch.bfloat16, True),
    ],
    ids=[
        "m9-oddn-bs64-1blk-w2-bf16",
        "m9-oddn-bs64-2blk-bf16",
        "m16-oddn-bs64-bf16",
        "m9-oddn-bs128-1blk-w2-bf16",
        "m16-oddn-bs128-w2-fp16",
        "m32-oddn-bs256-bf16",
        "m9-oddn-bs256-1blk-bf16",
        "m33-oddn-bs256-6bpw-fp16",
        "m64-oddn-bs128-bf16",
        "m65-14336x4096-bs256",
        "m128-14336x4096-bs128-w2",
        "m192-4096x4096-bs64-multi-mtile",
        "m192-4096x4096-bs128-multi-mtile",
        "m192-4096x4096-bs256-multi-mtile",
        "m256-bs256-w2-multi-mtile-splitk",
        "m16-1024x4352-splitk-empty-tails",
        "m64-14336x4096-splitk",
        "m96-2048x8448-splitk",
        "m128-4096x4096-bs64-splitk",
        "m9-oddn-bs64-var-bf16",
        "m16-oddn-bs128-var-fp16",
        "m32-oddn-bs256-var-bf16",
        "m64-14336x4096-bs256-var-splitk",
        "m128-4096x4096-bs128-var-splitk",
        "m256-2048x4096-bs256-var-splitk",
    ],
)
def test_gpu_sm120_gluon_w8a8_launches_and_matches_int8(
    rows: int,
    out_features: int,
    in_features: int,
    block_size: int,
    bytes_per_block: int | None,
    variable_rows: bool,
    dtype: torch.dtype,
    splitk: bool,
) -> None:
    group_size = 256 if block_size == 256 else 64
    row_widths = variable_row_widths(out_features, block_size) if variable_rows else None
    bitstreams, block_scales, scale, row_offsets = make_trellis_inputs(
        out_features,
        in_features,
        block_size=block_size,
        bytes_per_block=bytes_per_block,
        row_widths=row_widths,
        seed=900 + rows + block_size + int(splitk) + int(variable_rows) * 17,
    )
    block_scales[0, 0] = 0
    block_scales[-1, -1] = 255
    gpu_bs = bitstreams.cuda()
    gpu_sc = block_scales.cuda()
    gpu_scale = scale.cuda()
    gpu_offsets = row_offsets.cuda()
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
    torch.manual_seed(910 + rows)
    x = torch.randn(rows, in_features, dtype=dtype, device="cuda") * 0.05
    biases: list[torch.Tensor | None] = [
        None,
        torch.randn(out_features, dtype=dtype, device="cuda"),
    ]
    if dtype is not torch.float32:
        biases.append(torch.randn(out_features, dtype=torch.float32, device="cuda"))

    nv_arch = nvidia_tuning.resolve_arch_tuning(AcceleratorTarget.from_device(x.device))
    assert nv_arch is not None
    expect_gluon = rows <= nvidia_tuning.gemm_max_rows(
        nv_arch, out_features=out_features, in_features=in_features
    )
    for active_bias in biases:
        actual, launched = record_triton_launches(lambda b=active_bias: F.linear(x, w_trellis, b))
        assert ("trellis_w8a8_gemm_nvidia_kernel" in launched) is expect_gluon
        _assert_nvidia_splitk_launch(
            launched,
            x.device,
            rows,
            out_features=out_features,
            in_features=in_features,
            block_size=block_size,
            stream_bytes=int(gpu_bs.numel()),
            require_splitk=splitk,
            gemm=True,
        )
        assert torch.equal(actual, F.linear(x, w_int8, active_bias))

    if variable_rows and rows == 32 and block_size == 256 and not splitk:
        # Exercise slice-invariant non-zero row_offsets[0] on SM120 Gluon SMEM W8A8.
        assert row_offsets is not None
        plan = w_trellis.row_slice_plan(13, 91, cpu_slots={"row_offsets": row_offsets})
        tensors, _ = w_trellis.as_storage()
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
        assert sliced.row_offsets is not None
        assert int(sliced.row_offsets[0].item()) > 0
        bias_slice = biases[1]
        assert bias_slice is not None
        sliced_out, sliced_launched = record_triton_launches(
            lambda: F.linear(x, sliced, bias_slice[13:91])
        )
        assert "trellis_w8a8_gemm_nvidia_kernel" in sliced_launched
        assert torch.equal(sliced_out, F.linear(x, w_int8, bias_slice)[:, 13:91])


@sm80_plus_mark
@pytest.mark.parametrize(
    ("rows", "out_features", "in_features", "block_size", "group_size", "bpb", "use_var"),
    [
        (16, 160, 512, 32, 16, None, True),
        (16, 128, 512, 32, 16, None, False),
        (257, 2048, 8448, 256, 256, 144, False),
        (257, 2048, 8448, 256, 256, None, True),
        (257, 4096, 4096, 64, 64, 40, False),
        (257, 4096, 4096, 128, 64, 96, False),
    ],
    ids=[
        "m16-bs32-variable",
        "m16-bs32",
        "m257-over-max",
        "m257-over-max-variable",
        "m257-bs64",
        "m257-bs128",
    ],
)
def test_gpu_sm120_gluon_w8a8_ineligible_fallbacks(
    rows: int,
    out_features: int,
    in_features: int,
    block_size: int,
    group_size: int,
    bpb: int | None,
    use_var: bool,
) -> None:
    row_widths = variable_row_widths(out_features, block_size) if use_var else None
    w_fb = make_weight(
        out_features,
        in_features,
        block_size=block_size,
        group_size=group_size,
        bytes_per_block=bpb,
        row_widths=row_widths,
        device="cuda",
        seed=930 + rows + block_size,
    )
    x_fb = torch.randn(rows, in_features, dtype=torch.bfloat16, device="cuda") * 0.05
    out_fb, launched_fb = record_triton_launches(lambda: F.linear(x_fb, w_fb))
    assert "trellis_w8a8_gemm_nvidia_kernel" not in launched_fb
    w_fb_i8 = decode_trellis_to_int8(
        w_fb.bitstreams,
        w_fb.block_scales,
        w_fb.scale,
        w_fb.row_offsets,
        block_size=block_size,
        group_size=group_size,
        logical_dtype=torch.bfloat16,
    )
    assert torch.equal(out_fb, F.linear(x_fb, w_fb_i8))


@sm80_plus_mark
def test_gpu_sm120_gluon_w8a8_compile_and_cuda_graph() -> None:
    w_dyn = make_weight(
        2048, 8448, block_size=256, group_size=256, bytes_per_block=144, device="cuda", seed=940
    )
    w_dyn_i8 = decode_trellis_to_int8(
        w_dyn.bitstreams,
        w_dyn.block_scales,
        w_dyn.scale,
        w_dyn.row_offsets,
        block_size=256,
        group_size=256,
        logical_dtype=torch.bfloat16,
    )
    bias_dyn = torch.randn(2048, dtype=torch.bfloat16, device="cuda")
    torch.compiler.reset()
    counter = CompileCounterWithBackend("inductor")
    compiled_fn = torch.compile(
        lambda inp: F.linear(inp, w_dyn, bias_dyn),
        backend=counter,
        fullgraph=True,
        dynamic=True,
    )
    for rows in (3, 4, 5, 8, 9, 16, 32, 64, 96, 128, 192, 256):
        x_d = torch.randn(rows, 8448, dtype=torch.bfloat16, device="cuda") * 0.05
        torch._dynamo.mark_dynamic(x_d, 0)
        actual_d = compiled_fn(x_d)
        assert torch.equal(actual_d, F.linear(x_d, w_dyn_i8, bias_dyn))
    assert counter.frame_count == 1

    x1 = torch.randn(1, 8448, dtype=torch.bfloat16, device="cuda") * 0.05
    assert torch.equal(compiled_fn(x1), F.linear(x1, w_dyn_i8, bias_dyn))

    for var_rows in (False, True):
        w_g = (
            w_dyn
            if not var_rows
            else make_weight(
                2048,
                8448,
                block_size=256,
                group_size=256,
                row_widths=variable_row_widths(2048, 256),
                device="cuda",
                seed=945,
            )
        )
        w_g_i8 = (
            w_dyn_i8
            if not var_rows
            else decode_trellis_to_int8(
                w_g.bitstreams,
                w_g.block_scales,
                w_g.scale,
                w_g.row_offsets,
                block_size=256,
                group_size=256,
                logical_dtype=torch.bfloat16,
            )
        )
        for rows in (16, 96, 192):
            static_x = torch.randn(rows, 8448, dtype=torch.bfloat16, device="cuda") * 0.05
            static_out = torch.empty(rows, 2048, dtype=torch.bfloat16, device="cuda")
            F.linear(static_x, w_g, bias_dyn)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                static_out.copy_(F.linear(static_x, w_g, bias_dyn))
            torch.manual_seed(950 + rows + int(var_rows))
            static_x.copy_(torch.randn(rows, 8448, dtype=torch.bfloat16, device="cuda") * 0.05)
            graph.replay()
            assert torch.equal(static_out, F.linear(static_x, w_g_i8, bias_dyn))


@sm80_plus_mark
def test_gpu_sm120_misaligned_bitstream_rejected() -> None:
    bitstreams, block_scales, scale, offsets = make_trellis_inputs(
        4096, 4096, block_size=256, bytes_per_block=144, seed=960
    )
    raw = torch.empty(bitstreams.numel() + 16, dtype=torch.uint8, device="cuda")
    misaligned_bs = raw[1 : 1 + bitstreams.numel()]
    with pytest.raises(ValueError, match="storage offset must be 4-byte aligned"):
        ConvRotTrellisTensor.from_quantized(
            misaligned_bs,
            block_scales.cuda(),
            scale.cuda(),
            offsets.cuda(),
            block_size=256,
            group_size=256,
            logical_dtype=torch.bfloat16,
        )


@sm80_plus_mark
@pytest.mark.parametrize(
    (
        "rows",
        "out_features",
        "in_features",
        "block_size",
        "bytes_per_block",
        "variable_rows",
        "dtype",
        "splitk",
    ),
    [
        (1, 77, 64, 64, 40, False, torch.bfloat16, False),
        (2, 77, 320, 64, 48, False, torch.float16, False),
        (8, 1024, 16384, 64, 48, False, torch.bfloat16, False),
        (1, 77, 384, 128, 72, False, torch.float32, False),
        (5, 1024, 4096, 128, 96, False, torch.float16, False),
        (1, 65, 512, 256, 144, False, torch.bfloat16, False),
        (1, 28672, 1024, 256, 64, False, torch.bfloat16, False),
        (4, 1024, 8192, 256, 80, False, torch.bfloat16, False),
        (1, 2049, 1280, 256, 80, False, torch.bfloat16, False),
        (1, 2048, 4096, 256, 128, False, torch.bfloat16, False),
        (1, 4096, 4096, 256, 128, False, torch.bfloat16, False),
        (4, 1024, 8192, 256, 128, False, torch.float16, False),
        (3, 1024, 8192, 256, 144, False, torch.float16, False),
        (4, 1024, 8192, 256, 192, False, torch.float32, False),
        (8, 256, 4352, 256, 144, False, torch.bfloat16, True),
        # Variable-row SM120 across bs=64/128/256, M=1..8, warps_k, warps_n=2, & Split-K.
        (1, 77, 512, 64, None, True, torch.bfloat16, False),
        (4, 1024, 4096, 64, None, True, torch.float16, False),
        (1, 2049, 512, 128, None, True, torch.bfloat16, False),
        (8, 1024, 4096, 128, None, True, torch.float16, False),
        (1, 77, 512, 256, None, True, torch.bfloat16, False),
        (1, 77, 1280, 256, 128, True, torch.bfloat16, False),
        (1, 256, 8192, 256, None, True, torch.bfloat16, False),
        (1, 64, 16384, 256, None, True, torch.bfloat16, False),
        (1, 256, 7168, 256, None, True, torch.bfloat16, False),
        (1, 77, 256, 256, None, True, torch.bfloat16, False),
        (1, 77, 768, 256, None, True, torch.bfloat16, False),
        (2, 77, 1280, 256, None, True, torch.float16, False),
        (2, 64, 65536, 256, None, True, torch.bfloat16, True),
        (2, 4096, 2048, 256, None, True, torch.bfloat16, False),
        (4, 1024, 8192, 256, 128, True, torch.float16, False),
        (8, 256, 4352, 256, None, True, torch.bfloat16, True),
    ],
    ids=[
        "m1-oddn-bs64-1blk-bf16",
        "m2-oddn-bs64-5blk-w2-fp16",
        "m8-bs64-w2-warps_k2-bf16",
        "m1-oddn-bs128-fp32",
        "m5-bs128-w2-warps_k2-fp16",
        "m1-oddn-bs256-bf16",
        "m1-bs256-onewin-64",
        "m4-bs256-wholeblk-80-warps_k4",
        "m1-oddn-bs256-wholeblk-80-5blk",
        "m1-bs256-warps_k2-2048x4096-unsplit",
        "m1-bs256-warps_n2-4096x4096-unsplit",
        "m4-bs256-wholeblk-128-warps_k4",
        "m3-bs256-warps_k4-fp16",
        "m4-bs256-w2-warps_k4-fp32",
        "m8-256x4352-splitk-empty-tails",
        "m1-oddn-bs64-var",
        "m4-bs64-var-warps_k4",
        "m1-n2049-bs128-var",
        "m8-bs128-var-warps_k2",
        "m1-oddn-bs256-var",
        "m1-oddn-bs256-var-wholeblk-5blk",
        "m1-bs256-var-256x8192-warps_k8",
        "m1-bs256-var-64x16384-warps_k16",
        "m1-bs256-var-256x7168-nonpow2k",
        "m1-bs256-var-1blk",
        "m1-bs256-var-3blk-odd",
        "m2-bs256-var-5blk-odd",
        "m2-bs256-var-64x65536-warps_k8-splitk",
        "m2-bs256-var-4096x2048-warps_n2",
        "m4-bs256-var-wholeblk-warps_k4",
        "m8-bs256-var-splitk-empty-tails",
    ],
)
def test_gpu_sm120_w8a8_gemv_launches_and_matches_int8(
    rows: int,
    out_features: int,
    in_features: int,
    block_size: int,
    bytes_per_block: int | None,
    variable_rows: bool,
    dtype: torch.dtype,
    splitk: bool,
) -> None:
    group_size = 256 if block_size == 256 else 64
    row_widths = (
        variable_row_widths(out_features, block_size, max_bytes=bytes_per_block)
        if variable_rows
        else None
    )
    bitstreams, block_scales, scale, row_offsets = make_trellis_inputs(
        out_features,
        in_features,
        block_size=block_size,
        bytes_per_block=None if variable_rows else bytes_per_block,
        row_widths=row_widths,
        seed=970 + rows + block_size + int(splitk) + int(variable_rows) * 31,
    )
    block_scales[0, 0] = 0
    block_scales[-1, -1] = 255
    gpu_bs = bitstreams.cuda()
    gpu_sc = block_scales.cuda()
    gpu_scale = scale.cuda()
    gpu_offsets = row_offsets.cuda()
    weight = ConvRotTrellisTensor.from_quantized(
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
    torch.manual_seed(980 + rows + block_size)
    x = torch.randn(rows, in_features, dtype=dtype, device="cuda") * 0.05
    biases: list[torch.Tensor | None] = [
        None,
        torch.randn(out_features, dtype=dtype, device="cuda") * 0.05,
    ]
    if dtype is not torch.float32:
        biases.append(torch.randn(out_features, dtype=torch.float32, device="cuda") * 0.05)
    for active_bias in biases:
        actual, launched = record_triton_launches(lambda b=active_bias: F.linear(x, weight, b))
        assert "trellis_dp4a_w8a8_gemv_nvidia_kernel" in launched
        _assert_nvidia_splitk_launch(
            launched,
            x.device,
            rows,
            out_features=out_features,
            in_features=in_features,
            block_size=block_size,
            stream_bytes=int(gpu_bs.numel()),
            require_splitk=splitk,
        )
        assert torch.equal(actual, F.linear(x, w_int8, active_bias))

    if variable_rows and rows == 1 and block_size == 256 and not splitk and out_features >= 64:
        # Exercise slice-invariant non-zero row_offsets[0] on SM120 dp4a W8A8 GEMV.
        assert row_offsets is not None
        plan = weight.row_slice_plan(13, 59, cpu_slots={"row_offsets": row_offsets})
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
        assert sliced.row_offsets is not None
        assert int(sliced.row_offsets[0].item()) > 0
        bias_slice = biases[-1]
        assert bias_slice is not None
        sliced_out, sliced_launched = record_triton_launches(
            lambda: F.linear(x, sliced, bias_slice[13:59])
        )
        assert "trellis_dp4a_w8a8_gemv_nvidia_kernel" in sliced_launched
        assert torch.equal(sliced_out, F.linear(x, w_int8, bias_slice)[:, 13:59])


@sm80_plus_mark
def test_gpu_sm120_w8a8_gemv_ineligible_fallbacks() -> None:
    for label, rows, bs, bpb, dtype, use_var in (
        ("variable-bs32", 2, 32, None, torch.bfloat16, True),
        ("bs32", 2, 32, None, torch.bfloat16, False),
    ):
        in_features = 512
        w = make_weight(
            64,
            in_features,
            block_size=bs,
            group_size=16,
            dtype=dtype,
            device="cuda",
            bytes_per_block=bpb,
            row_widths=variable_row_widths(64, bs) if use_var else None,
            seed=1001 + rows + bs,
        )
        w_int8 = decode_trellis_to_int8(
            w.bitstreams,
            w.block_scales,
            w.scale,
            w.row_offsets,
            block_size=bs,
            group_size=16,
            logical_dtype=dtype,
        )
        x = torch.randn(rows, in_features, dtype=dtype, device="cuda") * 0.05
        bias = torch.randn(64, dtype=dtype, device="cuda") * 0.05
        actual, launched = record_triton_launches(lambda w_=w, x_=x, b_=bias: F.linear(x_, w_, b_))
        assert "trellis_dp4a_w8a8_gemv_nvidia_kernel" not in launched, label
        assert torch.equal(actual, F.linear(x, w_int8, bias))

    # rows=9 exceeds M <= 8 -> launches Gluon SMEM mma_v2.
    w_m9 = make_weight(
        64, 512, block_size=256, group_size=256, bytes_per_block=144, device="cuda", seed=1011
    )
    w_m9_i8 = decode_trellis_to_int8(
        w_m9.bitstreams,
        w_m9.block_scales,
        w_m9.scale,
        w_m9.row_offsets,
        block_size=256,
        group_size=256,
        logical_dtype=torch.bfloat16,
    )
    x_m9 = torch.randn(9, 512, dtype=torch.bfloat16, device="cuda") * 0.05
    actual_w8a8, launched_w8a8 = record_triton_launches(lambda: F.linear(x_m9, w_m9))
    assert "trellis_dp4a_w8a8_gemv_nvidia_kernel" not in launched_w8a8
    assert "trellis_w8a8_gemm_nvidia_kernel" in launched_w8a8
    assert torch.equal(actual_w8a8, F.linear(x_m9, w_m9_i8))


@sm80_plus_mark
def test_gpu_sm120_w8a8_gemv_compile_and_cuda_graph() -> None:
    w_dyn = make_weight(
        512, 512, block_size=256, group_size=256, bytes_per_block=144, device="cuda", seed=1020
    )
    w_dyn_i8 = decode_trellis_to_int8(
        w_dyn.bitstreams,
        w_dyn.block_scales,
        w_dyn.scale,
        w_dyn.row_offsets,
        block_size=256,
        group_size=256,
        logical_dtype=torch.bfloat16,
    )
    bias_dyn = torch.randn(512, dtype=torch.bfloat16, device="cuda") * 0.05
    torch.compiler.reset()
    counter = CompileCounterWithBackend("inductor")
    compiled_fn = torch.compile(
        lambda inp: F.linear(inp, w_dyn, bias_dyn),
        backend=counter,
        fullgraph=True,
        dynamic=True,
    )
    for rows in (2, 3, 4, 8, 9):
        x_d = torch.randn(rows, 512, dtype=torch.bfloat16, device="cuda") * 0.05
        torch._dynamo.mark_dynamic(x_d, 0)
        assert torch.equal(compiled_fn(x_d), F.linear(x_d, w_dyn_i8, bias_dyn))
    assert counter.frame_count == 1

    x1 = torch.randn(1, 512, dtype=torch.bfloat16, device="cuda") * 0.05
    assert torch.equal(compiled_fn(x1), F.linear(x1, w_dyn_i8, bias_dyn))

    # CUDA Graph capture/replay across warps_k (single-launch), warps_n=2, non-pow2 K, & Split-K.
    for out_f, in_f, bs, bpb, var_rows, expect_sk in (
        (512, 512, 256, 144, False, False),
        (256, 8192, 256, None, True, False),
        (256, 7168, 256, None, True, False),
        (2048, 4096, 256, 128, False, False),
        (4096, 2048, 256, None, True, False),
        (1024, 8192, 256, 144, False, False),
        (512, 512, 256, None, True, False),
        (1024, 8192, 256, None, True, False),
        (64, 65536, 256, None, True, True),
    ):
        w_g = make_weight(
            out_f,
            in_f,
            block_size=bs,
            group_size=256,
            bytes_per_block=bpb,
            row_widths=variable_row_widths(out_f, bs) if var_rows else None,
            device="cuda",
            seed=1030 + out_f + int(var_rows),
        )
        w_g_i8 = decode_trellis_to_int8(
            w_g.bitstreams,
            w_g.block_scales,
            w_g.scale,
            w_g.row_offsets,
            block_size=bs,
            group_size=256,
            logical_dtype=torch.bfloat16,
        )
        bias_g = torch.randn(out_f, dtype=torch.bfloat16, device="cuda") * 0.05
        for rows in (1, 4, 8):
            static_x = torch.randn(rows, in_f, dtype=torch.bfloat16, device="cuda") * 0.05
            static_out = torch.empty(rows, out_f, dtype=torch.bfloat16, device="cuda")
            _, launched = record_triton_launches(
                lambda x_=static_x, w_=w_g, b_=bias_g: F.linear(x_, w_, b_)
            )
            assert "trellis_dp4a_w8a8_gemv_nvidia_kernel" in launched
            _assert_nvidia_splitk_launch(
                launched,
                static_x.device,
                rows,
                out_features=out_f,
                in_features=in_f,
                block_size=bs,
                stream_bytes=int(w_g.bitstreams.numel()),
                require_splitk=expect_sk and rows >= 4,
            )
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                static_out.copy_(F.linear(static_x, w_g, bias_g))
            torch.manual_seed(1040 + out_f + rows + int(var_rows))
            static_x.copy_(torch.randn(rows, in_f, dtype=torch.bfloat16, device="cuda") * 0.05)
            graph.replay()
            assert torch.equal(static_out, F.linear(static_x, w_g_i8, bias_g))

    # Multi-projection GEMV exercises intra-CTA warps_k (low total_n) and warps_n=2 (med total_n).
    for ns, in_f in (((256, 256, 256), 4096), ((2048, 2048), 2048)):
        ws = [
            make_weight(
                out_f,
                in_f,
                block_size=256,
                group_size=256,
                row_widths=variable_row_widths(out_f, 256),
                device="cuda",
                seed=1060 + idx * 17 + out_f,
            )
            for idx, out_f in enumerate(ns)
        ]
        bs_list = [torch.randn(out_f, dtype=torch.bfloat16, device="cuda") * 0.05 for out_f in ns]
        x_multi = torch.randn(1, in_f, dtype=torch.bfloat16, device="cuda") * 0.05
        prep = prepare_input(x_multi, ws[0])
        specs = list(zip(ws, bs_list, strict=True))
        outs, multi_launched = record_triton_launches(
            lambda x_=x_multi, s_=specs: linear_projections(x_, s_)
        )
        assert "trellis_dp4a_w8a8_multi_gemv_nvidia_kernel" in multi_launched
        for out_actual, w_i, b_i in zip(outs, ws, bs_list, strict=True):
            assert torch.equal(out_actual, linear(prep, w_i, bias=b_i))

        # Capture fused RMSNorm prepare_input -> multi_gemv inside a CUDA Graph (exercises PDL).
        nw_multi = torch.randn(in_f, dtype=torch.bfloat16, device="cuda") * 0.5 + 1.0
        static_xm = x_multi.clone()
        _ = linear_projections(static_xm, specs, norm=Norm.rms(nw_multi))
        torch.cuda.synchronize()
        mg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(mg):
            cg_outs = linear_projections(static_xm, specs, norm=Norm.rms(nw_multi))
        torch.manual_seed(1070 + in_f + sum(ns))
        static_xm.copy_(torch.randn(1, in_f, dtype=torch.bfloat16, device="cuda") * 0.05)
        mg.replay()
        torch.cuda.synchronize()
        ref_prep = prepare_input(static_xm, ws[0], norm=Norm.rms(nw_multi))
        for cg_out, w_i, b_i in zip(cg_outs, ws, bs_list, strict=True):
            assert torch.equal(cg_out, linear(ref_prep, w_i, bias=b_i))


@pytest.mark.parametrize("use_explicit_pool", [False, True], ids=["unpooled", "pooled"])
@pytest.mark.parametrize(
    ("rows", "out_features", "in_features", "block_size"),
    [
        pytest.param(1, 128, 32768, 128, id="gemv-m1-sk"),
        pytest.param(4, 128, 32768, 128, id="gemv-m4-sk"),
        pytest.param(32, 1024, 16384, 256, id="gemm-m32-sk"),
    ],
)
def test_gpu_trellis_splitk_single_launch_graph_replay(
    use_explicit_pool: bool,
    rows: int,
    out_features: int,
    in_features: int,
    block_size: int,
) -> None:
    """Verify fused Trellis Split-K GEMV/GEMM matches INT8 across CUDA/HIP Graph replays."""
    if not (rdna4_available() or sm80_plus_available()):
        pytest.skip("requires RDNA4 or SM80+ GPU")
    bitstreams, block_scales, scale, offsets = make_trellis_2d_components(
        out_features,
        in_features,
        block_size=block_size,
        seed=910 + rows + out_features,
    )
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
        logical_dtype=torch.bfloat16,
    )
    w_int8 = decode_trellis_to_int8(
        gpu_bs,
        gpu_sc,
        gpu_scale,
        gpu_offsets,
        block_size=block_size,
        group_size=256,
        logical_dtype=torch.bfloat16,
    )
    torch.manual_seed(920 + rows)
    x = torch.randn(rows, in_features, dtype=torch.bfloat16, device="cuda") * 0.05
    bias = torch.randn(out_features, dtype=torch.bfloat16, device="cuda") * 0.05
    x_buf = x.clone()

    # Warm up compilation and verify single-launch fused Split-K (no separate reduce kernel).
    _ = F.linear(x_buf, w_trellis, bias)
    with capture_triton_launches() as launched:
        eager_out = F.linear(x_buf, w_trellis, bias)
    if rdna4_available():
        expected_kernel = (
            "trellis_int8_dot4_gemv_amd_kernel" if rows <= 8 else "trellis_w8a8_gemm_amd_kernel"
        )
        assert expected_kernel in launched
    elif sm80_plus_available():
        expected_kernel = (
            "trellis_dp4a_w8a8_gemv_nvidia_kernel"
            if rows <= 8
            else "trellis_w8a8_gemm_nvidia_kernel"
        )
        assert expected_kernel in launched
    assert "int8_splitk_reduce_kernel" not in launched
    expected_0 = F.linear(x_buf, w_int8, bias)
    torch.testing.assert_close(eager_out, expected_0, rtol=1e-2, atol=1e-2)

    graph = torch.cuda.CUDAGraph()
    out_buf: torch.Tensor
    workspace: GraphWorkspace | None = None
    if use_explicit_pool:
        workspace = GraphWorkspace(x_buf.device)
        with workspace, torch.cuda.graph(graph):
            out_buf = F.linear(x_buf, w_trellis, bias)
    else:
        with torch.cuda.graph(graph):
            out_buf = F.linear(x_buf, w_trellis, bias)

    for step in range(4):
        x_next = torch.randn(rows, in_features, dtype=torch.bfloat16, device="cuda") * 0.05
        x_buf.copy_(x_next)
        graph.replay()
        expected = F.linear(x_buf, w_int8, bias)
        torch.testing.assert_close(
            out_buf, expected, rtol=1e-2, atol=1e-2, msg=f"graph replay mismatch at step {step}"
        )


def test_gpu_truncated_variable_bounds_clamp_safely() -> None:
    # Truncated 4-byte-aligned variable-row bitstreams must clamp safely without device fault.
    for num_bytes in (0, 4):
        trunc = ConvRotTrellisTensor.from_quantized(
            torch.zeros(num_bytes, dtype=torch.uint8, device="cuda"),
            torch.zeros(1, 1, dtype=torch.uint8, device="cuda"),
            torch.ones(1, 1, dtype=torch.float32, device="cuda"),
            torch.tensor([0, 8], dtype=torch.int32, device="cuda"),
            block_size=16,
            group_size=16,
        )
        for rows in (1, 16):
            out = F.linear(torch.ones(rows, 16, dtype=torch.bfloat16, device="cuda"), trunc)
            assert out.shape == (rows, 1)
            torch.cuda.synchronize()


@pytest.mark.parametrize("variable_rows", [False, True], ids=["uniform", "variable"])
def test_gpu_pin_memory_h2d_copy_and_direct_zero_k(variable_rows: bool) -> None:
    row_widths = variable_row_widths(16, 128) if variable_rows else None
    cpu_w = make_weight(
        16,
        256,
        block_size=128,
        group_size=64,
        dtype=torch.bfloat16,
        row_widths=row_widths,
        seed=820,
    )
    pinned = cpu_w.pin_memory()
    assert pinned.is_pinned() is True
    gpu_dst = make_weight(
        16,
        256,
        block_size=128,
        group_size=64,
        dtype=torch.bfloat16,
        device="cuda",
        row_widths=list(reversed(row_widths)) if row_widths is not None else None,
        seed=821,
    )
    gpu_dst.copy_(pinned, non_blocking=True)
    torch.cuda.synchronize()
    assert gpu_dst.is_pinned() is False
    assert torch.equal(gpu_dst.bitstreams.cpu(), pinned.bitstreams)
    assert torch.equal(
        gpu_dst.block_scales.view(torch.uint8).cpu(), pinned.block_scales.view(torch.uint8)
    )
    assert torch.equal(gpu_dst.scale.cpu(), pinned.scale)
    if variable_rows:
        assert gpu_dst.row_offsets is not None
        assert pinned.row_offsets is not None
        assert torch.equal(gpu_dst.row_offsets.cpu(), pinned.row_offsets)
    torch.testing.assert_close(
        gpu_dst.dequantize(torch.float32).cpu(),
        pinned.dequantize(torch.float32),
        rtol=1e-6,
        atol=1e-6,
    )

    # Direct custom-op entrypoints must handle K == 0 cleanly without ZeroDivisionError.
    if not variable_rows:
        empty_w = make_weight(8, 0, block_size=128, group_size=64, device="cuda", seed=822)
        bias = torch.randn(8, dtype=torch.float32, device="cuda")
        for rows in (1, 16):
            x = torch.empty(rows, 0, dtype=torch.bfloat16, device="cuda")
            assert torch.equal(
                torch.ops.piper_kernels.convrot_trellis_linear.default(
                    x,
                    empty_w.bitstreams,
                    empty_w.block_scales,
                    empty_w.scale,
                    empty_w.row_offsets,
                    None,
                    empty_w.block_size,
                    empty_w.group_size,
                ),
                torch.zeros(rows, 8, dtype=torch.bfloat16, device="cuda"),
            )
            assert torch.equal(
                torch.ops.piper_kernels.convrot_trellis_linear.default(
                    x,
                    empty_w.bitstreams,
                    empty_w.block_scales,
                    empty_w.scale,
                    empty_w.row_offsets,
                    bias,
                    empty_w.block_size,
                    empty_w.group_size,
                ),
                bias.to(torch.bfloat16).expand(rows, 8),
            )


@pytest.mark.parametrize("variable_rows", [False, True], ids=["uniform", "variable"])
def test_gpu_torch_compile_dynamic_single_graph(variable_rows: bool) -> None:
    out_features, in_features, block_size, group_size = 128, 512, 256, 256
    row_widths = variable_row_widths(out_features, block_size) if variable_rows else None
    weight = make_weight(
        out_features,
        in_features,
        block_size=block_size,
        group_size=group_size,
        dtype=torch.bfloat16,
        device="cuda",
        row_widths=row_widths,
        seed=901,
    )
    bias = torch.randn(out_features, dtype=torch.bfloat16, device="cuda")

    torch.compiler.reset()
    counter = CompileCounterWithBackend("inductor")
    compiled = torch.compile(
        lambda inp: F.linear(inp, weight, bias),
        backend=counter,
        fullgraph=True,
        dynamic=True,
    )
    for rows in (3, 4, 5, 8, 9, 16, 32):
        x = torch.randn(rows, in_features, dtype=torch.bfloat16, device="cuda") * 0.1
        torch._dynamo.mark_dynamic(x, 0)
        actual = compiled(x)
        expected = F.linear(x, weight, bias)
        torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)
    assert counter.frame_count == 1

    # Also verify M=1 under dynamic compilation.
    x1 = torch.randn(1, in_features, dtype=torch.bfloat16, device="cuda") * 0.1
    torch.testing.assert_close(compiled(x1), F.linear(x1, weight, bias), rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize(
    ("variable_rows", "rows"),
    [
        pytest.param(False, 1, id="uniform-gemv-m1"),
        pytest.param(True, 1, id="variable-gemv-m1"),
        pytest.param(False, 4, id="uniform-gemv-m4"),
        pytest.param(True, 32, id="variable-prefill-m32"),
        pytest.param(False, 64, id="uniform-prefill-m64"),
        pytest.param(True, 128, id="variable-prefill-m128"),
    ],
)
def test_gpu_cuda_graph_capture_and_replay(variable_rows: bool, rows: int) -> None:
    out_features, in_features, block_size, group_size = 128, 512, 256, 256
    row_widths = variable_row_widths(out_features, block_size) if variable_rows else None
    weight = make_weight(
        out_features,
        in_features,
        block_size=block_size,
        group_size=group_size,
        dtype=torch.bfloat16,
        device="cuda",
        row_widths=row_widths,
        seed=950 + rows,
    )
    bias = torch.randn(out_features, dtype=torch.bfloat16, device="cuda")
    static_x = torch.randn(rows, in_features, dtype=torch.bfloat16, device="cuda") * 0.1
    static_out = torch.empty(rows, out_features, dtype=torch.bfloat16, device="cuda")

    # Warmup before capture
    F.linear(static_x, weight, bias)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_out.copy_(F.linear(static_x, weight, bias))

    for step in range(2):
        torch.manual_seed(960 + step)
        static_x.copy_(torch.randn(rows, in_features, dtype=torch.bfloat16, device="cuda") * 0.1)
        graph.replay()
        expected = F.linear(static_x, weight, bias)
        torch.testing.assert_close(static_out, expected, rtol=1e-2, atol=1e-2)


@multi_gpu_mark
def test_gpu_executes_cleanly_on_non_current_device() -> None:
    torch.cuda.set_device(0)
    weight = make_weight(
        96,
        512,
        block_size=256,
        group_size=256,
        dtype=torch.bfloat16,
        device="cuda:1",
        row_widths=variable_row_widths(96, 256),
        seed=990,
    )
    bias = torch.randn(96, dtype=torch.bfloat16, device="cuda:1")
    deq = weight.dequantize()
    assert deq.device == torch.device("cuda:1")
    assert torch.cuda.current_device() == 0

    has_w8a8 = convrot_int8_w8a8_available(weight.device)
    for rows in (1, 16):
        x = torch.randn(rows, 512, dtype=torch.bfloat16, device="cuda:1") * 0.1
        out = F.linear(x, weight, bias)
        assert out.device == torch.device("cuda:1")
        assert torch.cuda.current_device() == 0
        assert weight.row_offsets is not None
        expected = trellis_reference.linear_w8a8(
            x.cpu(),
            weight.bitstreams.cpu(),
            weight.block_scales.cpu(),
            weight.scale.cpu(),
            weight.row_offsets.cpu(),
            bias.cpu(),
            weight.block_size,
            weight.group_size,
        )
        rtol, atol = tolerance(torch.bfloat16)
        torch.testing.assert_close(out.cpu(), expected, rtol=rtol, atol=atol)

    if has_w8a8:
        uniform_weight = make_weight(
            96,
            512,
            block_size=256,
            group_size=256,
            dtype=torch.bfloat16,
            device="cuda:1",
            seed=991,
        )
        uniform_int8 = decode_trellis_to_int8(
            uniform_weight.bitstreams,
            uniform_weight.block_scales,
            uniform_weight.scale,
            uniform_weight.row_offsets,
            block_size=256,
            group_size=256,
            logical_dtype=torch.bfloat16,
        )
        torch.manual_seed(992)
        x_uniform = torch.randn(16, 512, dtype=torch.bfloat16, device="cuda:1") * 0.1
        out_uniform = F.linear(x_uniform, uniform_weight, bias)
        assert out_uniform.device == torch.device("cuda:1")
        assert torch.cuda.current_device() == 0
        assert torch.equal(out_uniform, F.linear(x_uniform, uniform_int8, bias))
