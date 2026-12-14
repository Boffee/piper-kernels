"""Tests for ``ConvRotTrellisTensor`` and W8A8 ``F.linear`` execution."""

from __future__ import annotations

import io
import math
import mmap
import re
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any, Protocol, cast

import pytest
import torch
import triton
from _accelerators import (
    convrot_int8_w8a8_available,
    exact_sm120_available,
    rdna4_available,
    rocm_fences_only_lds,
    sm80_plus_available,
)
from _compile_capture import TargetCapturePass
from _nvidia_resources import capture_cuda_spill_stores
from torch._dynamo.testing import CompileCounterWithBackend
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.autograd import forward_ad
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch.nn import functional as F  # noqa: N812
from torch.profiler import ProfilerActivity, profile
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops import linear, linear_projections, prepare_input
from piper_kernels.ops._linear.convrot.trellis import reference as trellis_reference
from piper_kernels.ops._linear.convrot.trellis._amd import backend as amd_backend
from piper_kernels.ops._linear.convrot.trellis._amd import tuning as amd_tuning
from piper_kernels.ops._linear.convrot.trellis._compile import compile_trellis_kernels
from piper_kernels.ops._linear.convrot.trellis._nvidia import backend as nvidia_backend
from piper_kernels.ops._linear.convrot.trellis._nvidia import tuning as nvidia_tuning
from piper_kernels.ops._linear.convrot.trellis.contracts import LinearPlanInputs
from piper_kernels.weights import ConvRotInt8Tensor, ConvRotTrellisTensor
from piper_kernels.weights.trellis import (
    TrellisHessian,
    TrellisLayout,
)

_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm")
_nvidia = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="trellis encoding requires an NVIDIA GPU",
)
_multi_gpu = pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires >= 2 GPUs")


def _decode_trellis_to_int8(
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor,
    *,
    block_size: int,
    group_size: int,
    logical_dtype: torch.dtype = torch.bfloat16,
) -> ConvRotInt8Tensor:
    trellis = ConvRotTrellisTensor.from_quantized(
        bitstreams,
        block_scales,
        scale,
        row_offsets,
        block_size=block_size,
        group_size=group_size,
        logical_dtype=logical_dtype,
    )
    target = trellis.empty_active(ConvRotInt8Tensor, device=trellis.device)
    assert isinstance(target, ConvRotInt8Tensor)
    trellis.transcode_into(target)
    return target


def _hip_target_param(arch: str, warp_size: int) -> object:
    return pytest.param(
        GPUTarget("hip", arch, warp_size),
        marks=pytest.mark.skipif(sys.platform != "linux", reason="HIP compiler is Linux-only"),
        id=f"hip-{arch}",
    )


_PRIMARY_ISA_TARGETS = [
    pytest.param(GPUTarget("cuda", 80, 32), id="cuda-80"),
    pytest.param(GPUTarget("cuda", 120, 32), id="cuda-120"),
    _hip_target_param("gfx1201", 32),
]

_SECONDARY_ISA_TARGETS = [
    pytest.param(GPUTarget("cuda", 86, 32), id="cuda-86"),
    pytest.param(GPUTarget("cuda", 89, 32), id="cuda-89"),
    pytest.param(GPUTarget("cuda", 121, 32), id="cuda-121"),
    _hip_target_param("gfx1200", 32),
]


def _tolerance(dtype: torch.dtype) -> tuple[float, float]:
    if dtype is torch.float32:
        return (2e-4, 2e-4)
    if dtype is torch.float16:
        return (6e-3, 6e-3)
    return (2.5e-2, 2.5e-2)


def _record_triton_launches(fn: Callable[[], torch.Tensor]) -> tuple[torch.Tensor, list[str]]:
    launched: list[str] = []

    def _record_launch(metadata: object) -> None:
        get_fn = getattr(metadata, "get", None)
        data = get_fn() if callable(get_fn) else None
        if isinstance(data, dict) and "name" in data:
            launched.append(str(data["name"]))

    triton.knobs.runtime.launch_enter_hook.add(_record_launch)
    try:
        output = fn()
    finally:
        triton.knobs.runtime.launch_enter_hook.remove(_record_launch)
    return output, launched


def _random_block_scales(shape: tuple[int, ...], generator: torch.Generator) -> torch.Tensor:
    return torch.randint(1, 64, shape, dtype=torch.uint8, generator=generator)


def _row_offsets_from_widths(row_widths: list[int]) -> torch.Tensor:
    offsets = [0]
    for width in row_widths:
        offsets.append(offsets[-1] + width)
    return torch.tensor(offsets, dtype=torch.int32)


def _make_trellis_inputs(
    out_features: int,
    in_features: int,
    *,
    block_size: int = 256,
    code_bits: float = 4.0,
    bytes_per_block: int | None = None,
    row_widths: list[int] | None = None,
    seed: int = 101,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    assert in_features % block_size == 0
    blocks_per_row = in_features // block_size
    generator = torch.Generator().manual_seed(seed)
    block_scales = _random_block_scales((out_features, blocks_per_row), generator)
    scale = (torch.rand(out_features, 1, generator=generator) * 0.002 + 0.0003) / max(
        1.0, (in_features / 256.0) ** 0.5
    )
    if row_widths is not None:
        assert len(row_widths) == out_features
        for width in row_widths:
            TrellisLayout.from_storage(block_size, width)
        offsets = _row_offsets_from_widths(row_widths)
        total_bytes = blocks_per_row * sum(row_widths)
    else:
        if bytes_per_block is None:
            bytes_per_block = TrellisLayout.from_code_bits(block_size, code_bits).bytes_per_block
        TrellisLayout.from_storage(block_size, bytes_per_block)
        offsets = torch.arange(out_features + 1, dtype=torch.int32) * bytes_per_block
        total_bytes = out_features * blocks_per_row * bytes_per_block
    bitstreams = torch.randint(0, 256, (total_bytes,), dtype=torch.uint8, generator=generator)
    return bitstreams, block_scales, scale, offsets


def _make_weight(
    out_features: int,
    in_features: int,
    *,
    block_size: int = 256,
    group_size: int = 256,
    dtype: torch.dtype = torch.bfloat16,
    device: str | torch.device = "cpu",
    code_bits: float = 4.0,
    bytes_per_block: int | None = None,
    row_widths: list[int] | None = None,
    seed: int = 101,
) -> ConvRotTrellisTensor:
    bitstreams, block_scales, scale, offsets = _make_trellis_inputs(
        out_features,
        in_features,
        block_size=block_size,
        code_bits=code_bits,
        bytes_per_block=bytes_per_block,
        row_widths=row_widths,
        seed=seed,
    )
    return ConvRotTrellisTensor.from_quantized(
        bitstreams.to(device),
        block_scales.to(device),
        scale.to(device),
        offsets.to(device),
        block_size=block_size,
        group_size=group_size,
        logical_dtype=dtype,
    )


def _variable_row_widths(
    out_features: int, block_size: int, *, max_bytes: int | None = None
) -> list[int]:
    step = max(4, block_size // 16)
    lo = max(4, block_size // 8)
    hi = (3 * block_size) // 4
    if max_bytes is not None:
        hi = max(lo, min(hi, (max_bytes // step) * step))
    near_lo = min(hi, lo + step)
    mid = (((lo + hi) // 2) // step) * step
    near_hi = max(lo, hi - step)
    choices = (lo, near_lo, mid, near_hi, hi)
    return [choices[idx % len(choices)] for idx in range(out_features)]


# ---------------------------------------------------------------------------
# Subclass, validation, views, meta/FakeTensor, and portable CPU contracts
# ---------------------------------------------------------------------------


def test_from_quantized_reuses_contiguous_storage_and_canonicalizes_strided() -> None:
    bitstreams, block_scales, scale, offsets = _make_trellis_inputs(8, 256, block_size=128)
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

    var_offsets = _row_offsets_from_widths(_variable_row_widths(8, 128))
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
@_nvidia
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
    rtol, atol = _tolerance(torch.bfloat16)
    torch.testing.assert_close(
        F.linear(x, direct_pre), F.linear(x, direct_pre.dequantize()), rtol=rtol, atol=atol
    )


def test_views_transpose_conversion_serialization_and_matmul_contracts() -> None:
    weight = _make_weight(
        7,
        256,
        block_size=128,
        group_size=64,
        dtype=torch.bfloat16,
        row_widths=_variable_row_widths(7, 128),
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
@_gpu
def test_gpu_matmul_and_addmm_contracts() -> None:
    weight = _make_weight(
        7,
        256,
        block_size=128,
        group_size=64,
        dtype=torch.bfloat16,
        device="cuda",
        row_widths=_variable_row_widths(7, 128),
    )
    x = torch.randn(3, 256, dtype=torch.bfloat16, device="cuda")
    bias = torch.randn(7, dtype=torch.float32, device="cuda")

    expected = F.linear(x, weight)
    assert torch.equal(x @ weight.t(), expected)
    assert torch.equal(torch.mm(x, weight.t()), expected)
    assert torch.equal(torch.addmm(bias, x, weight.t()), F.linear(x, weight, bias))


def test_unsupported_block1_operations_raise_not_implemented() -> None:
    weight = _make_weight(4, 256, block_size=256, group_size=64)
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
    bitstreams, block_scales, scale, offsets = _make_trellis_inputs(4, 256, block_size=128)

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
    row_widths = _variable_row_widths(6, 128) if variable_rows else None
    meta_weight = _make_weight(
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
        fake_w = _make_weight(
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
    row_widths = _variable_row_widths(out_features, block_size) if variable_rows else None
    weight = _make_weight(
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
    empty_w = _make_weight(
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
@_gpu
def test_gpu_autocast_and_aot_eager_compile() -> None:
    weight = _make_weight(6, 256, block_size=128, group_size=64, dtype=torch.float32, device="cuda")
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
@_gpu
def test_trellis_swiglu_ffn_compiles_with_trellis_linear_ops() -> None:
    device = "cuda"
    w_up = _make_weight(
        64, 128, block_size=128, group_size=64, dtype=torch.bfloat16, device=device, seed=141
    )
    w_gate = _make_weight(
        64, 128, block_size=128, group_size=64, dtype=torch.bfloat16, device=device, seed=142
    )
    w_down = _make_weight(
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


def _capture_compile_asts(
    target: GPUTarget,
    *,
    rows: int,
    out_features: int,
    input_features: int,
    block_size: int,
    input_dtype: torch.dtype,
    bias_dtype: torch.dtype | None = None,
    num_sms: int = 64,
    num_projs: int = 1,
) -> dict[str, ASTSource]:
    """Capture offline Triton/Gluon ASTSources produced by ``compile_trellis_kernels``."""

    def _capture_src(
        src: ASTSource,
        _target: GPUTarget,
        _options: dict[str, object],
    ) -> triton.compiler.CompiledKernel:
        return cast(triton.compiler.CompiledKernel, src)

    compiled = compile_trellis_kernels(
        target,
        rows=rows,
        out_features=out_features,
        input_features=input_features,
        block_size=block_size,
        input_dtype=input_dtype,
        bias_dtype=bias_dtype,
        num_sms=num_sms,
        num_projs=num_projs,
        compile_fn=_capture_src,
    )
    return {name: cast(ASTSource, src) for name, src in compiled.items()}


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


def test_rdna4_trellis_policy_contract() -> None:
    for arch in ("gfx1200", "gfx1201"):
        target = GPUTarget("hip", arch, 32)
        for block_size in (64, 128, 256):
            for out_features in (128, 1024, 2048, 4096, 14336):
                for in_features in (512, 1024, 2048, 4096):
                    for rows in range(1, 17):
                        kernels = _capture_compile_asts(
                            target,
                            rows=rows,
                            out_features=out_features,
                            input_features=in_features,
                            block_size=block_size,
                            input_dtype=torch.bfloat16,
                            num_sms=32,
                        )
                        has_gemv = "gemv" in kernels
                        has_wmma = "gemm" in kernels
                        assert has_gemv ^ has_wmma, (
                            f"{arch} bs={block_size} {out_features}x{in_features} M={rows}: "
                            f"keys={sorted(kernels)}"
                        )

    gfx1201 = GPUTarget("hip", "gfx1201", 32)
    # Deep-K bs=256 shapes stay on GEMV through M = 8 (including N >= K) and switch at M = 9.
    for out_f, in_f in ((4096, 4096), (14336, 4096), (5120, 2048), (151936, 2048)):
        k8 = _capture_compile_asts(
            gfx1201,
            rows=8,
            out_features=out_f,
            input_features=in_f,
            block_size=256,
            input_dtype=torch.bfloat16,
            num_sms=32,
        )
        k9 = _capture_compile_asts(
            gfx1201,
            rows=9,
            out_features=out_f,
            input_features=in_f,
            block_size=256,
            input_dtype=torch.bfloat16,
            num_sms=32,
        )
        assert "gemv" in k8
        assert "gemm" in k9

    # Shallow-K wide-N bs=256 (e.g. shared_dn 2048x512): fast_bpr2 at M=1, GEMV at M=4, WMMA at M=5.
    k1_shallow = _capture_compile_asts(
        gfx1201,
        rows=1,
        out_features=2048,
        input_features=512,
        block_size=256,
        input_dtype=torch.bfloat16,
        num_sms=32,
    )
    assert "gemv" in k1_shallow
    fast_bpr2_idx = (k1_shallow["gemv"].fn.arg_names.index("fast_bpr2"),)
    assert k1_shallow["gemv"].constants[fast_bpr2_idx] is True
    k4_shallow = _capture_compile_asts(
        gfx1201,
        rows=4,
        out_features=2048,
        input_features=512,
        block_size=256,
        input_dtype=torch.bfloat16,
        num_sms=32,
    )
    assert "gemv" in k4_shallow
    assert k4_shallow["gemv"].constants[fast_bpr2_idx] is False
    k5_shallow = _capture_compile_asts(
        gfx1201,
        rows=5,
        out_features=2048,
        input_features=512,
        block_size=256,
        input_dtype=torch.bfloat16,
        num_sms=32,
    )
    assert "gemm" in k5_shallow

    # Wide-N bs=128 hands off to WMMA at M = 5; wide-N bs=64 hands off at M = 2.
    assert "gemm" in _capture_compile_asts(
        gfx1201,
        rows=5,
        out_features=4096,
        input_features=14336,
        block_size=128,
        input_dtype=torch.bfloat16,
        num_sms=32,
    )
    assert "gemm" in _capture_compile_asts(
        gfx1201,
        rows=2,
        out_features=4096,
        input_features=4096,
        block_size=64,
        input_dtype=torch.bfloat16,
        num_sms=32,
    )

    # Validate AMD tuning invariants reject invalid WMMA/LDS tiles or missing catch-all.
    gfx_table = amd_tuning.ARCH_TUNINGS["gfx1201"]
    with pytest.raises(ValueError, match="catch-all"):
        amd_tuning.validate_tuning(
            replace(gfx_table, gemm=replace(gfx_table.gemm, rules=gfx_table.gemm.rules[:-1])),
            arch="gfx1201",
        )
    with pytest.raises(ValueError, match="gemv"):
        amd_tuning.validate_tuning(
            replace(gfx_table, gemv=replace(gfx_table.gemv, wave_grid_pad_offset=-1)),
            arch="gfx1201",
        )
    base_rule = gfx_table.gemm.rules[0]
    catchall_rule = gfx_table.gemm.rules[-1]
    for bad_rule in (
        # Illegal WMMA warp shape (16 warps only supports warps_m in {4, 8}).
        replace(base_rule, cfg=replace(base_rule.cfg, num_warps=16, warps_m=2, block_n=64)),
        # WMMA M-warp minimum: block_m < 16 * warps_m.
        replace(base_rule, cfg=replace(base_rule.cfg, block_m=16, warps_m=2, num_warps=4)),
        # Hard rows_per_thread >= 2 static_assert: block_n < 4 * num_warps.
        replace(
            base_rule, cfg=replace(base_rule.cfg, block_m=64, block_n=32, warps_m=4, num_warps=16)
        ),
        # Catch-all with block_k=64 and num_stages=2 violates k_chunks<=2 at block_size=256.
        replace(
            catchall_rule, cfg=replace(catchall_rule.cfg, block_m=128, block_n=128, num_stages=2)
        ),
        # RDNA4 64 KiB LDS overflow: 2 * (256 + 64) * 128 = 81,920 > 65,536.
        replace(
            base_rule,
            cfg=replace(
                base_rule.cfg,
                block_m=256,
                block_n=64,
                warps_m=8,
                num_warps=16,
                block_k=128,
                num_stages=2,
            ),
        ),
    ):
        bad_rules = (
            (*gfx_table.gemm.rules[:-1], bad_rule)
            if bad_rule.max_rows is None
            else (bad_rule, *gfx_table.gemm.rules[1:])
        )
        with pytest.raises(ValueError, match="AmdGemmTileRule"):
            amd_tuning.validate_tuning(
                replace(gfx_table, gemm=replace(gfx_table.gemm, rules=bad_rules)),
                arch="gfx1201",
            )

    # Validate AMD GEMV & fused-GEMV declarative table invariants.
    with pytest.raises(ValueError, match="catch-all"):
        amd_tuning.validate_tuning(
            replace(gfx_table, gemv=replace(gfx_table.gemv, rules=gfx_table.gemv.rules[:-1])),
            arch="gfx1201",
        )
    wave_catchall = gfx_table.gemv.rules[-1]
    for bad_gemv_rule in (
        amd_tuning.AmdGemvRule(
            block_size=128, max_rows=1, cfg=amd_tuning.AmdGemvSplitkConfig(warps_k=8)
        ),
        amd_tuning.AmdGemvRule(
            block_size=256, max_rows=8, cfg=amd_tuning.AmdGemvSplitkConfig(warps_k=8)
        ),
        amd_tuning.AmdGemvRule(
            block_size=256, max_rows=1, cfg=amd_tuning.AmdGemvSplitkConfig(warps_k=6)
        ),
        amd_tuning.AmdGemvRule(
            block_size=256, max_rows=None, cfg=amd_tuning.AmdGemvLdsConfig(num_warps=8)
        ),
        amd_tuning.AmdGemvRule(
            block_size=256,
            max_rows=2,
            cfg=amd_tuning.AmdGemvLdsConfig(num_warps=8, rows_per_warp=8),
        ),
        amd_tuning.AmdGemvRule(
            block_size=256, cfg=amd_tuning.AmdGemvWaveConfig(unroll_k=8, max_split_k=1)
        ),
    ):
        with pytest.raises(ValueError, match="AmdGemv"):
            amd_tuning.validate_tuning(
                replace(
                    gfx_table,
                    gemv=replace(gfx_table.gemv, rules=(bad_gemv_rule, wave_catchall)),
                ),
                arch="gfx1201",
            )
    # Fused rotquant GEMV: enforce 2-pass ABI limit (K=4096 M=4 requires 32 warps) and K catch-alls.
    with pytest.raises(ValueError, match="2-pass ABI"):
        amd_tuning.validate_tuning(
            replace(
                gfx_table,
                gemv_fused=replace(
                    gfx_table.gemv_fused,
                    rules=(
                        amd_tuning.AmdGemvFusedRule(
                            in_features=4096,
                            max_rows=4,
                            cfg=amd_tuning.AmdGemvFusedConfig(num_warps=16, rows_per_warp=2),
                        ),
                        *gfx_table.gemv_fused.rules,
                    ),
                ),
            ),
            arch="gfx1201",
        )
    with pytest.raises(ValueError, match="missing catch-all"):
        amd_tuning.validate_tuning(
            replace(
                gfx_table,
                gemv_fused=replace(
                    gfx_table.gemv_fused,
                    rules=tuple(r for r in gfx_table.gemv_fused.rules if r.in_features != 4096),
                ),
            ),
            arch="gfx1201",
        )

    # AMD 1-shot plan_prepared resolves wave-cliff-padded grid_n for GEMV directly.
    amd_plan = amd_backend.BACKEND.plan_prepared(
        LinearPlanInputs(
            target=AcceleratorTarget("hip", "gfx1201"),
            rows=1,
            out_features=2048,
            in_features=512,
            block_size=256,
            num_sms=32,
        )
    )
    assert amd_plan.kernel is not None
    assert amd_plan.kernel.name == "gemv"
    amd_cfg: Any = amd_plan.kernel.config
    assert type(amd_cfg).__name__ == "AmdGemvLaunch"
    assert amd_cfg.grid_n == 2304
    pinned_amd = amd_backend.make_backend(amd_tuning.ARCH_TUNINGS["gfx1200"]).plan_prepared(
        LinearPlanInputs(
            target=AcceleratorTarget("hip", "gfx1201"),
            rows=1,
            out_features=2048,
            in_features=4096,
            block_size=256,
            num_sms=32,
        )
    )
    assert pinned_amd.kernel is not None
    assert type(pinned_amd.kernel.config).__name__ == "AmdGemvLdsLaunch"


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


def _plan_nvidia_gemv(
    accel: AcceleratorTarget,
    num_sms: int,
    rows: int,
    *,
    out_features: int,
    in_features: int,
    block_size: int,
    stream_bytes: int | None = None,
    has_bias: bool = False,
) -> Any:
    plan = nvidia_backend.BACKEND.plan_prepared(
        LinearPlanInputs(
            target=accel,
            rows=rows,
            out_features=out_features,
            in_features=in_features,
            block_size=block_size,
            num_sms=num_sms,
            stream_bytes=stream_bytes,
            min_stream_bytes=stream_bytes,
            has_bias=has_bias,
        )
    )
    if plan.kernel is None or plan.kernel.name != "gemv":
        return None
    assert type(plan.kernel.config).__name__ == "NvidiaGemvLaunch"
    return plan.kernel.config


def _plan_nvidia_gemm(
    accel: AcceleratorTarget,
    num_sms: int,
    rows: int,
    *,
    out_features: int,
    in_features: int,
    block_size: int,
    stream_bytes: int | None = None,
) -> Any:
    plan = nvidia_backend.BACKEND.plan_prepared(
        LinearPlanInputs(
            target=accel,
            rows=rows,
            out_features=out_features,
            in_features=in_features,
            block_size=block_size,
            num_sms=num_sms,
            stream_bytes=stream_bytes,
            min_stream_bytes=stream_bytes,
        )
    )
    if plan.kernel is None or plan.kernel.name != "gemm":
        return None
    assert type(plan.kernel.config).__name__ == "NvidiaGemmLaunch"
    return plan.kernel.config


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
    plan_fn = _plan_nvidia_gemm if gemm else _plan_nvidia_gemv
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
    assert ("int8_splitk_reduce_kernel" in launched) is planned_sk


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
                    sched = _plan_nvidia_gemv(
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
            (170, 64, 65536, 16, True),
            (80, 4096, 4096, 1, False),
        ):
            sched_k = _plan_nvidia_gemv(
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
                _plan_nvidia_gemv(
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
                    sched = _plan_nvidia_gemm(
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
                _plan_nvidia_gemm(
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
            _plan_nvidia_gemv(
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
            _plan_nvidia_gemm(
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

    biased_cfg = _plan_nvidia_gemv(
        sm120, 170, 1, out_features=4096, in_features=4096, block_size=128, has_bias=True
    )
    assert biased_cfg is not None
    assert biased_cfg.maxnreg is None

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
    dst = _make_weight(
        7,
        256,
        block_size=128,
        group_size=64,
        dtype=torch.bfloat16,
        bytes_per_block=72,
        seed=151,
    )
    src_fp16 = _make_weight(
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
    dst_var = _make_weight(7, 256, block_size=128, group_size=64, row_widths=widths_dst, seed=153)
    src_var = _make_weight(7, 256, block_size=128, group_size=64, row_widths=widths_src, seed=154)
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
            _make_weight(7, 256, block_size=128, group_size=16, bytes_per_block=72),
            NotImplementedError,
        ),
        (
            _make_weight(7, 256, block_size=64, group_size=64, bytes_per_block=36),
            NotImplementedError,
        ),
        (src_fp16.t(), NotImplementedError),
        (_make_weight(7, 256, block_size=128, group_size=64, bytes_per_block=56), ValueError),
    ):
        with pytest.raises(err):
            dst.copy_(bad_src)

    with pytest.raises(ValueError, match="storage tensor"):
        dst_var.copy_(
            _make_weight(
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


# ---------------------------------------------------------------------------
# Offline multi-target compile and register-spill checks
# ---------------------------------------------------------------------------


def _compile_and_assert_zero_spills(
    target: GPUTarget,
    *,
    rows: int,
    out_features: int,
    input_features: int,
    block_size: int,
    input_dtype: torch.dtype,
    bias_dtype: torch.dtype | None = None,
    num_sms: int = 64,
    num_projs: int = 1,
) -> dict[str, triton.compiler.CompiledKernel]:
    spills_by_hash, compile_fn = capture_cuda_spill_stores()
    kernels = compile_trellis_kernels(
        target,
        rows=rows,
        out_features=out_features,
        input_features=input_features,
        block_size=block_size,
        input_dtype=input_dtype,
        bias_dtype=bias_dtype,
        num_sms=num_sms,
        num_projs=num_projs,
        compile_fn=compile_fn,
    )
    assert kernels
    for name, compiled in kernels.items():
        asm = compiled.asm
        if target.backend == "hip":
            hsaco = asm["hsaco"]
            amdgcn = asm["amdgcn"]
            assert hsaco
            match = re.search(r"\.vgpr_spill_count:\s*(\d+)", amdgcn)
            assert match is not None, f"missing .vgpr_spill_count in {target.arch} {name}"
            assert int(match.group(1)) == 0, f"{target.arch} {name} spilled {match.group(1)} VGPRs"
            priv = re.search(r"\.private_segment_fixed_size:\s*(\d+)", amdgcn)
            assert priv is not None, f"missing .private_segment_fixed_size in {target.arch} {name}"
            assert int(priv.group(1)) == 0, f"{target.arch} {name} used private memory"
            if name == "decode":
                is_rdna4 = target.arch in ("gfx1200", "gfx1201")
                assert ("v_dot4_i32_i8" in amdgcn) == is_rdna4
                assert "v_mul_u32_u24" in amdgcn
        else:
            assert asm["ptx"]
            spills = spills_by_hash[compiled.hash]
            assert spills == 0, f"sm{target.arch} {name} spilled {spills} bytes"
    return kernels


@pytest.mark.parametrize("target", _PRIMARY_ISA_TARGETS)
@pytest.mark.parametrize(
    (
        "rows",
        "out_features",
        "input_features",
        "block_size",
        "input_dtype",
        "bias_dtype",
    ),
    [
        (1, 4096, 4096, 256, torch.bfloat16, None),
        (4, 4096, 2688, 128, torch.bfloat16, torch.bfloat16),
        (8, 4096, 4096, 256, torch.float16, torch.float16),
        (1, 64, 65536, 256, torch.bfloat16, None),
    ],
    ids=["m1-bs256", "m4-bs128", "m8-fp16-bias", "m1-splitk-nobias"],
)
def test_trellis_w8a8_compiles_without_spills_primary_targets(
    target: GPUTarget,
    rows: int,
    out_features: int,
    input_features: int,
    block_size: int,
    input_dtype: torch.dtype,
    bias_dtype: torch.dtype | None,
) -> None:
    _compile_and_assert_zero_spills(
        target,
        rows=rows,
        out_features=out_features,
        input_features=input_features,
        block_size=block_size,
        input_dtype=input_dtype,
        bias_dtype=bias_dtype,
        num_sms=64,
    )


@pytest.mark.parametrize("target", _SECONDARY_ISA_TARGETS)
def test_trellis_w8a8_compiles_without_spills_secondary_targets(target: GPUTarget) -> None:
    _compile_and_assert_zero_spills(
        target,
        rows=8,
        out_features=64,
        input_features=65536,
        block_size=128,
        input_dtype=torch.bfloat16,
        bias_dtype=torch.bfloat16,
        num_sms=64,
    )


def test_trellis_sm89_gemm_compiles_without_spills() -> None:
    kernels = _compile_and_assert_zero_spills(
        GPUTarget("cuda", 89, 32),
        rows=17,
        out_features=64,
        input_features=256,
        block_size=256,
        input_dtype=torch.bfloat16,
        bias_dtype=torch.bfloat16,
        num_sms=58,
    )
    assert "gemm" in kernels


@pytest.mark.parametrize("target", [*_PRIMARY_ISA_TARGETS, *_SECONDARY_ISA_TARGETS])
@pytest.mark.parametrize(
    ("rows", "out_features", "block_size", "num_projs", "bias_dtype"),
    [
        (1, 4096, 128, 4, None),
        (4, 4096, 128, 3, torch.bfloat16),
        (8, 4096, 256, 2, torch.float32),
    ],
    ids=["m1-bs128-p4-nobias", "m4-bs128-p3-bias", "m8-bs256-p2-fp32bias"],
)
def test_trellis_multi_gemv_compiles_without_spills(
    target: GPUTarget,
    rows: int,
    out_features: int,
    block_size: int,
    num_projs: int,
    bias_dtype: torch.dtype | None,
) -> None:
    kernels = _compile_and_assert_zero_spills(
        target,
        rows=rows,
        out_features=out_features,
        input_features=2048,
        block_size=block_size,
        input_dtype=torch.bfloat16,
        bias_dtype=bias_dtype,
        num_sms=64,
        num_projs=num_projs,
    )
    expected_key = "gemv_multi"
    assert expected_key in kernels
    if target.backend == "cuda":
        assert ("griddepcontrol.wait" in kernels[expected_key].asm["ptx"]) is (
            int(target.arch) >= 100
        )


@pytest.mark.parametrize(
    (
        "rows",
        "out_features",
        "input_features",
        "block_size",
        "expected_key",
    ),
    [
        (1, 14336, 4096, 256, "gemv"),
        (1, 512, 4096, 256, "gemv"),
        (1, 1024, 4096, 256, "gemv"),
        (2, 4096, 4096, 256, "gemv"),
        (1, 4096, 4096, 256, "gemv"),
        (4, 4096, 2688, 128, "gemv"),
        (8, 4096, 14336, 256, "gemv"),
        (8, 64, 65536, 256, "gemv"),
        (1, 4096, 4096, 128, "gemv"),
        (4, 1024, 512, 64, "gemv"),
        (17, 64, 256, 128, "gemm"),
        (1, 77, 512, 256, "gemv"),
        (1, 256, 256, 16, "decode"),
        (1, 64, 512, 32, "decode"),
    ],
    ids=[
        "m1-14336x4096-u2",
        "m1-512x4096-no-splitk",
        "m1-1024x4096-w8a8-splitk",
        "m2-4096x4096-u2-splitk",
        "m1-4096x4096-splitk",
        "m4-2688-bs128",
        "m8-4096x14336-splitk",
        "m8-64x65536-splitk",
        "m1-bs128-splitk",
        "m4-bs64",
        "m17-gluon-w8a8",
        "m1-odd-n",
        "m1-bs16-decode",
        "m1-bs32-decode",
    ],
)
def test_trellis_sm120_regimes_compile_without_spills(
    rows: int,
    out_features: int,
    input_features: int,
    block_size: int,
    expected_key: str,
) -> None:
    kernels = _compile_and_assert_zero_spills(
        GPUTarget("cuda", 120, 32),
        rows=rows,
        out_features=out_features,
        input_features=input_features,
        block_size=block_size,
        input_dtype=torch.bfloat16,
        bias_dtype=torch.bfloat16,
        num_sms=170,
    )
    assert expected_key in kernels
    ptx = kernels[expected_key].asm["ptx"]
    assert "dp4a.s32.s32" in ptx
    assert "dp4a.s32.u32" not in ptx


@pytest.mark.skipif(sys.platform != "linux", reason="HIP compiler is Linux-only")
@pytest.mark.parametrize(
    (
        "rows",
        "out_features",
        "input_features",
        "block_size",
        "expected_key",
    ),
    [
        (1, 14336, 4096, 256, "gemv"),
        (2, 4096, 4096, 256, "gemv"),
        (4, 4096, 2688, 128, "gemv"),
        (8, 4096, 4096, 256, "gemv"),
        (8, 14336, 4096, 256, "gemv"),
        (8, 4096, 14336, 256, "gemv"),
        (8, 64, 65536, 128, "gemv"),
        (4, 77, 512, 32, "gemv"),
        (16, 77, 128, 32, "decode"),
    ],
    ids=[
        "m1-14336x4096",
        "m2-4096x4096-bn2",
        "m4-2688-bs128",
        "m8-4096x4096-bs256",
        "m8-14336x4096-bs256",
        "m8-4096x14336-bn2",
        "m8-64x65536-bs128-splitk",
        "m4-odd-n-bs32",
        "m16-odd-n-bs32-decode",
    ],
)
def test_trellis_rdna4_regimes_compile_without_spills(
    rows: int,
    out_features: int,
    input_features: int,
    block_size: int,
    expected_key: str,
) -> None:
    kernels = _compile_and_assert_zero_spills(
        GPUTarget("hip", "gfx1201", 32),
        rows=rows,
        out_features=out_features,
        input_features=input_features,
        block_size=block_size,
        input_dtype=torch.bfloat16,
        bias_dtype=torch.bfloat16,
        num_sms=32,
    )
    assert expected_key in kernels
    amdgcn = kernels[expected_key].asm["amdgcn"]
    assert "v_dot4_i32_i8" in amdgcn
    assert "v_dot4_u32_u8" not in amdgcn
    assert "v_mul_u32_u24" in amdgcn
    lds = re.search(r"\.group_segment_fixed_size:\s*(\d+)", amdgcn)
    assert lds is not None
    assert int(lds.group(1)) == 0


@pytest.mark.skipif(sys.platform != "linux", reason="HIP compiler is Linux-only")
@pytest.mark.parametrize("arch", ["gfx1200", "gfx1201"])
@pytest.mark.parametrize(
    ("rows", "block_size", "input_dtype", "bias_dtype"),
    [
        (9, 64, torch.bfloat16, None),
        (16, 128, torch.float16, torch.float16),
        (16, 256, torch.bfloat16, None),
        (24, 64, torch.float32, torch.float32),
        (32, 256, torch.bfloat16, torch.float32),
        (32, 256, torch.float16, torch.float16),
        (48, 256, torch.float16, None),
        (64, 128, torch.bfloat16, torch.bfloat16),
        (128, 256, torch.bfloat16, torch.bfloat16),
        (256, 64, torch.bfloat16, torch.bfloat16),
        (256, 128, torch.float16, None),
        (256, 256, torch.bfloat16, None),
        (384, 256, torch.bfloat16, torch.bfloat16),
        (384, 64, torch.float16, None),
        (512, 128, torch.bfloat16, torch.bfloat16),
        (512, 256, torch.bfloat16, torch.bfloat16),
        (512, 64, torch.float16, None),
    ],
    ids=[
        "m9-bs64-bf16-nobias",
        "m16-bs128-fp16",
        "m16-bs256-bf16-nobias",
        "m24-bs64-fp32",
        "m32-bs256-bf16-fp32bias",
        "m32-bs256-fp16",
        "m48-bs256-fp16-nobias",
        "m64-bs128-bf16",
        "m128-bs256-bf16",
        "m256-bs64-bf16",
        "m256-bs128-fp16-nobias",
        "m256-bs256-bf16-nobias",
        "m384-bs256-bf16",
        "m384-bs64-fp16-nobias",
        "m512-bs128-bf16",
        "m512-bs256-bf16",
        "m512-bs64-fp16-nobias",
    ],
)
def test_trellis_rdna4_gluon_w8a8_compiles_without_spills(
    arch: str,
    rows: int,
    block_size: int,
    input_dtype: torch.dtype,
    bias_dtype: torch.dtype | None,
) -> None:
    kernels = _compile_and_assert_zero_spills(
        GPUTarget("hip", arch, 32),
        rows=rows,
        out_features=128,
        input_features=block_size * 4,
        block_size=block_size,
        input_dtype=input_dtype,
        bias_dtype=bias_dtype,
        num_sms=32,
    )
    assert "gemm" in kernels
    amdgcn = kernels["gemm"].asm["amdgcn"]
    sgpr_spill = re.search(r"\.sgpr_spill_count:\s*(\d+)", amdgcn)
    assert sgpr_spill is not None, f"missing .sgpr_spill_count in {arch} gemm"
    assert int(sgpr_spill.group(1)) == 0, f"{arch} gemm spilled {sgpr_spill.group(1)} SGPRs"
    assert "v_wmma_i32_16x16x16_iu8" in amdgcn
    assert "v_mul_u32_u24" in amdgcn
    assert "v_dot4_i32_i8" in amdgcn
    assert "v_dot4_u32_u8" not in amdgcn
    assert "v_perm_b32" in amdgcn
    assert "v_alignbit_b32" in amdgcn
    assert "v_rndne_f32" not in amdgcn
    if rocm_fences_only_lds():
        assert "global_inv" not in amdgcn


@pytest.mark.skipif(sys.platform != "linux", reason="HIP compiler is Linux-only")
@pytest.mark.parametrize("arch", ["gfx1200", "gfx1201"])
@pytest.mark.parametrize(
    (
        "rows",
        "out_features",
        "input_features",
        "block_size",
        "input_dtype",
        "bias_dtype",
        "expect_gluon_splitk",
    ),
    [
        (8, 2048, 512, 256, torch.bfloat16, torch.bfloat16, False),
        (8, 4096, 4096, 128, torch.bfloat16, torch.bfloat16, False),
        (16, 2048, 14336, 256, torch.bfloat16, torch.bfloat16, True),
        (16, 2048, 14336, 256, torch.float16, None, True),
        (32, 2048, 14336, 128, torch.bfloat16, torch.bfloat16, True),
        (32, 2048, 14336, 256, torch.float32, torch.float32, True),
        (256, 8192, 4096, 256, torch.bfloat16, torch.bfloat16, False),
        (384, 4096, 4096, 256, torch.bfloat16, torch.bfloat16, False),
        (512, 2048, 4096, 256, torch.bfloat16, torch.bfloat16, False),
        (512, 8192, 4096, 256, torch.bfloat16, torch.bfloat16, False),
    ],
    ids=[
        "m8-shallow-k-bs256-bf16",
        "m8-wide-n-bs128-bf16",
        "m16-splitk-bk256-bf16",
        "m16-splitk-bk256-fp16-nobias",
        "m32-splitk-nw8-bk128-bf16",
        "m32-splitk-bk256-fp32",
        "m256-highcta-bf16",
        "m384-highcta-bf16",
        "m512-smalln-bf16",
        "m512-highcta-bf16",
    ],
)
def test_trellis_rdna4_gluon_w8a8_splitk_and_highcta_compile_without_spills(
    arch: str,
    rows: int,
    out_features: int,
    input_features: int,
    block_size: int,
    input_dtype: torch.dtype,
    bias_dtype: torch.dtype | None,
    expect_gluon_splitk: bool,
) -> None:
    kernels = _compile_and_assert_zero_spills(
        GPUTarget("hip", arch, 32),
        rows=rows,
        out_features=out_features,
        input_features=input_features,
        block_size=block_size,
        input_dtype=input_dtype,
        bias_dtype=bias_dtype,
        num_sms=32,
    )
    assert "gemm" in kernels
    assert ("gemm_reduce" in kernels) is expect_gluon_splitk
    for key in ("gemm", "gemm_reduce"):
        if key not in kernels:
            continue
        amdgcn = kernels[key].asm["amdgcn"]
        sgpr_spill = re.search(r"\.sgpr_spill_count:\s*(\d+)", amdgcn)
        assert sgpr_spill is not None, f"missing .sgpr_spill_count in {arch} {key}"
        assert int(sgpr_spill.group(1)) == 0, f"{arch} {key} spilled {sgpr_spill.group(1)} SGPRs"
    gluon_asm = kernels["gemm"].asm["amdgcn"]
    for instr in (
        "v_wmma_i32_16x16x16_iu8",
        "v_mul_u32_u24",
        "v_dot4_i32_i8",
        "v_alignbit_b32",
    ):
        assert instr in gluon_asm
    assert "v_dot4_u32_u8" not in gluon_asm
    assert "v_rndne_f32" not in gluon_asm
    if rocm_fences_only_lds():
        assert "global_inv" not in gluon_asm


@pytest.mark.parametrize(
    ("target", "rows", "block_size"),
    [
        pytest.param(
            GPUTarget("hip", "gfx1201", 32),
            4,
            256,
            marks=pytest.mark.skipif(sys.platform != "linux", reason="HIP compiler is Linux-only"),
            id="rdna4-m4",
        ),
        pytest.param(
            GPUTarget("hip", "gfx1201", 32),
            513,
            256,
            marks=pytest.mark.skipif(sys.platform != "linux", reason="HIP compiler is Linux-only"),
            id="rdna4-m513",
        ),
        pytest.param(
            GPUTarget("hip", "gfx1201", 32),
            16,
            32,
            marks=pytest.mark.skipif(sys.platform != "linux", reason="HIP compiler is Linux-only"),
            id="rdna4-bs32",
        ),
        pytest.param(GPUTarget("cuda", 120, 32), 8, 256, id="sm120-m8"),
        pytest.param(GPUTarget("cuda", 120, 32), 257, 256, id="sm120-m257"),
        pytest.param(GPUTarget("cuda", 120, 32), 16, 32, id="sm120-bs32"),
        pytest.param(GPUTarget("cuda", 120, 32), 257, 64, id="sm120-m257-bs64"),
        pytest.param(GPUTarget("cuda", 120, 32), 257, 128, id="sm120-m257-bs128"),
    ],
)
def test_trellis_gluon_w8a8_excludes_ineligible_configs(
    target: GPUTarget,
    rows: int,
    block_size: int,
) -> None:
    kernels = compile_trellis_kernels(
        target,
        rows=rows,
        out_features=128,
        input_features=block_size * 4,
        block_size=block_size,
        input_dtype=torch.bfloat16,
        bias_dtype=torch.bfloat16,
        num_sms=170 if target.backend == "cuda" else 64,
    )
    assert "gemm" not in kernels
    assert "gemm_reduce" not in kernels


@pytest.mark.parametrize(
    "spec",
    [
        pytest.param(
            (120, 9, 4096, 4096, 256, torch.bfloat16, None, True),
            id="sm120-m9-bs256-splitk",
        ),
        pytest.param(
            (120, 16, 128, 256, 64, torch.float16, torch.float16, False),
            id="sm120-m16-bs64-unsplit-fp16",
        ),
        pytest.param(
            (120, 32, 4096, 14336, 256, torch.bfloat16, torch.float32, True),
            id="sm120-m32-bs256-splitk-fp32bias",
        ),
        pytest.param(
            (120, 24, 128, 384, 128, torch.float32, torch.float32, False),
            id="sm120-m24-bs128-unsplit-fp32",
        ),
        pytest.param(
            (120, 48, 256, 768, 64, torch.float16, None, False),
            id="sm120-m48-bs64-unsplit-fp16",
        ),
        pytest.param(
            (120, 64, 5120, 14336, 256, torch.bfloat16, torch.bfloat16, True),
            id="sm120-m64-bs256-splitk",
        ),
        pytest.param(
            (120, 96, 4096, 14336, 256, torch.bfloat16, torch.float32, True),
            id="sm120-m96-bs256-splitk",
        ),
        pytest.param(
            (120, 128, 14336, 4096, 128, torch.float16, None, False),
            id="sm120-m128-bs128-unsplit",
        ),
        pytest.param(
            (120, 256, 14336, 4096, 64, torch.bfloat16, None, False),
            id="sm120-m256-bs64-unsplit",
        ),
        pytest.param(
            (120, 256, 14336, 4096, 128, torch.float16, None, False),
            id="sm120-m256-bs128-unsplit",
        ),
        pytest.param(
            (120, 256, 14336, 4096, 256, torch.float16, None, False),
            id="sm120-m256-bs256-unsplit",
        ),
        # SM80/SM86/SM89/SM121 canaries covering Split-K and unsplit codegen.
        pytest.param(
            (80, 64, 5120, 14336, 256, torch.bfloat16, torch.bfloat16, True),
            id="sm80-m64-bs256-splitk-canary",
        ),
        pytest.param(
            (80, 256, 14336, 4096, 256, torch.bfloat16, torch.bfloat16, False),
            id="sm80-m256-bs256-unsplit-canary",
        ),
        pytest.param(
            (86, 64, 5120, 14336, 256, torch.bfloat16, torch.bfloat16, True),
            id="sm86-m64-bs256-splitk-canary",
        ),
        pytest.param(
            (89, 128, 14336, 4096, 128, torch.bfloat16, None, True),
            id="sm89-m128-bs128-splitk-canary",
        ),
        pytest.param(
            (121, 64, 5120, 14336, 256, torch.bfloat16, torch.bfloat16, True),
            id="sm121-m64-bs256-splitk-canary",
        ),
        pytest.param(
            (121, 128, 14336, 4096, 128, torch.bfloat16, None, False),
            id="sm121-m128-bs128-unsplit-canary",
        ),
    ],
)
def test_trellis_sm12x_gluon_w8a8_compiles_without_spills(
    spec: tuple[int, int, int, int, int, torch.dtype, torch.dtype | None, bool],
) -> None:
    (
        arch,
        rows,
        out_features,
        input_features,
        block_size,
        input_dtype,
        bias_dtype,
        expect_gluon_splitk,
    ) = spec
    kernels = _compile_and_assert_zero_spills(
        GPUTarget("cuda", arch, 32),
        rows=rows,
        out_features=out_features,
        input_features=input_features,
        block_size=block_size,
        input_dtype=input_dtype,
        bias_dtype=bias_dtype,
        num_sms=170,
    )
    assert "gemm" in kernels
    assert ("gemm_reduce" in kernels) is expect_gluon_splitk
    ptx = kernels["gemm"].asm["ptx"]
    assert "mma.sync.aligned" in ptx
    assert "shfl.sync.idx.b32" in ptx
    assert "dp4a.s32.s32" in ptx
    assert "dp4a.s32.u32" not in ptx
    assert "prmt.b32" in ptx
    assert "cvt.rni.s32.f32" not in ptx
    assert "shf.r.wrap.b32" in ptx
    assert "cp.async" in ptx


@pytest.mark.parametrize(
    "spec",
    [
        pytest.param(
            (120, 1, 512, 256, 64, torch.bfloat16, None, False, 2),
            id="sm120-m1-bs64-warps_k2-nobias",
        ),
        pytest.param(
            (120, 2, 14336, 4096, 64, torch.float16, torch.bfloat16, False, 1),
            id="sm120-m2-bs64-fp16",
        ),
        pytest.param(
            (120, 4, 1024, 16384, 64, torch.bfloat16, torch.float32, False, 4),
            id="sm120-m4-bs64-warps_k4-fp32bias",
        ),
        pytest.param(
            (120, 8, 1024, 4096, 64, torch.float32, torch.float32, False, 2),
            id="sm120-m8-bs64-fp32-warps_k2",
        ),
        pytest.param(
            (120, 1, 14336, 4096, 128, torch.bfloat16, torch.bfloat16, False, 1),
            id="sm120-m1-bs128-unsplit-bf16",
        ),
        pytest.param(
            (120, 3, 1024, 4096, 128, torch.float16, torch.float16, False, 4),
            id="sm120-m3-bs128-warps_k4-fp16",
        ),
        pytest.param(
            (120, 5, 77, 1024, 128, torch.bfloat16, None, False, 4),
            id="sm120-m5-bs128-oddn-warps_k4",
        ),
        pytest.param(
            (120, 1, 14336, 4096, 256, torch.bfloat16, None, False, 1),
            id="sm120-m1-bs256-unsplit-nobias",
        ),
        pytest.param(
            (120, 1, 14336, 4096, 256, torch.bfloat16, torch.bfloat16, False, 1),
            id="sm120-m1-bs256-unsplit-bias",
        ),
        pytest.param(
            (120, 1, 2048, 4096, 256, torch.bfloat16, None, False, 2),
            id="sm120-m1-bs256-warps_k2-outproj",
        ),
        pytest.param(
            (120, 1, 4096, 4096, 256, torch.bfloat16, None, False, 1),
            id="sm120-m1-bs256-warps_n2-medn",
        ),
        pytest.param(
            (120, 1, 14336, 4096, 256, torch.bfloat16, None, False, 1),
            id="sm120-m1-bs256-1w4-shallowk",
        ),
        pytest.param(
            (120, 1, 14336, 8192, 256, torch.bfloat16, None, False, 1),
            id="sm120-m1-bs256-warps_n2-rpw2-wide",
        ),
        pytest.param(
            (120, 4, 14336, 4096, 256, torch.bfloat16, None, False, 1),
            id="sm120-m4-bs256-warps_n2-rpw2-wide",
        ),
        pytest.param(
            (120, 1, 256, 8192, 256, torch.bfloat16, None, False, 8),
            id="sm120-m1-bs256-warps_k8-tinyn",
        ),
        pytest.param(
            (120, 1, 64, 16384, 256, torch.bfloat16, None, False, 16),
            id="sm120-m1-bs256-warps_k16-tinyn",
        ),
        pytest.param(
            (120, 1, 256, 7168, 256, torch.bfloat16, None, False, 4),
            id="sm120-m1-bs256-warps_k4-nonpow2k",
        ),
        pytest.param(
            (120, 1, 64, 65536, 256, torch.bfloat16, None, True, 16),
            id="sm120-m1-bs256-warps_k16-splitk",
        ),
        pytest.param(
            (120, 2, 1024, 8192, 256, torch.float16, torch.float16, False, 4),
            id="sm120-m2-bs256-warps_k4-fp16",
        ),
        pytest.param(
            (120, 4, 1024, 8192, 256, torch.float32, torch.float32, False, 4),
            id="sm120-m4-bs256-warps_k4-fp32",
        ),
        pytest.param(
            (120, 8, 1024, 8192, 256, torch.bfloat16, torch.float32, False, 2),
            id="sm120-m8-bs256-warps_k2",
        ),
        pytest.param(
            (120, 8, 77, 512, 256, torch.bfloat16, torch.bfloat16, False, 1),
            id="sm120-m8-bs256-oddn-bf16",
        ),
        # SM80/SM86/SM89/SM121 canaries covering zero-spill warps_k, warps_n=2, and Split-K GEMV.
        pytest.param(
            (80, 1, 256, 8192, 256, torch.bfloat16, torch.bfloat16, False, 8),
            id="sm80-m1-bs256-warps_k8-canary",
        ),
        pytest.param(
            (80, 4, 64, 65536, 256, torch.bfloat16, torch.bfloat16, True, 16),
            id="sm80-m4-bs256-warps_k16-splitk-canary",
        ),
        pytest.param(
            (86, 1, 14336, 4096, 256, torch.bfloat16, torch.bfloat16, False, 1),
            id="sm86-m1-bs256-unsplit-canary",
        ),
        pytest.param(
            (86, 8, 256, 8192, 256, torch.bfloat16, None, False, 4),
            id="sm86-m8-bs256-warps_k4-canary",
        ),
        pytest.param(
            (89, 8, 1024, 4096, 128, torch.bfloat16, torch.bfloat16, False, 2),
            id="sm89-m8-bs128-warps_k2-canary",
        ),
        pytest.param(
            (121, 1, 256, 8192, 256, torch.bfloat16, torch.bfloat16, False, 8),
            id="sm121-m1-bs256-warps_k8-canary",
        ),
        pytest.param(
            (121, 1, 4096, 4096, 256, torch.bfloat16, torch.bfloat16, False, 1),
            id="sm121-m1-bs256-warps_n2-canary",
        ),
        pytest.param(
            (121, 4, 1024, 4096, 128, torch.bfloat16, torch.bfloat16, False, 4),
            id="sm121-m4-bs128-warps_k4-canary",
        ),
        pytest.param(
            (121, 8, 1024, 8192, 256, torch.float16, torch.float32, False, 2),
            id="sm121-m8-bs256-warps_k2-canary",
        ),
    ],
)
def test_trellis_sm12x_w8a8_gemv_compiles_without_spills(
    spec: tuple[int, int, int, int, int, torch.dtype, torch.dtype | None, bool, int],
) -> None:
    (
        arch,
        rows,
        out_features,
        input_features,
        block_size,
        input_dtype,
        bias_dtype,
        expect_splitk_canary,
        expect_warps_k_canary,
    ) = spec
    planned = _plan_nvidia_gemv(
        AcceleratorTarget("cuda", f"sm{arch}"),
        170,
        rows,
        out_features=out_features,
        in_features=input_features,
        block_size=block_size,
        has_bias=bias_dtype is not None,
    )
    assert planned is not None
    if expect_splitk_canary:
        assert planned.split_k > 1
    if expect_warps_k_canary == 1 and out_features >= 12288:
        assert planned.warps_k == 1
    elif expect_warps_k_canary >= 8:
        assert planned.warps_k >= 8

    kernels = _compile_and_assert_zero_spills(
        GPUTarget("cuda", arch, 32),
        rows=rows,
        out_features=out_features,
        input_features=input_features,
        block_size=block_size,
        input_dtype=input_dtype,
        bias_dtype=bias_dtype,
        num_sms=170,
    )
    assert "gemv" in kernels
    assert "gemv_fp16" not in kernels
    assert ("gemv_reduce" in kernels) is (planned.split_k > 1)
    ptx = kernels["gemv"].asm["ptx"]
    if planned.warps_k == 1:
        assert kernels["gemv"].metadata.shared == 0
        assert ".shared" not in ptx
        assert "bar.sync" not in ptx
    else:
        assert kernels["gemv"].metadata.shared == 4 * planned.warps_k * planned.rows_per_warp
        assert "bar.sync" in ptx
    assert "shfl.sync.idx.b32" in ptx
    assert "dp4a.s32.s32" in ptx
    assert "dp4a.s32.u32" not in ptx
    assert "prmt.b32" in ptx
    assert "cvt.rni.s32.f32" not in ptx
    assert "shf.r.wrap.b32" in ptx
    assert ("griddepcontrol.wait" in ptx) is (arch >= 100)
    if block_size == 256:
        assert "ld.global.cs.v2.u32" in ptx
        assert "ld.global.cs.u32" not in ptx


@pytest.mark.skipif(sys.platform != "linux", reason="HIP compiler is Linux-only")
@pytest.mark.parametrize("arch", ["gfx1200", "gfx1201"])
@pytest.mark.parametrize(
    (
        "rows",
        "out_features",
        "input_features",
        "block_size",
        "input_dtype",
        "bias_dtype",
        "expect_splitk",
    ),
    [
        (1, 512, 512, 256, torch.bfloat16, torch.bfloat16, False),
        (2, 129, 256, 16, torch.float16, None, False),
        (3, 256, 512, 64, torch.bfloat16, torch.float32, False),
        (4, 256, 384, 128, torch.float16, torch.float16, False),
        (4, 256, 2688, 128, torch.bfloat16, torch.bfloat16, False),
        (2, 77, 512, 32, torch.float32, None, False),
        (4, 8192, 512, 256, torch.bfloat16, torch.bfloat16, False),
        (8, 512, 1024, 256, torch.bfloat16, torch.bfloat16, False),
        (4, 65, 65536, 256, torch.bfloat16, torch.float32, True),
    ],
    ids=[
        "m1-bs256-bf16",
        "m2-oddn-bs16-fp16-nobias",
        "m3-bs64-bf16-fp32bias",
        "m4-bs128-fp16",
        "m4-2688-bs128-bf16",
        "m2-oddn-bs32-fp32-nobias",
        "m4-n8192-bs256-nw2-bf16",
        "m8-n512-k1024-bs256-nw2-bf16",
        "m4-n65-k65536-splitk",
    ],
)
def test_trellis_rdna4_int8_gemv_compiles_without_spills(
    arch: str,
    rows: int,
    out_features: int,
    input_features: int,
    block_size: int,
    input_dtype: torch.dtype,
    bias_dtype: torch.dtype | None,
    expect_splitk: bool,
) -> None:
    kernels = _compile_and_assert_zero_spills(
        GPUTarget("hip", arch, 32),
        rows=rows,
        out_features=out_features,
        input_features=input_features,
        block_size=block_size,
        input_dtype=input_dtype,
        bias_dtype=bias_dtype,
        num_sms=32,
    )
    assert "gemv" in kernels
    assert ("gemv_reduce" in kernels) == expect_splitk
    amdgcn = kernels["gemv"].asm["amdgcn"]
    sgpr_spill = re.search(r"\.sgpr_spill_count:\s*(\d+)", amdgcn)
    assert sgpr_spill is not None, f"missing .sgpr_spill_count in {arch} gemv"
    assert int(sgpr_spill.group(1)) == 0, f"{arch} gemv spilled {sgpr_spill.group(1)} SGPRs"
    lds = re.search(r"\.group_segment_fixed_size:\s*(\d+)", amdgcn)
    assert lds is not None
    assert int(lds.group(1)) == 0
    assert "v_dot4_i32_i8" in amdgcn
    assert "v_dot4_u32_u8" not in amdgcn
    assert "ds_bpermute_b32" in amdgcn
    assert "v_mul_u32_u24" in amdgcn
    assert "v_perm_b32" in amdgcn
    assert "v_rndne_f32" not in amdgcn


@pytest.mark.parametrize(
    ("target", "rows", "input_dtype", "block_size"),
    [
        pytest.param(
            GPUTarget("hip", "gfx1201", 32),
            9,
            torch.bfloat16,
            256,
            marks=pytest.mark.skipif(sys.platform != "linux", reason="HIP compiler is Linux-only"),
            id="rdna4-m9",
        ),
        pytest.param(GPUTarget("cuda", 120, 32), 2, torch.bfloat16, 32, id="sm120-bs32"),
        pytest.param(GPUTarget("cuda", 120, 32), 9, torch.bfloat16, 256, id="sm120-m9"),
    ],
)
def test_trellis_gemv_excludes_ineligible_configs(
    target: GPUTarget,
    rows: int,
    input_dtype: torch.dtype,
    block_size: int,
) -> None:
    kernels = compile_trellis_kernels(
        target,
        rows=rows,
        out_features=128,
        input_features=block_size * 4,
        block_size=block_size,
        input_dtype=input_dtype,
        bias_dtype=input_dtype,
        num_sms=170 if target.backend == "cuda" else 64,
    )
    assert "gemv" not in kernels
    assert "gemv_reduce" not in kernels


# ---------------------------------------------------------------------------
# Hardware GPU tests
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@_gpu
@pytest.mark.parametrize("variable_rows", [False, True], ids=["uniform", "variable"])
@pytest.mark.parametrize("block_size", [256, 128], ids=["bs256", "bs128"])
def test_gpu_dequantize_matches_cpu_reference(variable_rows: bool, block_size: int) -> None:
    out_features, in_features = 16, block_size * 4
    row_widths = _variable_row_widths(out_features, block_size) if variable_rows else None
    bitstreams, block_scales, scale, offsets = _make_trellis_inputs(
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
    w_int8 = _decode_trellis_to_int8(
        gpu_bs, gpu_sc, gpu_scale, gpu_offsets, block_size=block_size, group_size=16
    )
    torch.testing.assert_close(
        w_trellis.dequantize(torch.float32),
        w_int8.dequantize(torch.float32),
        rtol=0,
        atol=0,
    )


def _assert_gpu_small_batch_matches(
    x: torch.Tensor,
    weight: ConvRotTrellisTensor,
    bias: torch.Tensor | None,
    *,
    atol_scale: float = 1.0,
) -> None:
    """Assert ``F.linear`` matches unified W8A8 ``ConvRotInt8`` and reference."""
    actual = F.linear(x, weight, bias)
    assert torch.isfinite(actual).all()
    if convrot_int8_w8a8_available(x.device):
        w_int8 = _decode_trellis_to_int8(
            weight.bitstreams,
            weight.block_scales,
            weight.scale,
            weight.row_offsets,
            block_size=weight.block_size,
            group_size=weight.group_size,
            logical_dtype=weight.dtype,
        )
        expected_i8 = F.linear(x, w_int8, bias)
        if sm80_plus_available(x.device) or x.dtype is not torch.float32:
            assert torch.equal(actual, expected_i8)
            return
        torch.testing.assert_close(actual, expected_i8, rtol=1e-5, atol=1e-5)
        return
    rtol, atol = _tolerance(x.dtype)
    atol *= atol_scale
    expected = trellis_reference.linear_w8a8(
        x.cpu(),
        weight.bitstreams.cpu(),
        weight.block_scales.cpu(),
        weight.scale.cpu(),
        weight.row_offsets.cpu(),
        None if bias is None else bias.cpu(),
        weight.block_size,
        weight.group_size,
    )
    torch.testing.assert_close(actual.cpu(), expected, rtol=rtol, atol=atol)


@pytest.mark.gpu
@_gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32], ids=str)
@pytest.mark.parametrize("rows", [1, 2, 3, 4])
@pytest.mark.parametrize("use_bias", [False, True], ids=["nobias", "bias"])
def test_gpu_small_batch_w8a8_gemv_matches_reference(
    dtype: torch.dtype, rows: int, use_bias: bool
) -> None:
    out_features, in_features = 77, 512  # unaligned N tail
    weight = _make_weight(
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

    _assert_gpu_small_batch_matches(x, weight, bias)


@pytest.mark.gpu
@_gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32], ids=str)
@pytest.mark.parametrize("rows", [1, 2, 3, 4])
def test_gpu_sm120_aligned_w8a8_gemv_matches_reference(dtype: torch.dtype, rows: int) -> None:
    out_features, in_features = 128, 512
    weight = _make_weight(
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

    _assert_gpu_small_batch_matches(x, weight, bias)


@pytest.mark.gpu
@_gpu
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
    row_widths = _variable_row_widths(out_features, block_size) if variable_rows else None
    weight = _make_weight(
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

    _assert_gpu_small_batch_matches(x, weight, bias)


@pytest.mark.gpu
@_gpu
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
        (4, 129, 768, 256, 64, 192, False, torch.bfloat16),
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
    row_widths = _variable_row_widths(out_features, block_size) if variable_rows else None
    bitstreams, block_scales, scale, offsets = _make_trellis_inputs(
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
        _decode_trellis_to_int8(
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
    rtol, atol = _tolerance(dtype)
    for active_bias in biases:
        actual, launched = _record_triton_launches(lambda b=active_bias: F.linear(x, weight, b))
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


@pytest.mark.gpu
@_gpu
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
    bitstreams, block_scales, scale, offsets = _make_trellis_inputs(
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

    _assert_gpu_small_batch_matches(x, weight, bias, atol_scale=1e4 if mode == "large" else 1.0)


@pytest.mark.gpu
@_gpu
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
    _assert_gpu_small_batch_matches(x, weight, None)


@pytest.mark.gpu
@_gpu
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
    row_widths = _variable_row_widths(out_features, block_size) if variable_rows else None
    weight = _make_weight(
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
            _assert_gpu_small_batch_matches(x, weight, active_bias)


@pytest.mark.gpu
@_gpu
def test_gpu_xmul4_false_tail_and_splitk_odd_n() -> None:
    rtol, atol = _tolerance(torch.bfloat16)

    # Rejection of unaligned GPU bitstreams + odd N=77 at small block_size=16.
    bs_x, sc_x, scale_x, off_x = _make_trellis_inputs(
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
        _assert_gpu_small_batch_matches(x, w_odd, bias_x)

    # Odd out_features=77 across small-batch cutoffs with minimal aligned blocks.
    w_tail = _make_weight(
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
    w_sk = _make_weight(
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
        w_sk_int8 = _decode_trellis_to_int8(
            w_sk.bitstreams,
            w_sk.block_scales,
            w_sk.scale,
            w_sk.row_offsets,
            block_size=256,
            group_size=256,
            logical_dtype=torch.bfloat16,
        )
        assert torch.equal(F.linear(x_sk, w_sk, bias_sk), F.linear(x_sk, w_sk_int8, bias_sk))


@pytest.mark.gpu
@_gpu
@pytest.mark.skipif(not convrot_int8_w8a8_available(), reason="requires ConvRot INT8 W8A8 backend")
@pytest.mark.parametrize("rows", [5, 8, 9, 16, 32, 64])
@pytest.mark.parametrize("variable_rows", [False, True], ids=["uniform", "variable"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32], ids=str)
def test_gpu_large_batch_w8a8_prefill_matches_int8(
    rows: int, variable_rows: bool, dtype: torch.dtype
) -> None:
    block_size, out_features, in_features, group_size = (
        (128, 160, 384, 16) if variable_rows else (256, 320, 512, 256)
    )
    row_widths = _variable_row_widths(out_features, block_size) if variable_rows else None
    bitstreams, block_scales, scale, offsets = _make_trellis_inputs(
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
    w_int8 = _decode_trellis_to_int8(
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

    rtol, atol = _tolerance(dtype)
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


@pytest.mark.gpu
@_gpu
@pytest.mark.skipif(not convrot_int8_w8a8_available(), reason="requires ConvRot INT8 W8A8 backend")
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
    row_widths = _variable_row_widths(out_features, block_size) if variable_rows else None
    bitstreams, block_scales, scale, offsets = _make_trellis_inputs(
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
    w_int8 = _decode_trellis_to_int8(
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


@pytest.mark.gpu
@_gpu
@pytest.mark.skipif(
    not convrot_int8_w8a8_available(),
    reason="requires a ConvRot INT8 W8A8 capable GPU",
)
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
    row_widths = _variable_row_widths(out_features, block_size) if variable_rows else None
    bitstreams, block_scales, scale, offsets = _make_trellis_inputs(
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
    w_int8 = _decode_trellis_to_int8(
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


@pytest.mark.gpu
@_gpu
@pytest.mark.skipif(
    not convrot_int8_w8a8_available(),
    reason="requires a ConvRot INT8 W8A8 capable GPU",
)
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
        row_widths = _variable_row_widths(out_features, block_size)
    bitstreams, block_scales, scale, offsets = _make_trellis_inputs(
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
    w_int8 = _decode_trellis_to_int8(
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


@pytest.mark.gpu
@pytest.mark.skipif(not sm80_plus_available(), reason="requires NVIDIA SM80+ GPU")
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
    row_widths = _variable_row_widths(out_features, block_size) if variable_rows else None
    bitstreams, block_scales, scale, row_offsets = _make_trellis_inputs(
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
    w_int8 = _decode_trellis_to_int8(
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
        actual, launched = _record_triton_launches(lambda b=active_bias: F.linear(x, w_trellis, b))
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
        sliced_out, sliced_launched = _record_triton_launches(
            lambda: F.linear(x, sliced, bias_slice[13:91])
        )
        assert "trellis_w8a8_gemm_nvidia_kernel" in sliced_launched
        assert torch.equal(sliced_out, F.linear(x, w_int8, bias_slice)[:, 13:91])


@pytest.mark.gpu
@pytest.mark.skipif(not sm80_plus_available(), reason="requires NVIDIA SM80+ GPU")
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
    row_widths = _variable_row_widths(out_features, block_size) if use_var else None
    w_fb = _make_weight(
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
    out_fb, launched_fb = _record_triton_launches(lambda: F.linear(x_fb, w_fb))
    assert "trellis_w8a8_gemm_nvidia_kernel" not in launched_fb
    w_fb_i8 = _decode_trellis_to_int8(
        w_fb.bitstreams,
        w_fb.block_scales,
        w_fb.scale,
        w_fb.row_offsets,
        block_size=block_size,
        group_size=group_size,
        logical_dtype=torch.bfloat16,
    )
    assert torch.equal(out_fb, F.linear(x_fb, w_fb_i8))


@pytest.mark.gpu
@pytest.mark.skipif(not sm80_plus_available(), reason="requires NVIDIA SM80+ GPU")
def test_gpu_sm120_gluon_w8a8_compile_and_cuda_graph() -> None:
    w_dyn = _make_weight(
        2048, 8448, block_size=256, group_size=256, bytes_per_block=144, device="cuda", seed=940
    )
    w_dyn_i8 = _decode_trellis_to_int8(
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
            else _make_weight(
                2048,
                8448,
                block_size=256,
                group_size=256,
                row_widths=_variable_row_widths(2048, 256),
                device="cuda",
                seed=945,
            )
        )
        w_g_i8 = (
            w_dyn_i8
            if not var_rows
            else _decode_trellis_to_int8(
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


@pytest.mark.gpu
@pytest.mark.skipif(not sm80_plus_available(), reason="requires NVIDIA SM80+ GPU")
def test_gpu_sm120_misaligned_bitstream_rejected() -> None:
    bitstreams, block_scales, scale, offsets = _make_trellis_inputs(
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


@pytest.mark.gpu
@pytest.mark.skipif(not sm80_plus_available(), reason="requires NVIDIA SM80+ GPU")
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
        (8, 1024, 4352, 256, 144, False, torch.bfloat16, True),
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
        (1, 64, 65536, 256, None, True, torch.bfloat16, True),
        (2, 4096, 2048, 256, None, True, torch.bfloat16, False),
        (4, 1024, 8192, 256, 128, True, torch.float16, False),
        (8, 1024, 4352, 256, None, True, torch.bfloat16, True),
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
        "m1-bs256-var-64x65536-warps_k16-splitk",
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
        _variable_row_widths(out_features, block_size, max_bytes=bytes_per_block)
        if variable_rows
        else None
    )
    bitstreams, block_scales, scale, row_offsets = _make_trellis_inputs(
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
    w_int8 = _decode_trellis_to_int8(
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
        actual, launched = _record_triton_launches(lambda b=active_bias: F.linear(x, weight, b))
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
        sliced_out, sliced_launched = _record_triton_launches(
            lambda: F.linear(x, sliced, bias_slice[13:59])
        )
        assert "trellis_dp4a_w8a8_gemv_nvidia_kernel" in sliced_launched
        assert torch.equal(sliced_out, F.linear(x, w_int8, bias_slice)[:, 13:59])


@pytest.mark.gpu
@pytest.mark.skipif(not sm80_plus_available(), reason="requires NVIDIA SM80+ GPU")
def test_gpu_sm120_w8a8_gemv_ineligible_fallbacks() -> None:
    for label, rows, bs, bpb, dtype, use_var in (
        ("variable-bs32", 2, 32, None, torch.bfloat16, True),
        ("bs32", 2, 32, None, torch.bfloat16, False),
    ):
        in_features = 512
        w = _make_weight(
            64,
            in_features,
            block_size=bs,
            group_size=16,
            dtype=dtype,
            device="cuda",
            bytes_per_block=bpb,
            row_widths=_variable_row_widths(64, bs) if use_var else None,
            seed=1001 + rows + bs,
        )
        w_int8 = _decode_trellis_to_int8(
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
        actual, launched = _record_triton_launches(lambda w_=w, x_=x, b_=bias: F.linear(x_, w_, b_))
        assert "trellis_dp4a_w8a8_gemv_nvidia_kernel" not in launched, label
        assert torch.equal(actual, F.linear(x, w_int8, bias))

    # rows=9 exceeds M <= 8 -> launches Gluon SMEM mma_v2.
    w_m9 = _make_weight(
        64, 512, block_size=256, group_size=256, bytes_per_block=144, device="cuda", seed=1011
    )
    w_m9_i8 = _decode_trellis_to_int8(
        w_m9.bitstreams,
        w_m9.block_scales,
        w_m9.scale,
        w_m9.row_offsets,
        block_size=256,
        group_size=256,
        logical_dtype=torch.bfloat16,
    )
    x_m9 = torch.randn(9, 512, dtype=torch.bfloat16, device="cuda") * 0.05
    actual_w8a8, launched_w8a8 = _record_triton_launches(lambda: F.linear(x_m9, w_m9))
    assert "trellis_dp4a_w8a8_gemv_nvidia_kernel" not in launched_w8a8
    assert "trellis_w8a8_gemm_nvidia_kernel" in launched_w8a8
    assert torch.equal(actual_w8a8, F.linear(x_m9, w_m9_i8))


@pytest.mark.gpu
@pytest.mark.skipif(not sm80_plus_available(), reason="requires NVIDIA SM80+ GPU")
def test_gpu_sm120_w8a8_gemv_compile_and_cuda_graph() -> None:
    w_dyn = _make_weight(
        512, 512, block_size=256, group_size=256, bytes_per_block=144, device="cuda", seed=1020
    )
    w_dyn_i8 = _decode_trellis_to_int8(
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
        w_g = _make_weight(
            out_f,
            in_f,
            block_size=bs,
            group_size=256,
            bytes_per_block=bpb,
            row_widths=_variable_row_widths(out_f, bs) if var_rows else None,
            device="cuda",
            seed=1030 + out_f + int(var_rows),
        )
        w_g_i8 = _decode_trellis_to_int8(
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
            _, launched = _record_triton_launches(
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
                require_splitk=expect_sk and rows <= 4,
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
            _make_weight(
                out_f,
                in_f,
                block_size=256,
                group_size=256,
                row_widths=_variable_row_widths(out_f, 256),
                device="cuda",
                seed=1060 + idx * 17 + out_f,
            )
            for idx, out_f in enumerate(ns)
        ]
        bs_list = [torch.randn(out_f, dtype=torch.bfloat16, device="cuda") * 0.05 for out_f in ns]
        x_multi = torch.randn(1, in_f, dtype=torch.bfloat16, device="cuda") * 0.05
        prep = prepare_input(x_multi, ws[0])
        specs = list(zip(ws, bs_list, strict=True))
        outs, multi_launched = _record_triton_launches(
            lambda x_=x_multi, s_=specs: linear_projections(x_, s_)
        )
        assert "trellis_dp4a_w8a8_multi_gemv_nvidia_kernel" in multi_launched
        for out_actual, w_i, b_i in zip(outs, ws, bs_list, strict=True):
            assert torch.equal(out_actual, linear(prep, w_i, bias=b_i))

        # Capture fused RMSNorm prepare_input -> multi_gemv inside a CUDA Graph (exercises PDL).
        nw_multi = torch.randn(in_f, dtype=torch.bfloat16, device="cuda") * 0.5 + 1.0
        static_xm = x_multi.clone()
        _ = linear_projections(static_xm, specs, norm_weight=nw_multi)
        torch.cuda.synchronize()
        mg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(mg):
            cg_outs = linear_projections(static_xm, specs, norm_weight=nw_multi)
        torch.manual_seed(1070 + in_f + sum(ns))
        static_xm.copy_(torch.randn(1, in_f, dtype=torch.bfloat16, device="cuda") * 0.05)
        mg.replay()
        torch.cuda.synchronize()
        ref_prep = prepare_input(static_xm, ws[0], norm_weight=nw_multi)
        for cg_out, w_i, b_i in zip(cg_outs, ws, bs_list, strict=True):
            assert torch.equal(cg_out, linear(ref_prep, w_i, bias=b_i))


@pytest.mark.gpu
@_gpu
@pytest.mark.skipif(
    not convrot_int8_w8a8_available(),
    reason="requires a ConvRot INT8 W8A8 capable GPU",
)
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
    row_widths = _variable_row_widths(out_features, block_size) if variable_rows else None
    bitstreams, block_scales, scale, offsets = _make_trellis_inputs(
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
    w_int8 = _decode_trellis_to_int8(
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

    def _run_and_record(bias_tensor: torch.Tensor | None) -> tuple[torch.Tensor, list[str]]:
        launched: list[str] = []

        class _LaunchMetadata(Protocol):
            def get(self) -> object: ...

        def _record_launch(metadata: _LaunchMetadata) -> None:
            data = metadata.get()
            if isinstance(data, dict) and "name" in data:
                launched.append(str(data["name"]))

        triton.knobs.runtime.launch_enter_hook.add(_record_launch)
        try:
            out = F.linear(x, w_trellis, bias_tensor)
        finally:
            triton.knobs.runtime.launch_enter_hook.remove(_record_launch)
        return out, launched

    for active_bias in biases:
        F.linear(x, w_trellis, active_bias)
        actual, launched = _run_and_record(active_bias)
        expected = F.linear(x, w_int8, active_bias)
        assert torch.equal(actual, expected)
        if rdna4_available():
            assert "trellis_w8a8_gemm_amd_kernel" in launched
            assert "int8_splitk_reduce_kernel" in launched


@pytest.mark.gpu
@_gpu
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


@pytest.mark.gpu
@_gpu
@pytest.mark.parametrize("variable_rows", [False, True], ids=["uniform", "variable"])
def test_gpu_pin_memory_h2d_copy_and_direct_zero_k(variable_rows: bool) -> None:
    row_widths = _variable_row_widths(16, 128) if variable_rows else None
    cpu_w = _make_weight(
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
    gpu_dst = _make_weight(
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
        empty_w = _make_weight(8, 0, block_size=128, group_size=64, device="cuda", seed=822)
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


@pytest.mark.gpu
@_gpu
@pytest.mark.parametrize("variable_rows", [False, True], ids=["uniform", "variable"])
def test_gpu_torch_compile_dynamic_single_graph(variable_rows: bool) -> None:
    out_features, in_features, block_size, group_size = 128, 512, 256, 256
    row_widths = _variable_row_widths(out_features, block_size) if variable_rows else None
    weight = _make_weight(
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


@pytest.mark.gpu
@_gpu
@pytest.mark.parametrize("variable_rows", [False, True], ids=["uniform", "variable"])
@pytest.mark.parametrize(
    "rows",
    [1, 4, 32, 64, 128],
    ids=["gemv-m1", "gemv-m4", "prefill-m32", "prefill-m64", "prefill-m128"],
)
def test_gpu_cuda_graph_capture_and_replay(variable_rows: bool, rows: int) -> None:
    out_features, in_features, block_size, group_size = 128, 512, 256, 256
    row_widths = _variable_row_widths(out_features, block_size) if variable_rows else None
    weight = _make_weight(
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


@pytest.mark.gpu
@_multi_gpu
def test_gpu_executes_cleanly_on_non_current_device() -> None:
    torch.cuda.set_device(0)
    weight = _make_weight(
        96,
        512,
        block_size=256,
        group_size=256,
        dtype=torch.bfloat16,
        device="cuda:1",
        row_widths=_variable_row_widths(96, 256),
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
        rtol, atol = _tolerance(torch.bfloat16)
        torch.testing.assert_close(out.cpu(), expected, rtol=rtol, atol=atol)

    if has_w8a8:
        uniform_weight = _make_weight(
            96,
            512,
            block_size=256,
            group_size=256,
            dtype=torch.bfloat16,
            device="cuda:1",
            seed=991,
        )
        uniform_int8 = _decode_trellis_to_int8(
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


@pytest.mark.gpu
@pytest.mark.skipif(not rdna4_available(), reason="requires supported RDNA4 GPU")
@pytest.mark.parametrize("rows", [1, 16])
def test_rdna4_wide_k_trellis_linear_uses_split_k_preparation(rows: int) -> None:
    torch.manual_seed(1409 + rows)
    out_features = 128
    rtol, atol = _tolerance(torch.bfloat16)

    # K <= 32768 uses single-pass multi-chunk row preparation; K > 32768 uses Split-K preparation.
    for in_features, expect_split_k in ((18944, False), (36864, True)):
        weight = _make_weight(
            out_features,
            in_features,
            block_size=256,
            group_size=64,
            dtype=torch.bfloat16,
            device="cuda",
            seed=1410 + in_features,
        )
        decoded_int8 = _decode_trellis_to_int8(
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

        actual, launched = _record_triton_launches(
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


@pytest.mark.gpu
@pytest.mark.skipif(not rdna4_available(), reason="requires supported RDNA4 GPU")
@pytest.mark.parametrize(
    ("out_features", "in_features", "rows", "expected_kernel", "expected_grid_n"),
    [
        (1024, 512, 1, "trellis_int8_dot4_gemv_amd_kernel", 1024),
        (2048, 512, 1, "trellis_int8_dot4_gemv_amd_kernel", 2304),
        (2048, 512, 4, "trellis_int8_dot4_gemv_amd_kernel", 2304),
        (2048, 512, 8, "trellis_w8a8_gemm_amd_kernel", None),
        (4096, 2048, 1, "trellis_int8_dot4_lds_gemv_amd_kernel", 260),
        (4096, 2048, 8, "trellis_int8_dot4_gemv_amd_kernel", 4352),
        (6144, 2048, 1, "trellis_int8_dot4_lds_gemv_amd_kernel", 384),
        (6144, 2048, 8, "trellis_int8_dot4_gemv_amd_kernel", 6144),
    ],
    ids=[
        "unpadded-1024x512-m1-fast-bpr2",
        "padded-2048x512-m1-fast-bpr2",
        "padded-2048x512-m4-gemv",
        "shallow-2048x512-m8-wmma",
        "padded-4096x2048-m1-lds-gemv",
        "padded-4096x2048-m8-gemv",
        "unpadded-6144x2048-m1-lds-gemv",
        "unpadded-6144x2048-m8-gemv",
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
    weight = _make_weight(
        out_features,
        in_features,
        block_size=256,
        group_size=256,
        dtype=torch.bfloat16,
        device="cuda",
        row_widths=_variable_row_widths(out_features, 256),
        seed=1420 + out_features + rows,
    )
    decoded_int8 = _decode_trellis_to_int8(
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
    # K=2048 M=1 now takes the single-launch fused kernel on F.linear; exercise the
    # prepared GEMV grid contract explicitly via linear(prepared, ...) there.
    use_prepared = (
        expected_kernel
        in ("trellis_int8_dot4_gemv_amd_kernel", "trellis_int8_dot4_lds_gemv_amd_kernel")
        and in_features
        in (
            1024,
            2048,
            4096,
        )
        and rows <= 4
    )
    if use_prepared:
        prepared = prepare_input(x, weight)
        actual, launched = _record_triton_launches(lambda: linear(prepared, weight, bias))
    else:
        actual, launched = _record_triton_launches(lambda: F.linear(x, weight, bias))
    assert expected_kernel in launched
    if expected_grid_n is not None:
        gemv_grids = [g for name, g in captured_grids if name == expected_kernel]
        assert gemv_grids, f"expected {expected_kernel} launch grid capture"
        assert gemv_grids[-1][0] == expected_grid_n
    assert torch.equal(actual, F.linear(x, decoded_int8, bias))


@pytest.mark.parametrize("arch", ["gfx1200", "gfx1201"])
@pytest.mark.parametrize(
    ("rows", "out_features", "in_features", "dtype", "bias_dtype"),
    [
        (1, 2048, 4096, torch.bfloat16, None),
        (2, 2048, 4096, torch.bfloat16, torch.bfloat16),
        (4, 2048, 4096, torch.bfloat16, torch.float32),
        (1, 4096, 2048, torch.float16, torch.float16),
        (4, 6144, 2048, torch.float32, torch.float32),
        (4, 2048, 1024, torch.bfloat16, None),
    ],
    ids=[
        "out-proj-m1-bf16",
        "out-proj-m2-bf16-bias",
        "out-proj-m4-bf16-fp32bias",
        "k2048-n4096-m1-fp16",
        "k2048-n6144-m4-fp32",
        "k1024-n2048-m4-bf16",
    ],
)
def test_rdna4_fused_rotquant_gemv_offline_compile_zero_spills(
    arch: str,
    rows: int,
    out_features: int,
    in_features: int,
    dtype: torch.dtype,
    bias_dtype: torch.dtype | None,
) -> None:
    target = GPUTarget("hip", arch, 32)
    kernels = _compile_and_assert_zero_spills(
        target,
        rows=rows,
        out_features=out_features,
        input_features=in_features,
        block_size=256,
        input_dtype=dtype,
        bias_dtype=bias_dtype,
        num_sms=32 if arch == "gfx1200" else 64,
    )
    assert "gemv_fused" in kernels
    amdgcn = kernels["gemv_fused"].asm["amdgcn"]
    assert "v_dot4_i32_i8" in amdgcn
    assert "ds_bpermute_b32" in amdgcn


def test_rdna4_fused_rotquant_gemv_policy_exclusions() -> None:
    target = GPUTarget("hip", "gfx1201", 32)
    # Huge N (lm_head), M > 4, non-256 block_size, and unsupported K fall back to prepared GEMV.
    for rows, out_f, in_f, bs in (
        (1, 248320, 2048, 256),
        (5, 2048, 4096, 256),
        (1, 2048, 4096, 128),
        (1, 2048, 512, 256),
        (1, 2048, 8192, 256),
    ):
        kernels = _capture_compile_asts(
            target,
            rows=rows,
            out_features=out_f,
            input_features=in_f,
            block_size=bs,
            input_dtype=torch.bfloat16,
            num_sms=64,
        )
        assert "gemv_fused" not in kernels, (rows, out_f, in_f, bs)


@pytest.mark.gpu
@pytest.mark.skipif(not rdna4_available(), reason="requires supported RDNA4 GPU")
@pytest.mark.parametrize(
    ("out_features", "in_features", "rows", "dtype"),
    [
        (2048, 4096, 1, torch.bfloat16),
        (2048, 4096, 2, torch.bfloat16),
        (2048, 4096, 3, torch.bfloat16),
        (2048, 4096, 4, torch.bfloat16),
        (2051, 4096, 1, torch.float16),
        (2051, 4096, 4, torch.float32),
        (17, 2048, 4, torch.bfloat16),
        (6144, 2048, 1, torch.bfloat16),
        (6144, 2048, 4, torch.float16),
        (2048, 1024, 4, torch.bfloat16),
    ],
    ids=[
        "out-proj-m1-bf16",
        "out-proj-m2-bf16",
        "out-proj-m3-bf16",
        "out-proj-m4-bf16",
        "odd-n2051-k4096-m1-fp16",
        "odd-n2051-k4096-m4-fp32",
        "tiny-n17-k2048-m4-bf16",
        "wide-n6144-k2048-m1-bf16",
        "wide-n6144-k2048-m4-fp16",
        "k1024-n2048-m4-bf16",
    ],
)
def test_gpu_rdna4_fused_rotquant_gemv_bit_exact_parity(
    out_features: int,
    in_features: int,
    rows: int,
    dtype: torch.dtype,
) -> None:
    weight = _make_weight(
        out_features,
        in_features,
        block_size=256,
        group_size=256,
        dtype=dtype,
        device="cuda",
        row_widths=_variable_row_widths(out_features, 256),
        seed=1500 + out_features + in_features + rows,
    )
    decoded_int8 = _decode_trellis_to_int8(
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
        actual, launched = _record_triton_launches(lambda b=bias: F.linear(x, weight, b))
        assert launched == ["trellis_fused_rotquant_gemv_amd_kernel"], launched
        expected_prep = linear(prepare_input(x, weight), weight, bias)
        assert torch.equal(actual, expected_prep)
        expected_i8 = F.linear(x, decoded_int8, bias)
        if dtype is torch.float32:
            torch.testing.assert_close(actual, expected_i8, rtol=1e-5, atol=1e-5)
        else:
            assert torch.equal(actual, expected_i8)


@pytest.mark.gpu
@pytest.mark.skipif(not rdna4_available(), reason="requires supported RDNA4 GPU")
def test_gpu_rdna4_fused_rotquant_gemv_edge_cases_compile_and_hip_graph() -> None:
    out_features, in_features = 2048, 4096
    row_widths = _variable_row_widths(out_features, 256)
    weight = _make_weight(
        out_features,
        in_features,
        block_size=256,
        group_size=256,
        dtype=torch.bfloat16,
        device="cuda",
        row_widths=row_widths,
        seed=1540,
    )
    decoded_int8 = _decode_trellis_to_int8(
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
    sliced_out, sliced_launched = _record_triton_launches(
        lambda: F.linear(x4, sliced, bias[17:1043])
    )
    assert sliced_launched == ["trellis_fused_rotquant_gemv_amd_kernel"]
    assert torch.equal(sliced_out, F.linear(x4, decoded_int8, bias)[:, 17:1043])

    # 2. Unaligned contiguous input view runs bit-exact directly on the fused kernel.
    unaligned_buf = torch.randn(in_features + 1, dtype=torch.bfloat16, device="cuda") * 0.1
    unaligned_x = unaligned_buf[1:].view(1, in_features)
    assert unaligned_x.is_contiguous()
    assert unaligned_x.data_ptr() % 8 != 0
    unaligned_out, unaligned_launched = _record_triton_launches(
        lambda: F.linear(unaligned_x, weight, bias)
    )
    assert unaligned_launched == ["trellis_fused_rotquant_gemv_amd_kernel"]
    assert torch.equal(unaligned_out, F.linear(unaligned_x, decoded_int8, bias))

    # 3. torch.compile(fullgraph=True, dynamic=True) across M=1..4 (fused) and M=8 (prepared GEMV).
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
        assert torch.equal(compiled(x), F.linear(x, weight, bias))
    assert counter.frame_count == 1
    x1 = torch.randn(1, in_features, dtype=torch.bfloat16, device="cuda") * 0.1
    assert torch.equal(compiled(x1), F.linear(x1, weight, bias))

    # 4. HIP graph capture and replay for M=1 and M=4 out_proj.
    for rows in (1, 4):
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


@pytest.mark.parametrize("arch", ["gfx1200", "gfx1201"])
@pytest.mark.parametrize(
    ("rows", "out_features", "in_features", "dtype", "bias_dtype", "num_projs", "expected_key"),
    [
        (1, 256, 8192, torch.bfloat16, None, 1, "gemv_multiwarp"),
        (4, 256, 8192, torch.bfloat16, torch.float32, 1, "gemv_multiwarp"),
        (1, 256, 4096, torch.float16, torch.float16, 1, "gemv_multiwarp"),
        (1, 256, 3072, torch.bfloat16, None, 1, "gemv_multiwarp"),
        (1, 256, 16384, torch.bfloat16, torch.bfloat16, 1, "gemv_multiwarp"),
        (1, 2048, 4096, torch.bfloat16, None, 1, "gemv_multiwarp"),
        (4, 2048, 4096, torch.bfloat16, torch.float32, 1, "gemv_multiwarp"),
        (1, 2048, 1024, torch.float16, torch.float16, 1, "gemv_multiwarp"),
        (1, 2048, 3072, torch.bfloat16, None, 1, "gemv_multiwarp"),
        (1, 4096, 4096, torch.bfloat16, torch.bfloat16, 1, "gemv_multiwarp"),
        (1, 8192, 2048, torch.float32, torch.float32, 1, "gemv_multiwarp"),
        (1, 2048, 8192, torch.bfloat16, None, 1, "gemv_multiwarp"),
        (1, 2048, 6144, torch.bfloat16, torch.bfloat16, 1, "gemv_multiwarp"),
        (1, 5120, 2048, torch.bfloat16, None, 3, "gemv_multi_lds"),
        (1, 10240, 2048, torch.bfloat16, torch.bfloat16, 3, "gemv_multi_lds"),
        (1, 9216, 2048, torch.float16, torch.float32, 4, "gemv_multi_lds"),
        (4, 4096, 4096, torch.bfloat16, None, 2, "gemv_multi_lds"),
    ],
    ids=[
        "splitk-256x8192-m1-bf16",
        "splitk-256x8192-m4-fp32bias",
        "splitk-256x4096-m1-fp16bias",
        "splitk-256x3072-bpw3-m1",
        "splitk-256x16384-wk16-m1",
        "lds-r1-2048x4096-m1",
        "lds-r1-2048x4096-m4-fp32bias",
        "lds-r1-2048x1024-nw4-fp16",
        "lds-r1-2048x3072-bpr12-m1",
        "lds-r2-4096x4096-m1-bias",
        "lds-r2-8192x2048-m1-fp32",
        "lds-r2-2048x8192-bpr32-m1",
        "lds-r2-2048x6144-bpr24-m1",
        "multi-lds-r1-qsa-qkv-m1",
        "multi-lds-r2-gdn-in-m1",
        "multi-lds-r2-qkvg-fp16-fp32bias",
        "multi-lds-r1-dual-m4",
    ],
)
def test_rdna4_multiwarp_prepared_gemv_offline_compile_zero_spills_and_fences(
    arch: str,
    rows: int,
    out_features: int,
    in_features: int,
    dtype: torch.dtype,
    bias_dtype: torch.dtype | None,
    num_projs: int,
    expected_key: str,
) -> None:
    target = GPUTarget("hip", arch, 32)
    kernels = _compile_and_assert_zero_spills(
        target,
        rows=rows,
        out_features=out_features,
        input_features=in_features,
        block_size=256,
        input_dtype=dtype,
        bias_dtype=bias_dtype,
        num_sms=16 if arch == "gfx1200" else 32,
        num_projs=num_projs,
    )
    assert expected_key in kernels
    amdgcn = kernels[expected_key].asm["amdgcn"]
    assert "v_dot4_i32_i8" in amdgcn
    if rocm_fences_only_lds():
        assert "global_inv" not in amdgcn


def test_rdna4_multiwarp_prepared_gemv_policy_exclusions() -> None:
    target = GPUTarget("hip", "gfx1201", 32)
    for rows, out_f, in_f, bs, num_projs in (
        (1, 248320, 2048, 256, 1),
        (5, 2048, 4096, 256, 1),
        (1, 2048, 4096, 128, 1),
        (1, 2048, 512, 256, 1),
        (1, 2048, 768, 256, 1),
        (2, 2048, 5120, 256, 1),
        (1, 20480, 2048, 256, 2),
        (2, 4096, 8192, 256, 2),
    ):
        kernels = _capture_compile_asts(
            target,
            rows=rows,
            out_features=out_f,
            input_features=in_f,
            block_size=bs,
            input_dtype=torch.bfloat16,
            num_sms=32,
            num_projs=num_projs,
        )
        assert "gemv_multiwarp" not in kernels, (rows, out_f, in_f, bs, num_projs)
        assert "gemv_multi_lds" not in kernels, (rows, out_f, in_f, bs, num_projs)

    # Multi-warp N/SM rule tiers scale with WGP count across RDNA4 SKUs.
    for arch, num_wgps, out_f, in_f, expected_name in (
        ("gfx1200", 16, 512, 4096, "trellis_int8_dot4_lds_gemv_amd_kernel"),
        ("gfx1200", 16, 256, 4096, "trellis_int8_dot4_splitk_gemv_amd_kernel"),
        ("gfx1200", 14, 256, 4096, "trellis_int8_dot4_lds_gemv_amd_kernel"),
        ("gfx1201", 32, 512, 4096, "trellis_int8_dot4_splitk_gemv_amd_kernel"),
        ("gfx1201", 32, 2048, 2048, "trellis_int8_dot4_lds_gemv_amd_kernel"),
    ):
        ks = _capture_compile_asts(
            GPUTarget("hip", arch, 32),
            rows=1,
            out_features=out_f,
            input_features=in_f,
            block_size=256,
            input_dtype=torch.bfloat16,
            num_sms=num_wgps,
        )
        assert ks["gemv_multiwarp"].fn.__name__ == expected_name
    # Verify gfx1201 declarative N/SM boundary shifts with WGP count on M=1 K=2048 (n_per_sm=16).
    for num_wgps, expected_name in (
        (32, "trellis_int8_dot4_splitk_gemv_amd_kernel"),
        (28, "trellis_int8_dot4_lds_gemv_amd_kernel"),
    ):
        ks = _capture_compile_asts(
            GPUTarget("hip", "gfx1201", 32),
            rows=1,
            out_features=512,
            input_features=2048,
            block_size=256,
            input_dtype=torch.bfloat16,
            num_sms=num_wgps,
        )
        assert ks["gemv_multiwarp"].fn.__name__ == expected_name


@pytest.mark.gpu
@pytest.mark.skipif(not rdna4_available(), reason="requires supported RDNA4 GPU")
@pytest.mark.parametrize(
    ("out_features", "in_features", "rows", "dtype"),
    [
        (256, 8192, 1, torch.bfloat16),
        (256, 8192, 3, torch.bfloat16),
        (256, 4096, 1, torch.float16),
        (256, 4096, 4, torch.float32),
        (512, 4096, 1, torch.bfloat16),
        (256, 3072, 1, torch.bfloat16),
        (17, 2048, 2, torch.bfloat16),
        (128, 8192, 3, torch.bfloat16),
        (2048, 4096, 1, torch.bfloat16),
        (2048, 4096, 3, torch.bfloat16),
        (2048, 4096, 4, torch.float16),
        (2051, 1024, 1, torch.bfloat16),
        (1024, 3072, 1, torch.bfloat16),
        (4096, 4096, 1, torch.bfloat16),
        (8192, 2048, 1, torch.float32),
        (2048, 8192, 1, torch.bfloat16),
        (2048, 6144, 1, torch.bfloat16),
    ],
    ids=[
        "wgp-scaled-256x8192-m1-bf16",
        "wgp-scaled-256x8192-m3-bf16",
        "wgp-scaled-256x4096-m1-fp16",
        "wgp-scaled-256x4096-m4-fp32",
        "wgp-scaled-512x4096-m1-bf16",
        "wgp-scaled-256x3072-bpw3-bf16",
        "splitk-odd-n17-k2048-m2",
        "splitk-128x8192-m3-bf16",
        "lds-r1-2048x4096-m1-bf16",
        "lds-r1-2048x4096-m3-bf16",
        "lds-r1-2048x4096-m4-fp16",
        "lds-r1-odd-n2051-k1024-bf16",
        "lds-r1-1024x3072-bpr12-bf16",
        "lds-r2-4096x4096-m1-bf16",
        "lds-r2-8192x2048-m1-fp32",
        "lds-r2-2048x8192-bpr32-bf16",
        "lds-r2-2048x6144-bpr24-bf16",
    ],
)
def test_gpu_rdna4_multiwarp_prepared_gemv_bit_exact_parity(
    out_features: int,
    in_features: int,
    rows: int,
    dtype: torch.dtype,
) -> None:
    weight = _make_weight(
        out_features,
        in_features,
        block_size=256,
        group_size=256,
        dtype=dtype,
        device="cuda",
        row_widths=_variable_row_widths(out_features, 256),
        seed=1600 + out_features + in_features + rows,
    )
    decoded_int8 = _decode_trellis_to_int8(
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
        actual, launched = _record_triton_launches(lambda b=bias: linear(prepared, weight, b))
        assert launched == [resolved_kernel], launched
        expected_i8 = F.linear(x, decoded_int8, bias)
        if dtype is torch.float32:
            torch.testing.assert_close(actual, expected_i8, rtol=1e-5, atol=1e-5)
        else:
            assert torch.equal(actual, expected_i8)


@pytest.mark.gpu
@pytest.mark.skipif(not rdna4_available(), reason="requires supported RDNA4 GPU")
def test_gpu_rdna4_multiwarp_prepared_edge_cases_and_fallback() -> None:
    # 1. Non-zero row_offsets[0] slice invariance on both Split-K and LDS kernels.
    for out_features, in_features, expected_kernel, sl_start, sl_end in (
        (128, 8192, "trellis_int8_dot4_splitk_gemv_amd_kernel", 13, 109),
        (2048, 4096, "trellis_int8_dot4_lds_gemv_amd_kernel", 19, 1061),
    ):
        weight = _make_weight(
            out_features,
            in_features,
            block_size=256,
            group_size=256,
            dtype=torch.bfloat16,
            device="cuda",
            row_widths=_variable_row_widths(out_features, 256),
            seed=1650 + out_features,
        )
        decoded_int8 = _decode_trellis_to_int8(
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

        full_out, full_launched = _record_triton_launches(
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
        sliced_out, sliced_launched = _record_triton_launches(
            lambda p=prep, s=sliced, b=bias[sl_start:sl_end]: linear(p, s, b)
        )
        assert sliced_launched == [expected_kernel], sliced_launched
        assert torch.equal(sliced_out, F.linear(x, decoded_int8, bias)[:, sl_start:sl_end])

    # 2. 4B-aligned (non-8B) bitstream view falls back cleanly to 1-warp GEMV.
    w_mis_base = _make_weight(
        256,
        4096,
        block_size=256,
        group_size=256,
        dtype=torch.bfloat16,
        device="cuda",
        row_widths=_variable_row_widths(256, 256),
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
    mis_out, mis_launched = _record_triton_launches(lambda: linear(prep_mis, w_mis))
    assert mis_launched == ["trellis_int8_dot4_gemv_amd_kernel"], mis_launched
    assert torch.equal(mis_out, linear(prep_mis, w_mis_base))


@pytest.mark.gpu
@pytest.mark.skipif(not rdna4_available(), reason="requires supported RDNA4 GPU")
def test_gpu_rdna4_multiwarp_multi_proj_compile_and_hip_graph() -> None:
    # 1. Sibling linear_projections (multi-LDS): partial mixed bias (small b0, None b1, b2)
    #    and odd projection sizes across M=1 and M=3.
    for ns, in_features, rows, bias_flags in (
        ((4096, 512, 512), 2048, 1, (True, False, True)),
        ((517, 1031, 259), 2048, 1, (True, False, False)),
        ((4096, 4096, 2048), 2048, 1, (False, True, False)),
        ((2048, 2048), 4096, 3, (True, True)),
    ):
        ws = [
            _make_weight(
                n_i,
                in_features,
                block_size=256,
                group_size=256,
                dtype=torch.bfloat16,
                device="cuda",
                row_widths=_variable_row_widths(n_i, 256),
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
        outs, launched = _record_triton_launches(lambda x=x, ps=projs: linear_projections(x, ps))
        assert "trellis_int8_dot4_multi_lds_gemv_amd_kernel" in launched, launched
        for out, w, b_i in zip(outs, ws, bs, strict=True):
            ref_i8 = F.linear(
                x,
                _decode_trellis_to_int8(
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
    w_sk = _make_weight(
        256,
        8192,
        block_size=256,
        group_size=256,
        dtype=torch.bfloat16,
        device="cuda",
        row_widths=_variable_row_widths(256, 256),
        seed=1750,
    )
    w_lds = _make_weight(
        2048,
        4096,
        block_size=256,
        group_size=256,
        dtype=torch.bfloat16,
        device="cuda",
        row_widths=_variable_row_widths(2048, 256),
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

    # 4. HIP Graph capture and replay on Split-K (256x8192) and LDS (2048x4096).
    for w_g, bias_g, in_f in ((w_sk, None, 8192), (w_lds, bias_lds, 4096)):
        decoded_g = _decode_trellis_to_int8(
            w_g.bitstreams,
            w_g.block_scales,
            w_g.scale,
            w_g.row_offsets,
            block_size=256,
            group_size=256,
            logical_dtype=torch.bfloat16,
        )
        static_x = torch.randn(1, in_f, dtype=torch.bfloat16, device="cuda") * 0.1
        static_out = torch.empty(1, w_g.shape[0], dtype=torch.bfloat16, device="cuda")
        linear(prepare_input(static_x, w_g), w_g, bias_g)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_out.copy_(linear(prepare_input(static_x, w_g), w_g, bias_g))
        for step in range(2):
            torch.manual_seed(1770 + in_f + step)
            static_x.copy_(torch.randn(1, in_f, dtype=torch.bfloat16, device="cuda") * 0.1)
            graph.replay()
            assert torch.equal(static_out, F.linear(static_x, decoded_g, bias_g))


@pytest.mark.gpu
@pytest.mark.skipif(not rdna4_available(), reason="requires supported RDNA4 GPU")
def test_gpu_rdna4_padded_grid_compile_and_hip_graph() -> None:
    out_features, in_features = 2048, 512
    weight = _make_weight(
        out_features,
        in_features,
        block_size=256,
        group_size=256,
        dtype=torch.bfloat16,
        device="cuda",
        row_widths=_variable_row_widths(out_features, 256),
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


_EMBEDDING_DEVICES = [
    "cpu",
    pytest.param("cuda", marks=[pytest.mark.gpu, _gpu]),
]


def _tensor_raw_bytes(tensor: torch.Tensor) -> bytes:
    """Serialize contiguous CPU tensor bytes without requiring NumPy."""
    contig = tensor.detach().cpu().contiguous()
    byte_offset = contig.storage_offset() * contig.element_size()
    nbytes = contig.numel() * contig.element_size()
    return bytes(contig.untyped_storage()[byte_offset : byte_offset + nbytes])


def _profile_embedding_allocations(fn: Callable[[], torch.Tensor]) -> tuple[torch.Tensor, int, int]:
    """Return ``(result, max_single_alloc_bytes, total_alloc_bytes)`` across CPU and device."""
    with (
        torch.inference_mode(),
        profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof,
    ):
        result = fn()
    events = prof.events()
    max_alloc = max(
        (max(event.self_cpu_memory_usage, event.self_device_memory_usage) for event in events),
        default=0,
    )
    total_alloc = sum(
        max(0, event.self_cpu_memory_usage) + max(0, event.self_device_memory_usage)
        for event in events
    )
    return result, max_alloc, total_alloc


def _repeat_trellis_table(base_table: ConvRotTrellisTensor, reps: int) -> ConvRotTrellisTensor:
    """Repeat a small packed Trellis table ``reps`` times into contiguous storage."""
    bitstreams = base_table.bitstreams.repeat(reps)
    base_diffs = base_table.row_offsets[1:] - base_table.row_offsets[:-1]
    row_offsets = torch.cat(
        (
            torch.zeros(1, dtype=torch.int32, device=base_table.device),
            torch.cumsum(base_diffs.repeat(reps), dim=0, dtype=torch.int32),
        )
    )
    return ConvRotTrellisTensor.from_quantized(
        bitstreams,
        base_table.block_scales.repeat(reps, 1),
        base_table.scale.repeat(reps, 1),
        row_offsets,
        block_size=base_table.block_size,
        group_size=base_table.group_size,
        logical_dtype=base_table.dtype,
    )


def _gpu_peak_memory_delta(fn: Callable[[], torch.Tensor]) -> int:
    """Measure peak CUDA/ROCm device memory delta for a single inference call."""
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    with torch.inference_mode():
        _ = fn()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - before


@pytest.mark.parametrize("device", _EMBEDDING_DEVICES)
@pytest.mark.parametrize("variable_rows", [False, True], ids=["uniform", "var-row"])
@pytest.mark.parametrize(
    ("width", "block_size", "group_size", "dtype"),
    [
        pytest.param(128, 32, 16, torch.bfloat16, id="ple-128-bf16"),
        pytest.param(160, 16, 16, torch.float16, id="ple-160-bs16-fp16"),
        pytest.param(192, 64, 16, torch.bfloat16, id="ple-192-bs64-bf16"),
        pytest.param(2048, 256, 64, torch.float32, id="embed-2048-fp32"),
    ],
)
def test_trellis_embedding_matches_dequantize(
    device: str,
    variable_rows: bool,
    width: int,
    block_size: int,
    group_size: int,
    dtype: torch.dtype,
) -> None:
    num_embeddings = 24
    row_widths = _variable_row_widths(num_embeddings, block_size) if variable_rows else None
    table = _make_weight(
        num_embeddings,
        width,
        block_size=block_size,
        group_size=group_size,
        dtype=dtype,
        device=device,
        row_widths=row_widths,
        seed=1501 + width + int(variable_rows),
    )
    embedding = torch.nn.Embedding(num_embeddings, width, padding_idx=0, device="meta")
    embedding.weight = torch.nn.Parameter(table, requires_grad=False)
    full_reference = table.dequantize()

    # Repeated, out-of-order, 3-D PLE-like, non-contiguous, int32, 0-D scalar, and empty lookups.
    ids_3d = torch.tensor(
        [[[5, 0, 5, 19], [23, 2, 11, 2]], [[7, 14, 0, 7], [1, 22, 3, 1]]],
        device=device,
        dtype=torch.int64,
    )[..., ::2]
    ids_i32 = torch.tensor([19, 3, 19, 0], device=device, dtype=torch.int32)
    ids_scalar = torch.tensor(11, device=device, dtype=torch.int64)
    ids_empty = torch.empty((2, 0), device=device, dtype=torch.int64)

    with torch.inference_mode():
        out_3d = embedding(ids_3d)
        out_i32 = F.embedding(ids_i32, table)
        out_scalar = F.embedding(ids_scalar, table)
        out_empty = F.embedding(ids_empty, table)

    assert out_3d.dtype is dtype
    assert out_3d.device == table.device
    assert torch.equal(out_3d, full_reference[ids_3d])
    assert torch.equal(out_i32, full_reference[ids_i32.long()])
    assert torch.equal(out_scalar, full_reference[ids_scalar])
    assert out_empty.shape == (2, 0, width)
    assert out_empty.dtype is dtype
    assert out_empty.device == table.device


@pytest.mark.parametrize("device", _EMBEDDING_DEVICES)
@pytest.mark.parametrize("variable_rows", [False, True], ids=["uniform", "var-row"])
def test_trellis_embedding_decodes_only_selected_rows(
    device: str,
    variable_rows: bool,
) -> None:
    """Observable allocation bounds prove lookups do not decode or copy the full table."""
    num_base = 16
    reps = 1024
    num_embeddings = num_base * reps
    width = 32
    block_size = 32
    group_size = 16
    full_int8_bytes = num_embeddings * width
    full_offsets_i64_bytes = (num_embeddings + 1) * 8

    row_widths = _variable_row_widths(num_base, block_size) if variable_rows else None
    base_table = _make_weight(
        num_base,
        width,
        block_size=block_size,
        group_size=group_size,
        dtype=torch.bfloat16,
        device=device,
        row_widths=row_widths,
        seed=1511 + int(variable_rows),
    )
    base_reference = base_table.dequantize()
    large_table = _repeat_trellis_table(base_table, reps)

    ids = torch.tensor(
        [num_embeddings - 1, 0, num_embeddings // 2 + 5, num_embeddings - 1],
        device=device,
        dtype=torch.int64,
    )
    base_ids = ids % num_base
    ids_empty = torch.empty((2, 0), device=device, dtype=torch.int64)

    # Warm up caches / JIT kernels so measured allocations reflect steady-state lookup work.
    with torch.inference_mode():
        _ = F.embedding(base_ids, base_table)
        _ = F.embedding(ids, large_table)
    if device == "cuda":
        torch.cuda.synchronize()

    actual, max_alloc, total_alloc = _profile_embedding_allocations(
        lambda: F.embedding(ids, large_table)
    )
    assert torch.equal(actual, base_reference[base_ids])
    # Stay strictly below a full row_offsets int64 copy (128 KiB) and full INT8 decode (512 KiB).
    assert max_alloc < full_offsets_i64_bytes
    assert total_alloc < full_int8_bytes

    empty_out, empty_max_alloc, empty_total_alloc = _profile_embedding_allocations(
        lambda: F.embedding(ids_empty, large_table)
    )
    assert empty_out.shape == (2, 0, width)
    assert empty_max_alloc == 0
    assert empty_total_alloc == 0

    if device == "cuda":
        peak_base = _gpu_peak_memory_delta(lambda: F.embedding(base_ids, base_table))
        peak_large = _gpu_peak_memory_delta(lambda: F.embedding(ids, large_table))
        assert peak_large - peak_base < full_offsets_i64_bytes


@pytest.mark.parametrize("variable_rows", [False, True], ids=["uniform", "var-row"])
def test_trellis_embedding_mmap_host_table_and_meta(
    tmp_path: Path,
    variable_rows: bool,
) -> None:
    num_embeddings, width, block_size, group_size = 16, 160, 16, 16
    row_widths = _variable_row_widths(num_embeddings, block_size) if variable_rows else None
    source = _make_weight(
        num_embeddings,
        width,
        block_size=block_size,
        group_size=group_size,
        dtype=torch.bfloat16,
        device="cpu",
        row_widths=row_widths,
        seed=1521 + int(variable_rows),
    )
    expected = source.dequantize()

    # Back bitstreams, block_scales, scale, and row_offsets by an mmap'd host file.
    blob_path = tmp_path / f"trellis_ple_{int(variable_rows)}.bin"
    parts: list[tuple[str, torch.Tensor]] = [
        ("bitstreams", source.bitstreams),
        ("block_scales", source.block_scales),
        ("scale", source.scale),
        ("row_offsets", source.row_offsets),
    ]

    offsets: dict[str, tuple[int, int, tuple[int, ...], torch.dtype]] = {}
    with blob_path.open("wb") as fh:
        for name, tensor in parts:
            pos = (fh.tell() + 15) & ~15
            if pos > fh.tell():
                fh.write(b"\x00" * (pos - fh.tell()))
            raw = _tensor_raw_bytes(tensor)
            fh.write(raw)
            offsets[name] = (pos, len(raw), tuple(tensor.shape), tensor.dtype)

    with blob_path.open("r+b") as fh, mmap.mmap(fh.fileno(), 0) as mm:
        views: dict[str, torch.Tensor] = {}
        for name, (pos, nbytes, shape, dt) in offsets.items():
            views[name] = torch.frombuffer(mm, dtype=dt, count=nbytes // dt.itemsize, offset=pos)
            views[name] = views[name].view(shape)
        mmap_table = ConvRotTrellisTensor.from_quantized(
            views["bitstreams"],
            views["block_scales"],
            views["scale"],
            views["row_offsets"],
            block_size=block_size,
            group_size=group_size,
            logical_dtype=torch.bfloat16,
        )
        assert mmap_table.bitstreams.data_ptr() == views["bitstreams"].data_ptr()
        ids = torch.tensor([[15, 0, 7, 15]], dtype=torch.int64)
        with torch.inference_mode():
            actual = F.embedding(ids, mmap_table)
        assert torch.equal(actual, expected[ids])
        # Release tensor views before closing mmap.
        del mmap_table, views

    # Meta device lookup preserves shape and dtype without allocating values.
    meta_table = source.to("meta")
    meta_ids = torch.empty((2, 5, 16), dtype=torch.int64, device="meta")
    meta_out = F.embedding(meta_ids, meta_table)
    assert meta_out.device.type == "meta"
    assert meta_out.shape == (2, 5, 16, width)
    assert meta_out.dtype is torch.bfloat16


@pytest.mark.parametrize("variable_rows", [False, True], ids=["uniform", "var-row"])
def test_trellis_embedding_compiled_cpu_matches_eager(variable_rows: bool) -> None:
    torch.compiler.reset()
    row_widths = _variable_row_widths(16, 32) if variable_rows else None
    table = _make_weight(
        16,
        128,
        block_size=32,
        group_size=16,
        dtype=torch.bfloat16,
        device="cpu",
        row_widths=row_widths,
        seed=1531 + int(variable_rows),
    )

    def lookup(indices: torch.Tensor) -> torch.Tensor:
        return F.embedding(indices, table)

    counter = CompileCounterWithBackend("aot_eager")
    compiled = torch.compile(lookup, backend=counter, fullgraph=True, dynamic=True)
    with torch.no_grad():
        for ids in (
            torch.tensor([[3, 12, 3, 0, 5], [15, 7, 1, 9, 2]], dtype=torch.int64),
            torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=torch.int64),
        ):
            assert torch.equal(compiled(ids), table.dequantize()[ids])
    assert counter.frame_count == 1


@pytest.mark.gpu
@_gpu
@pytest.mark.parametrize("variable_rows", [False, True], ids=["uniform", "var-row"])
def test_trellis_embedding_gpu_compile_cudagraph_and_noncurrent_device(
    variable_rows: bool,
) -> None:
    torch.compiler.reset()
    row_widths = _variable_row_widths(20, 32) if variable_rows else None
    table = _make_weight(
        20,
        160,
        block_size=32,
        group_size=16,
        dtype=torch.bfloat16,
        device="cuda",
        row_widths=row_widths,
        seed=1541 + int(variable_rows),
    )
    ids = torch.tensor([[19, 4, 19, 0], [8, 2, 15, 8]], device="cuda", dtype=torch.int64)
    ids_alt = torch.tensor([[1, 3, 5], [7, 9, 11], [13, 15, 17]], device="cuda", dtype=torch.int64)
    full_ref = table.dequantize()

    def lookup(indices: torch.Tensor) -> torch.Tensor:
        return F.embedding(indices, table)

    counter = CompileCounterWithBackend("inductor")
    compiled = torch.compile(lookup, backend=counter, fullgraph=True, dynamic=True)
    with torch.inference_mode():
        assert torch.equal(compiled(ids), full_ref[ids])
        assert torch.equal(compiled(ids_alt), full_ref[ids_alt])
        assert counter.frame_count == 1

        # CUDA Graph capture and replay with fresh indices.
        static_ids = ids.clone()
        _ = F.embedding(static_ids, table)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            cg_out = F.embedding(static_ids, table)
        replay_ids = torch.tensor([[1, 18, 6, 1], [17, 0, 9, 12]], device="cuda", dtype=torch.int64)
        static_ids.copy_(replay_ids)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(cg_out, full_ref[replay_ids])

    if torch.cuda.device_count() >= 2:
        with torch.cuda.device(0):
            target_device = torch.device("cuda", 1)
            table_d1 = _make_weight(
                16,
                128,
                block_size=32,
                group_size=16,
                dtype=torch.bfloat16,
                device=target_device,
                row_widths=_variable_row_widths(16, 32) if variable_rows else None,
                seed=1551 + int(variable_rows),
            )
            ids_d1 = torch.tensor([[15, 2, 15, 0]], device=target_device, dtype=torch.int64)
            out_d1 = F.embedding(ids_d1, table_d1)
            assert torch.cuda.current_device() == 0
            assert out_d1.device == target_device
            assert torch.equal(out_d1, table_d1.dequantize()[ids_d1])


def test_trellis_embedding_rejects_invalid_weights_and_indices() -> None:
    table = _make_weight(8, 128, block_size=32, group_size=16)
    with pytest.raises(NotImplementedError, match="transposed"):
        F.embedding(torch.tensor([0, 1]), table.t())
    with pytest.raises(NotImplementedError, match="embedding_renorm"):
        F.embedding(torch.tensor([0, 1]), table, max_norm=1.0)
    with pytest.raises(IndexError):
        F.embedding(torch.tensor([-1]), table)
    with pytest.raises(IndexError):
        F.embedding(torch.tensor([8]), table)
    if torch.cuda.is_available():
        with pytest.raises(RuntimeError):
            F.embedding(torch.tensor([0, 1], device="cuda"), table)


def test_forward_mode_ad_rejected_on_trellis_linear_entry_points() -> None:
    weight = _make_weight(8, 256, block_size=128, group_size=64, dtype=torch.bfloat16)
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
    w0 = _make_weight(8, 256, block_size=128, group_size=64, dtype=torch.bfloat16, seed=1601)
    w1 = _make_weight(12, 256, block_size=128, group_size=64, dtype=torch.bfloat16, seed=1602)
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
