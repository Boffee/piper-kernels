"""Tests for ``ConvRotTrellisTensor`` and hybrid ``F.linear`` execution."""

from __future__ import annotations

import io
import math
import mmap
import re
import sys
from collections.abc import Callable
from pathlib import Path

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
from torch.nn import functional as F  # noqa: N812
from torch.profiler import ProfilerActivity, profile
from triton.backends.compiler import GPUTarget

from piper_kernels import compile_options
from piper_kernels.linear.convrot import convrot_int8_linear
from piper_kernels.linear.convrot.trellis import convrot_trellis_linear
from piper_kernels.linear.convrot.trellis import reference as trellis_reference
from piper_kernels.linear.convrot.trellis._compile import compile_trellis_kernels
from piper_kernels.linear.convrot.trellis.triton import linear as triton_trellis_linear
from piper_kernels.linear.convrot.trellis.triton import linear_a16
from piper_kernels.trellis import TrellisHessian, TrellisLayout, TrellisStorage, resolve_layout
from piper_kernels.weights.convrot.int8 import ConvRotInt8Tensor
from piper_kernels.weights.convrot.trellis import ConvRotTrellisTensor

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
    *,
    block_size: int,
    group_size: int,
    logical_dtype: torch.dtype = torch.bfloat16,
    row_offsets: torch.Tensor | None = None,
) -> ConvRotInt8Tensor:
    trellis = ConvRotTrellisTensor.from_quantized(
        bitstreams,
        block_scales,
        scale,
        block_size=block_size,
        group_size=group_size,
        logical_dtype=logical_dtype,
        row_offsets=row_offsets,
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
    pytest.param(GPUTarget("cuda", 75, 32), id="cuda-75"),
    pytest.param(GPUTarget("cuda", 80, 32), id="cuda-80"),
    pytest.param(GPUTarget("cuda", 120, 32), id="cuda-120"),
    _hip_target_param("gfx942", 64),
    _hip_target_param("gfx1201", 32),
]

_SECONDARY_ISA_TARGETS = [
    pytest.param(GPUTarget("cuda", 86, 32), id="cuda-86"),
    pytest.param(GPUTarget("cuda", 89, 32), id="cuda-89"),
    _hip_target_param("gfx1100", 32),
    _hip_target_param("gfx1151", 32),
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
    bits_per_weight: float = 4.5,
    bytes_per_block: int | None = None,
    row_widths: list[int] | None = None,
    seed: int = 101,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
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
        bitstreams = torch.randint(
            0,
            256,
            (blocks_per_row * sum(row_widths),),
            dtype=torch.uint8,
            generator=generator,
        )
        return bitstreams, block_scales, scale, offsets

    if bytes_per_block is None:
        bytes_per_block = resolve_layout(block_size, bits_per_weight).bytes_per_block
    TrellisLayout.from_storage(block_size, bytes_per_block)
    bitstreams = torch.randint(
        0,
        256,
        (out_features, blocks_per_row, bytes_per_block),
        dtype=torch.uint8,
        generator=generator,
    )
    return bitstreams, block_scales, scale, None


def _make_weight(
    out_features: int,
    in_features: int,
    *,
    block_size: int = 256,
    group_size: int = 256,
    dtype: torch.dtype = torch.bfloat16,
    device: str | torch.device = "cpu",
    bits_per_weight: float = 4.5,
    bytes_per_block: int | None = None,
    row_widths: list[int] | None = None,
    seed: int = 101,
) -> ConvRotTrellisTensor:
    bitstreams, block_scales, scale, offsets = _make_trellis_inputs(
        out_features,
        in_features,
        block_size=block_size,
        bits_per_weight=bits_per_weight,
        bytes_per_block=bytes_per_block,
        row_widths=row_widths,
        seed=seed,
    )
    return ConvRotTrellisTensor.from_quantized(
        bitstreams.to(device),
        block_scales.to(device),
        scale.to(device),
        block_size=block_size,
        group_size=group_size,
        logical_dtype=dtype,
        row_offsets=None if offsets is None else offsets.to(device),
    )


def _variable_row_widths(
    out_features: int, block_size: int, *, max_bytes: int | None = None
) -> list[int]:
    lo = ((2 * block_size + 31) // 32) * 4
    hi = ((6 * block_size) // 32) * 4
    if max_bytes is not None:
        hi = max(lo, min(hi, (max_bytes // 4) * 4))
    mid = (((lo + hi) // 2) // 4) * 4
    near_hi = max(lo, hi - 4)
    choices = (lo, mid, near_hi, hi)
    return [choices[idx % len(choices)] for idx in range(out_features)]


# ---------------------------------------------------------------------------
# Subclass, validation, views, meta/FakeTensor, and portable CPU contracts
# ---------------------------------------------------------------------------


def test_from_quantized_reuses_contiguous_storage_and_canonicalizes_strided() -> None:
    bitstreams, block_scales, scale, _ = _make_trellis_inputs(8, 256, block_size=128)
    flat_scale = scale.view(-1)
    reused = ConvRotTrellisTensor.from_quantized(
        bitstreams,
        block_scales,
        flat_scale,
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

    offsets = _row_offsets_from_widths(_variable_row_widths(8, 128))
    var_bs = torch.randint(0, 256, (2 * int(offsets[-1].item()),), dtype=torch.uint8)
    var_reused = ConvRotTrellisTensor.from_quantized(
        var_bs, block_scales, flat_scale, block_size=128, group_size=64, row_offsets=offsets
    )
    assert var_reused.bitstreams.data_ptr() == var_bs.data_ptr()
    assert var_reused.row_offsets is not None
    assert var_reused.row_offsets.data_ptr() == offsets.data_ptr()

    strided_bs = torch.stack((bitstreams, bitstreams), dim=-1)[..., 0]
    strided_sc = block_scales.t().contiguous().t()
    strided_scale = torch.stack((flat_scale, flat_scale), dim=1)[:, 0]
    assert not strided_bs.is_contiguous()
    assert not strided_scale.is_contiguous()
    canon = ConvRotTrellisTensor.from_quantized(
        strided_bs, strided_sc, strided_scale, block_size=128, group_size=64
    )
    assert canon.bitstreams.is_contiguous()
    assert canon.block_scales.is_contiguous()
    assert canon.scale.is_contiguous()
    assert torch.equal(canon.dequantize(torch.float32), reused.dequantize(torch.float32))


def test_from_storage_and_from_hp_cpu_rejection() -> None:
    bitstreams, block_scales, scale, _ = _make_trellis_inputs(4, 256, block_size=256)
    storage = TrellisStorage(bitstreams, block_scales, scale, block_size=256)
    wrapped = ConvRotTrellisTensor.from_trellis_storage(
        storage, group_size=64, logical_dtype=torch.float32
    )
    assert wrapped.shape == (4, 256)
    assert wrapped.dtype is torch.float32
    assert wrapped.bitstreams.data_ptr() == bitstreams.data_ptr()

    with pytest.raises(ValueError, match="NVIDIA CUDA device"):
        ConvRotTrellisTensor.from_hp(
            torch.randn(4, 256, dtype=torch.bfloat16), group_size=64, bits_per_weight=4.5
        )
    with pytest.raises(ValueError, match="hessian_damping requires hessian"):
        ConvRotTrellisTensor.from_hp(
            torch.randn(4, 256, dtype=torch.bfloat16),
            group_size=64,
            bits_per_weight=4.5,
            hessian_damping=0.01,
        )


@pytest.mark.gpu
@_nvidia
def test_gpu_from_hp_forwards_hessian() -> None:
    torch.manual_seed(995)
    weight = (torch.randn(16, 512, dtype=torch.bfloat16, device="cuda") * 0.02).contiguous()
    hessian = torch.eye(512, device="cuda") + 0.25
    factor = TrellisHessian.from_hessian(hessian, group_size=256)
    direct = ConvRotTrellisTensor.from_hp(
        weight, group_size=256, bits_per_weight=3.0, hessian=factor
    )
    storage = TrellisStorage.from_hp(weight, group_size=256, bits_per_weight=3.0, hessian=factor)
    assert torch.equal(direct.bitstreams, storage.bitstreams)
    assert torch.equal(direct.block_scales, storage.block_scales)
    assert torch.equal(direct.scale, storage.scale)
    x = torch.randn(4, 512, dtype=torch.bfloat16, device="cuda") * 0.1
    rtol, atol = _tolerance(torch.bfloat16)
    torch.testing.assert_close(
        F.linear(x, direct), F.linear(x, direct.dequantize()), rtol=rtol, atol=atol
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
        lambda: convrot_int8_linear(
            torch.randn(2, 512, dtype=torch.bfloat16), weight, activation_fn="swiglu"
        ),
    ):
        with pytest.raises(NotImplementedError):
            call()


def test_boundary_validation_and_autograd_rejection() -> None:
    bitstreams, block_scales, scale, _ = _make_trellis_inputs(4, 256, block_size=128)

    with pytest.raises(ValueError, match="group size"):
        ConvRotTrellisTensor.from_quantized(
            bitstreams, block_scales, scale, block_size=128, group_size=32
        )
    with pytest.raises(ValueError, match="divisible by group size"):
        ConvRotTrellisTensor.from_quantized(
            bitstreams[:, :1], block_scales[:, :1], scale, block_size=128, group_size=256
        )
    with pytest.raises(ValueError, match="logical dtype"):
        ConvRotTrellisTensor.from_quantized(
            bitstreams, block_scales, scale, block_size=128, group_size=64, logical_dtype=torch.int8
        )
    with pytest.raises(ValueError, match="share a device"):
        ConvRotTrellisTensor.from_quantized(
            bitstreams.to("meta"), block_scales, scale, block_size=128, group_size=64
        )
    with pytest.raises(ValueError, match="must be contiguous"):
        ConvRotTrellisTensor(
            torch.stack((bitstreams, bitstreams), dim=-1)[..., 0],
            block_scales,
            scale,
            block_size=128,
            group_size=64,
        )

    weight = ConvRotTrellisTensor.from_quantized(
        bitstreams, block_scales, scale, block_size=128, group_size=64, logical_dtype=torch.bfloat16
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
        bitstreams, block_scales, grad_scale, block_size=128, group_size=64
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
    [(256, 256, 64), (224, 448, 16), (16, 64, 16)],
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
        x = torch.randn(input_shape, dtype=dtype)
        actual = trellis_reference.linear_a16(
            x,
            weight.bitstreams,
            weight.block_scales,
            weight.scale,
            weight.row_offsets,
            bias,
            block_size,
            group_size,
        )
        expected = F.linear(x.float(), weight.dequantize(torch.float32), bias).to(dtype)
        rtol, atol = _tolerance(dtype)
        torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)

    # Empty dimensions
    assert trellis_reference.linear_a16(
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
        trellis_reference.linear_a16(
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
def test_trellis_swiglu_ffn_compile_skips_int8_fx_passes() -> None:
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
        options=capture.wrap_options(compile_options(attention=True)),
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


def test_public_convrot_trellis_linear_contract_and_cpu_rejection() -> None:
    int8_weight = ConvRotInt8Tensor.from_quantized(
        torch.ones(8, 64, dtype=torch.int8),
        torch.ones(8, 1, dtype=torch.float32),
        group_size=16,
        logical_dtype=torch.bfloat16,
    )
    x = torch.randn(2, 64, dtype=torch.bfloat16)
    with pytest.raises(TypeError, match="ConvRotTrellisTensor"):
        convrot_trellis_linear(x, int8_weight)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="ConvRotTrellisTensor"):
        convrot_trellis_linear(x, torch.randn(8, 64, dtype=torch.bfloat16))  # type: ignore[arg-type]

    torch.manual_seed(149)
    bs = torch.randint(0, 256, (8, 4, 8), dtype=torch.uint8)
    sc = torch.full((8, 4), 0x80, dtype=torch.uint8)
    scale = torch.full((8, 1), 0.05, dtype=torch.float32)
    weight = ConvRotTrellisTensor.from_quantized(
        bs, sc, scale, block_size=16, group_size=16, logical_dtype=torch.bfloat16
    )
    x3 = torch.randn(3, 64, dtype=torch.bfloat16)
    bias = torch.randn(8, dtype=torch.float32)
    for call in (
        lambda: convrot_trellis_linear(x3, weight, bias),
        lambda: F.linear(x3, weight, bias),
        lambda: convrot_int8_linear(x3, weight, bias),
    ):
        with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
            call()
    expected = trellis_reference.linear_a16(x3, bs, sc, scale, None, bias, 16, 16)
    assert expected.shape == (3, 8)


def _assert_gluon_w8a8_contract(
    sched: object, rows: int, out_features: int, block_size: int
) -> None:
    assert sched is not None
    assert sched.block_m > 0  # type: ignore[attr-defined]
    assert sched.block_n > 0  # type: ignore[attr-defined]
    assert sched.block_k in (64, 128)  # type: ignore[attr-defined]
    assert block_size % sched.block_k == 0  # type: ignore[attr-defined]
    assert block_size // sched.block_k in (1, 2, 3)  # type: ignore[attr-defined]
    assert sched.warps_m > 0  # type: ignore[attr-defined]
    assert sched.warps_n > 0  # type: ignore[attr-defined]
    assert sched.num_warps == sched.warps_m * sched.warps_n  # type: ignore[attr-defined]
    assert sched.split_k >= 1  # type: ignore[attr-defined]
    assert (sched.split_k & (sched.split_k - 1)) == 0  # type: ignore[attr-defined]
    assert sched.split_k * rows * out_features * 4 <= 32 * 1024 * 1024  # type: ignore[attr-defined]
    padded_rows = ((rows + sched.block_m - 1) // sched.block_m) * sched.block_m  # type: ignore[attr-defined]
    assert ((sched.split_k - 1) * rows + padded_rows) * out_features < 2**31  # type: ignore[attr-defined]


def _assert_w8a8_gemv_contract(sched: object, rows: int, out_features: int) -> None:
    assert sched is not None
    assert sched.block_m >= rows  # type: ignore[attr-defined]
    assert sched.block_n > 0  # type: ignore[attr-defined]
    assert sched.block_k > 0  # type: ignore[attr-defined]
    assert sched.num_warps > 0  # type: ignore[attr-defined]
    assert (sched.num_warps & (sched.num_warps - 1)) == 0  # type: ignore[attr-defined]
    assert sched.rows_per_warp > 0  # type: ignore[attr-defined]
    assert sched.block_n == sched.num_warps * sched.rows_per_warp  # type: ignore[attr-defined]
    assert sched.split_k >= 1  # type: ignore[attr-defined]
    assert (sched.split_k & (sched.split_k - 1)) == 0  # type: ignore[attr-defined]
    assert sched.split_k * rows * out_features * 4 <= 32 * 1024 * 1024  # type: ignore[attr-defined]


def test_sm12x_gluon_w8a8_policy_is_bounded() -> None:
    from piper_kernels._triton.targets import AcceleratorTarget  # noqa: PLC0415
    from piper_kernels.linear.convrot.trellis._nvidia import (  # noqa: PLC0415
        policy as nvidia_policy,
    )

    assert nvidia_policy.NVIDIA_W8A8_GEMV_MAX_ROWS == 8
    assert nvidia_policy.NVIDIA_GLUON_W8A8_MAX_ROWS == 256

    def _check_gemv(accel: AcceleratorTarget, cc: int) -> None:
        for rows in (1, 2, 3, 4, 5, 8):
            for block_size, in_features, bpb in (
                (64, 4096, 36),
                (128, 4096, 96),
                (192, 4608, 108),
                (256, 4096, 64),
                (256, 4096, 144),
                (256, 14336, 192),
            ):
                for dtype in (torch.float16, torch.bfloat16, torch.float32):
                    for out_features in (1024, 4096, 14336):
                        for var_rows in (False, True):
                            sched = nvidia_policy.select_w8a8_gemv_schedule(
                                accel,
                                170,
                                rows,
                                out_features=out_features,
                                in_features=in_features,
                                block_size=block_size,
                                bytes_per_block=0 if var_rows else bpb,
                                input_dtype=dtype,
                                variable_rows=var_rows,
                            )
                            _assert_w8a8_gemv_contract(sched, rows, out_features)
                            if cc < 120:
                                assert sched is not None
                                assert sched.maxnreg is None

        for rows, out_f, in_f, bs, bpb, dtype, var_rows in (
            (0, 4096, 4096, 256, 144, torch.bfloat16, False),
            (9, 4096, 4096, 256, 144, torch.bfloat16, False),
            (9, 4096, 4096, 256, 0, torch.bfloat16, True),
            (2, 4096, 4480, 224, 128, torch.bfloat16, False),
            (2, 4096, 4480, 224, 0, torch.bfloat16, True),
            (2, 4096, 4096, 256, 146, torch.bfloat16, False),
            (4, 4096, 2**30, 256, 144, torch.bfloat16, False),
        ):
            assert (
                nvidia_policy.select_w8a8_gemv_schedule(
                    accel,
                    170,
                    rows,
                    out_features=out_f,
                    in_features=in_f,
                    block_size=bs,
                    bytes_per_block=bpb,
                    input_dtype=dtype,
                    variable_rows=var_rows,
                )
                is None
            )

    def _check_gluon(accel: AcceleratorTarget) -> None:
        for rows in (9, 16, 32, 64, 96, 128):
            for block_size, in_features, bpb in (
                (64, 4096, 36),
                (128, 4096, 96),
                (192, 4608, 108),
                (256, 4096, 144),
                (256, 14336, 192),
            ):
                for out_features in (4096, 14336):
                    if out_features == 14336 and in_features == 14336:
                        continue
                    for var_rows in (False, True):
                        sched = nvidia_policy.select_gluon_w8a8_schedule(
                            accel,
                            170,
                            rows,
                            out_features=out_features,
                            in_features=in_features,
                            block_size=block_size,
                            bytes_per_block=0 if var_rows else bpb,
                            variable_rows=var_rows,
                        )
                        _assert_gluon_w8a8_contract(sched, rows, out_features, block_size)

        for rows in (129, 192, 256):
            for bpb in (144, 192):
                for out_features, in_features in ((4096, 4096), (4096, 14336), (14336, 4096)):
                    for var_rows in (False, True):
                        sched = nvidia_policy.select_gluon_w8a8_schedule(
                            accel,
                            170,
                            rows,
                            out_features=out_features,
                            in_features=in_features,
                            block_size=256,
                            bytes_per_block=0 if var_rows else bpb,
                            variable_rows=var_rows,
                        )
                        _assert_gluon_w8a8_contract(sched, rows, out_features, 256)

        for rows, out_f, in_f, bs, bpb, var_rows in (
            (8, 4096, 4096, 256, 144, False),
            (8, 4096, 4096, 256, 0, True),
            (257, 4096, 4096, 256, 144, False),
            (257, 4096, 4096, 256, 0, True),
            (129, 14336, 4096, 64, 36, False),
            (129, 14336, 4096, 128, 96, False),
            (129, 14336, 4224, 192, 108, False),
            (16, 4096, 4480, 320, 184, False),
            (16, 4096, 4480, 224, 0, True),
            (129, 8, 8_388_608, 256, 144, False),
        ):
            assert (
                nvidia_policy.select_gluon_w8a8_schedule(
                    accel,
                    170,
                    rows,
                    out_features=out_f,
                    in_features=in_f,
                    block_size=bs,
                    bytes_per_block=bpb,
                    variable_rows=var_rows,
                )
                is None
            )

    for cc in (80, 86, 89, 90, 120, 121):
        accel = AcceleratorTarget("cuda", f"sm{cc}")
        _check_gemv(accel, cc)
        _check_gluon(accel)

    for cc_other, sms in ((75, 68),):
        other = AcceleratorTarget("cuda", f"sm{cc_other}")
        assert (
            nvidia_policy.select_w8a8_gemv_schedule(
                other,
                sms,
                2,
                out_features=4096,
                in_features=4096,
                block_size=256,
                bytes_per_block=144,
                input_dtype=torch.bfloat16,
                variable_rows=False,
            )
            is None
        )
        assert (
            nvidia_policy.select_gluon_w8a8_schedule(
                other,
                sms,
                16,
                out_features=4096,
                in_features=4096,
                block_size=256,
                bytes_per_block=144,
                variable_rows=False,
            )
            is None
        )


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
    widths_dst = [48, 72, 96, 60, 72, 84, 72]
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
        (dst_var, ValueError),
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
    expect_splitk: bool,
    **kwargs: object,
) -> dict[str, triton.compiler.CompiledKernel]:
    spills_by_hash, compile_fn = capture_cuda_spill_stores()
    kernels = compile_trellis_kernels(target, compile_fn=compile_fn, **kwargs)  # type: ignore[arg-type]
    assert "gemv" in kernels
    assert ("reduce" in kernels) is expect_splitk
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
            if name == "gemv":
                is_rdna4 = target.arch in ("gfx1200", "gfx1201")
                assert ("v_sad_u8" in amdgcn) == is_rdna4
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
        "variable_rows",
        "input_dtype",
        "bias_dtype",
        "expect_splitk",
    ),
    [
        (1, 4096, 4096, 256, False, torch.bfloat16, None, False),
        (4, 4096, 2688, 224, True, torch.bfloat16, torch.bfloat16, False),
        (8, 4096, 4096, 256, False, torch.float16, torch.float16, False),
        (1, 64, 65536, 256, True, torch.bfloat16, None, True),
    ],
    ids=["m1-pow2-uniform", "m4-nonpow2-var", "m8-fp16-bias", "m1-splitk-var-nobias"],
)
def test_trellis_gemv_compiles_without_spills_primary_targets(
    target: GPUTarget,
    rows: int,
    out_features: int,
    input_features: int,
    block_size: int,
    variable_rows: bool,
    input_dtype: torch.dtype,
    bias_dtype: torch.dtype | None,
    expect_splitk: bool,
) -> None:
    _compile_and_assert_zero_spills(
        target,
        expect_splitk=expect_splitk,
        rows=rows,
        out_features=out_features,
        input_features=input_features,
        block_size=block_size,
        input_dtype=input_dtype,
        bias_dtype=bias_dtype,
        variable_rows=variable_rows,
        num_sms=64,
    )


@pytest.mark.parametrize("target", _SECONDARY_ISA_TARGETS)
def test_trellis_gemv_compiles_without_spills_secondary_targets(target: GPUTarget) -> None:
    _compile_and_assert_zero_spills(
        target,
        expect_splitk=True,
        rows=8,
        out_features=64,
        input_features=65408,  # 292 * 224
        block_size=224,
        input_dtype=torch.bfloat16,
        bias_dtype=torch.bfloat16,
        variable_rows=True,
        num_sms=64,
    )


@pytest.mark.parametrize(
    (
        "rows",
        "out_features",
        "input_features",
        "block_size",
        "bytes_per_block",
        "variable_rows",
        "expect_splitk",
    ),
    [
        (1, 14336, 4096, 256, 144, False, False),
        (1, 512, 4096, 256, 144, False, False),
        (1, 1024, 4096, 256, 144, False, False),
        (2, 4096, 4096, 256, 144, False, True),
        (1, 4096, 4096, 256, 192, False, True),
        (4, 4096, 2688, 224, None, True, False),
        (8, 4096, 14336, 256, 144, False, True),
        (8, 64, 65536, 256, 144, False, True),
        (1, 4096, 4096, 128, 72, False, True),
        (4, 1024, 512, 64, 36, False, False),
        (17, 64, 256, 128, None, True, False),
        (1, 77, 512, 256, 144, False, False),
        (1, 256, 256, 16, 12, False, False),
        (1, 64, 400, 200, None, False, False),
        (1, 64, 400, 200, None, True, False),
    ],
    ids=[
        "m1-14336x4096-u2",
        "m1-512x4096-no-splitk",
        "m1-1024x4096-w8a8-splitk",
        "m2-4096x4096-u2-splitk",
        "m1-4096x4096-6bpw-3word-splitk",
        "m4-bs224-var-3word",
        "m8-4096x14336-splitk",
        "m8-64x65536-splitk",
        "m1-bs128-splitk",
        "m4-bs64",
        "m17-direct-a16",
        "m1-odd-n",
        "m1-bs16",
        "m1-bs200-default-layout",
        "m1-bs200-var-default-layout",
    ],
)
def test_trellis_sm120_regimes_compile_without_spills(
    rows: int,
    out_features: int,
    input_features: int,
    block_size: int,
    bytes_per_block: int | None,
    variable_rows: bool,
    expect_splitk: bool,
) -> None:
    kernels = _compile_and_assert_zero_spills(
        GPUTarget("cuda", 120, 32),
        expect_splitk=expect_splitk,
        rows=rows,
        out_features=out_features,
        input_features=input_features,
        block_size=block_size,
        input_dtype=torch.bfloat16,
        bias_dtype=torch.bfloat16,
        variable_rows=variable_rows,
        bytes_per_block=bytes_per_block,
        num_sms=170,
    )
    ptx = kernels["gemv"].asm["ptx"]
    assert "dp4a.s32.u32" in ptx
    if not variable_rows:
        assert "shf.r.clamp.b32" in ptx
        assert "bfe.u32" in ptx
    if (
        block_size == triton.next_power_of_2(block_size)
        and block_size % 4 == 0
        and input_features % 4 == 0
    ):
        assert "ld.global.v4.b32" in ptx


@pytest.mark.skipif(sys.platform != "linux", reason="HIP compiler is Linux-only")
@pytest.mark.parametrize(
    (
        "rows",
        "out_features",
        "input_features",
        "block_size",
        "bytes_per_block",
        "variable_rows",
        "expect_splitk",
    ),
    [
        (1, 14336, 4096, 256, 144, False, False),
        (2, 4096, 4096, 256, 144, False, False),
        (4, 4096, 2688, 224, None, True, False),
        (8, 4096, 14336, 256, 144, False, False),
        (8, 64, 65408, 224, None, True, True),
        (4, 77, 400, 200, None, False, False),
        (4, 77, 400, 200, None, True, False),
        (4, 77, 54, 18, 12, False, False),
    ],
    ids=[
        "m1-14336x4096",
        "m2-4096x4096-bn2",
        "m4-bs224-bn2-var-w2",
        "m8-4096x14336-bn2",
        "m8-64x65408-bn2-splitk",
        "m4-odd-n-bs200-uniform",
        "m4-odd-n-bs200-var",
        "m4-odd-n-bs18-tail-xmul4-false",
    ],
)
def test_trellis_rdna4_regimes_compile_without_spills(
    rows: int,
    out_features: int,
    input_features: int,
    block_size: int,
    bytes_per_block: int | None,
    variable_rows: bool,
    expect_splitk: bool,
) -> None:
    kernels = _compile_and_assert_zero_spills(
        GPUTarget("hip", "gfx1201", 32),
        expect_splitk=expect_splitk,
        rows=rows,
        out_features=out_features,
        input_features=input_features,
        block_size=block_size,
        input_dtype=torch.bfloat16,
        bias_dtype=torch.bfloat16,
        variable_rows=variable_rows,
        bytes_per_block=bytes_per_block,
        num_sms=32,
    )
    amdgcn = kernels["gemv"].asm["amdgcn"]
    assert "v_sad_u8" in amdgcn
    assert "v_mul_u32_u24" in amdgcn
    if not variable_rows:
        assert "v_alignbit_b32" in amdgcn
        assert "v_bfe_u32" in amdgcn
    lds = re.search(r"\.group_segment_fixed_size:\s*(\d+)", amdgcn)
    assert lds is not None
    assert int(lds.group(1)) == 0


@pytest.mark.skipif(sys.platform != "linux", reason="HIP compiler is Linux-only")
@pytest.mark.parametrize("arch", ["gfx1200", "gfx1201"])
@pytest.mark.parametrize(
    ("rows", "block_size", "bytes_per_block", "variable_rows", "input_dtype", "bias_dtype"),
    [
        (9, 64, 36, False, torch.bfloat16, None),
        (16, 128, 96, False, torch.float16, torch.float16),
        (16, 256, 64, False, torch.bfloat16, None),
        (16, 256, 132, False, torch.bfloat16, None),
        (16, 256, 148, True, torch.bfloat16, None),
        (24, 192, 112, False, torch.float32, torch.float32),
        (32, 256, 192, False, torch.bfloat16, torch.float32),
        (32, 256, 148, True, torch.float16, torch.float16),
        (48, 256, 148, False, torch.float16, None),
        (64, 128, 72, False, torch.bfloat16, torch.bfloat16),
        (128, 256, 192, False, torch.bfloat16, torch.bfloat16),
        (128, 256, 148, True, torch.bfloat16, torch.bfloat16),
        (256, 128, 72, False, torch.float16, None),
        (256, 256, 148, True, torch.bfloat16, None),
        (512, 256, 148, False, torch.bfloat16, torch.bfloat16),
        (512, 256, 148, True, torch.bfloat16, torch.bfloat16),
        (512, 192, 112, True, torch.float16, None),
    ],
    ids=[
        "m9-bs64-bf16-nobias",
        "m16-bs128-6bpw-fp16",
        "m16-bs256-2bpw-bf16-nobias",
        "m16-bs256-oddwpb-bf16-nobias",
        "m16-bs256-var-bf16-nobias",
        "m24-bs192-fp32",
        "m32-bs256-6bpw-bf16-fp32bias",
        "m32-bs256-var-fp16",
        "m48-bs256-fp16-nobias",
        "m64-bs128-bf16",
        "m128-bs256-6bpw-bf16",
        "m128-bs256-var-bf16",
        "m256-bs128-fp16-nobias",
        "m256-bs256-var-bf16-nobias",
        "m512-bs256-bf16",
        "m512-bs256-var-bf16",
        "m512-bs192-var-fp16-nobias",
    ],
)
def test_trellis_rdna4_gluon_w8a8_compiles_without_spills(
    arch: str,
    rows: int,
    block_size: int,
    bytes_per_block: int,
    variable_rows: bool,
    input_dtype: torch.dtype,
    bias_dtype: torch.dtype | None,
) -> None:
    kernels = _compile_and_assert_zero_spills(
        GPUTarget("hip", arch, 32),
        expect_splitk=False,
        rows=rows,
        out_features=128,
        input_features=block_size * 4,
        block_size=block_size,
        input_dtype=input_dtype,
        bias_dtype=bias_dtype,
        variable_rows=variable_rows,
        bytes_per_block=bytes_per_block,
        num_sms=32,
    )
    assert "gluon_w8a8" in kernels
    amdgcn = kernels["gluon_w8a8"].asm["amdgcn"]
    sgpr_spill = re.search(r"\.sgpr_spill_count:\s*(\d+)", amdgcn)
    assert sgpr_spill is not None, f"missing .sgpr_spill_count in {arch} gluon_w8a8"
    assert int(sgpr_spill.group(1)) == 0, f"{arch} gluon_w8a8 spilled {sgpr_spill.group(1)} SGPRs"
    assert "v_wmma_i32_16x16x16_iu8" in amdgcn
    assert "v_mul_u32_u24" in amdgcn
    assert "v_sad_u8" in amdgcn
    assert "v_mad_i32_i24" in amdgcn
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
        "bytes_per_block",
        "variable_rows",
        "input_dtype",
        "bias_dtype",
        "expect_gluon_splitk",
    ),
    [
        (8, 4096, 4096, 256, 148, True, torch.bfloat16, torch.bfloat16, False),
        (16, 2048, 14336, 256, 148, False, torch.bfloat16, torch.bfloat16, True),
        (16, 2048, 14336, 256, 192, False, torch.float16, None, True),
        (16, 2048, 14336, 256, 148, True, torch.bfloat16, torch.bfloat16, True),
        (32, 2048, 14336, 128, 72, False, torch.bfloat16, torch.bfloat16, True),
        (32, 2048, 14336, 256, 192, False, torch.float32, torch.float32, True),
        (256, 8192, 4096, 256, 192, False, torch.bfloat16, torch.bfloat16, False),
        (512, 8192, 4096, 256, 148, True, torch.bfloat16, torch.bfloat16, False),
    ],
    ids=[
        "m8-var-n-ge-k-bf16",
        "m16-splitk-bk256-w1-bf16",
        "m16-splitk-bk256-w2-fp16-nobias",
        "m16-splitk-bk256-var-bf16",
        "m32-splitk-nw8-bk128-w1-bf16",
        "m32-splitk-bk256-w2-fp32",
        "m256-highcta-w2-bf16",
        "m512-highcta-var-bf16",
    ],
)
def test_trellis_rdna4_gluon_w8a8_splitk_and_highcta_compile_without_spills(
    arch: str,
    rows: int,
    out_features: int,
    input_features: int,
    block_size: int,
    bytes_per_block: int,
    variable_rows: bool,
    input_dtype: torch.dtype,
    bias_dtype: torch.dtype | None,
    expect_gluon_splitk: bool,
) -> None:
    kernels = _compile_and_assert_zero_spills(
        GPUTarget("hip", arch, 32),
        expect_splitk=False,
        rows=rows,
        out_features=out_features,
        input_features=input_features,
        block_size=block_size,
        input_dtype=input_dtype,
        bias_dtype=bias_dtype,
        variable_rows=variable_rows,
        bytes_per_block=bytes_per_block,
        num_sms=32,
    )
    assert "gluon_w8a8" in kernels
    assert ("gluon_w8a8_reduce" in kernels) is expect_gluon_splitk
    for key in ("gluon_w8a8", "gluon_w8a8_reduce"):
        if key not in kernels:
            continue
        amdgcn = kernels[key].asm["amdgcn"]
        sgpr_spill = re.search(r"\.sgpr_spill_count:\s*(\d+)", amdgcn)
        assert sgpr_spill is not None, f"missing .sgpr_spill_count in {arch} {key}"
        assert int(sgpr_spill.group(1)) == 0, f"{arch} {key} spilled {sgpr_spill.group(1)} SGPRs"
    gluon_asm = kernels["gluon_w8a8"].asm["amdgcn"]
    for instr in (
        "v_wmma_i32_16x16x16_iu8",
        "v_mul_u32_u24",
        "v_sad_u8",
        "v_mad_i32_i24",
        "v_alignbit_b32",
    ):
        assert instr in gluon_asm
    assert "v_rndne_f32" not in gluon_asm
    if rocm_fences_only_lds():
        assert "global_inv" not in gluon_asm


@pytest.mark.parametrize(
    ("target", "rows", "block_size", "variable_rows"),
    [
        pytest.param(
            GPUTarget("hip", "gfx1201", 32),
            4,
            256,
            False,
            marks=pytest.mark.skipif(sys.platform != "linux", reason="HIP compiler is Linux-only"),
            id="rdna4-m4",
        ),
        pytest.param(
            GPUTarget("hip", "gfx1201", 32),
            513,
            256,
            False,
            marks=pytest.mark.skipif(sys.platform != "linux", reason="HIP compiler is Linux-only"),
            id="rdna4-m513",
        ),
        pytest.param(
            GPUTarget("hip", "gfx1201", 32),
            513,
            256,
            True,
            marks=pytest.mark.skipif(sys.platform != "linux", reason="HIP compiler is Linux-only"),
            id="rdna4-m513-variable-rows",
        ),
        pytest.param(
            GPUTarget("hip", "gfx1201", 32),
            16,
            224,
            False,
            marks=pytest.mark.skipif(sys.platform != "linux", reason="HIP compiler is Linux-only"),
            id="rdna4-bs224",
        ),
        pytest.param(
            GPUTarget("hip", "gfx942", 64),
            16,
            256,
            False,
            marks=pytest.mark.skipif(sys.platform != "linux", reason="HIP compiler is Linux-only"),
            id="cdna3-gfx942",
        ),
        pytest.param(
            GPUTarget("cuda", 75, 32),
            16,
            256,
            False,
            id="cuda-sm75",
        ),
        pytest.param(
            GPUTarget("cuda", 120, 32),
            8,
            256,
            False,
            id="sm120-m8",
        ),
        pytest.param(
            GPUTarget("cuda", 120, 32),
            8,
            256,
            True,
            id="sm120-m8-var",
        ),
        pytest.param(
            GPUTarget("cuda", 120, 32),
            257,
            256,
            False,
            id="sm120-m257",
        ),
        pytest.param(
            GPUTarget("cuda", 120, 32),
            257,
            256,
            True,
            id="sm120-m257-var",
        ),
        pytest.param(
            GPUTarget("cuda", 120, 32),
            16,
            224,
            False,
            id="sm120-bs224",
        ),
        pytest.param(
            GPUTarget("cuda", 120, 32),
            16,
            224,
            True,
            id="sm120-bs224-var",
        ),
        pytest.param(
            GPUTarget("cuda", 120, 32),
            129,
            64,
            False,
            id="sm120-m129-bs64",
        ),
        pytest.param(
            GPUTarget("cuda", 120, 32),
            129,
            128,
            False,
            id="sm120-m129-bs128",
        ),
        pytest.param(
            GPUTarget("cuda", 120, 32),
            129,
            192,
            False,
            id="sm120-m129-bs192",
        ),
    ],
)
def test_trellis_gluon_w8a8_excludes_ineligible_configs(
    target: GPUTarget,
    rows: int,
    block_size: int,
    variable_rows: bool,
) -> None:
    kernels = compile_trellis_kernels(
        target,
        rows=rows,
        out_features=128,
        input_features=block_size * 4,
        block_size=block_size,
        input_dtype=torch.bfloat16,
        bias_dtype=torch.bfloat16,
        variable_rows=variable_rows,
        num_sms=170 if target.backend == "cuda" else 64,
    )
    assert "gluon_w8a8" not in kernels
    assert "gluon_w8a8_reduce" not in kernels


@pytest.mark.parametrize(
    "spec",
    [
        pytest.param(
            (120, 9, 4096, 4096, 256, 144, torch.bfloat16, None, False, False, True),
            id="sm120-m9-bs256-splitk",
        ),
        pytest.param(
            (120, 16, 128, 256, 64, 48, torch.float16, torch.float16, False, False, False),
            id="sm120-m16-bs64-6bpw-unsplit-fp16",
        ),
        pytest.param(
            (120, 32, 4096, 14336, 256, 132, torch.bfloat16, torch.float32, False, False, True),
            id="sm120-m32-bs256-oddwpb-splitk-fp32bias",
        ),
        pytest.param(
            (120, 24, 128, 384, 128, 72, torch.float32, torch.float32, False, False, False),
            id="sm120-m24-bs128-unsplit-fp32",
        ),
        pytest.param(
            (120, 48, 256, 768, 192, 108, torch.float16, None, False, False, False),
            id="sm120-m48-bs192-unsplit-fp16",
        ),
        pytest.param(
            (120, 64, 5120, 14336, 256, 64, torch.bfloat16, torch.bfloat16, False, False, True),
            id="sm120-m64-bs256-2bpw-splitk",
        ),
        pytest.param(
            (120, 64, 14336, 4096, 256, 192, torch.bfloat16, torch.bfloat16, False, False, True),
            id="sm120-m64-bs256-6bpw-splitk",
        ),
        pytest.param(
            (120, 96, 4096, 14336, 256, 144, torch.bfloat16, torch.float32, False, False, True),
            id="sm120-m96-bs256-splitk",
        ),
        pytest.param(
            (120, 128, 14336, 4096, 128, 96, torch.float16, None, False, False, False),
            id="sm120-m128-bs128-6bpw-unsplit",
        ),
        pytest.param(
            (120, 128, 14336, 4224, 192, 144, torch.bfloat16, None, False, False, False),
            id="sm120-m128-bs192-6bpw-unsplit",
        ),
        pytest.param(
            (120, 256, 14336, 4096, 256, 192, torch.float16, None, False, False, False),
            id="sm120-m256-bs256-6bpw-unsplit",
        ),
        # Variable-row SM120 across all 4 supported block sizes, unsplit & Split-K, M=9..256.
        pytest.param(
            (120, 9, 4096, 4096, 256, None, torch.bfloat16, torch.bfloat16, True, False, True),
            id="sm120-m9-bs256-var-splitk",
        ),
        pytest.param(
            (120, 16, 128, 256, 64, None, torch.float16, torch.float16, True, False, False),
            id="sm120-m16-bs64-var-unsplit",
        ),
        pytest.param(
            (120, 32, 128, 384, 128, None, torch.float32, torch.float32, True, False, False),
            id="sm120-m32-bs128-var-fp32",
        ),
        pytest.param(
            (120, 48, 256, 768, 192, None, torch.bfloat16, None, True, False, False),
            id="sm120-m48-bs192-var-unsplit",
        ),
        pytest.param(
            (120, 64, 5120, 14336, 256, None, torch.bfloat16, torch.float32, True, False, True),
            id="sm120-m64-bs256-var-splitk",
        ),
        pytest.param(
            (120, 128, 14336, 4096, 128, None, torch.float16, None, True, False, False),
            id="sm120-m128-bs128-var-unsplit",
        ),
        pytest.param(
            (120, 256, 14336, 4096, 256, None, torch.bfloat16, torch.bfloat16, True, False, False),
            id="sm120-m256-bs256-var-unsplit",
        ),
        # SM80/SM86/SM89/SM90 canaries covering Split-K, unsplit, 6 bpw, and variable-row codegen.
        pytest.param(
            (80, 64, 5120, 14336, 256, 144, torch.bfloat16, torch.bfloat16, False, False, True),
            id="sm80-m64-bs256-splitk-canary",
        ),
        pytest.param(
            (80, 256, 14336, 4096, 256, None, torch.bfloat16, torch.bfloat16, True, False, False),
            id="sm80-m256-bs256-var-unsplit-canary",
        ),
        pytest.param(
            (86, 64, 5120, 14336, 256, None, torch.bfloat16, torch.bfloat16, True, False, True),
            id="sm86-m64-bs256-var-splitk-canary",
        ),
        pytest.param(
            (89, 128, 14336, 4224, 192, 144, torch.bfloat16, None, False, False, False),
            id="sm89-m128-bs192-6bpw-unsplit-canary",
        ),
        pytest.param(
            (90, 64, 5120, 14336, 256, None, torch.bfloat16, torch.bfloat16, True, False, True),
            id="sm90-m64-bs256-var-splitk-canary",
        ),
        pytest.param(
            (90, 256, 14336, 4096, 256, 192, torch.float16, None, False, False, False),
            id="sm90-m256-bs256-6bpw-unsplit-canary",
        ),
        # SM121 canaries covering fast-path Split-K, 6 bpw, and variable-row codegen.
        pytest.param(
            (121, 64, 5120, 14336, 256, 144, torch.bfloat16, torch.bfloat16, False, False, True),
            id="sm121-m64-bs256-splitk-canary",
        ),
        pytest.param(
            (121, 128, 14336, 4224, 192, 144, torch.bfloat16, None, False, False, False),
            id="sm121-m128-bs192-6bpw-unsplit-canary",
        ),
        pytest.param(
            (121, 64, 5120, 14336, 256, None, torch.bfloat16, torch.bfloat16, True, False, True),
            id="sm121-m64-bs256-var-splitk-canary",
        ),
        pytest.param(
            (121, 128, 14336, 4224, 192, None, torch.bfloat16, None, True, False, False),
            id="sm121-m128-bs192-var-unsplit-canary",
        ),
    ],
)
def test_trellis_sm12x_gluon_w8a8_compiles_without_spills(
    spec: tuple[
        int, int, int, int, int, int | None, torch.dtype, torch.dtype | None, bool, bool, bool
    ],
) -> None:
    (
        arch,
        rows,
        out_features,
        input_features,
        block_size,
        bytes_per_block,
        input_dtype,
        bias_dtype,
        variable_rows,
        expect_gemv_splitk,
        expect_gluon_splitk,
    ) = spec
    kernels = _compile_and_assert_zero_spills(
        GPUTarget("cuda", arch, 32),
        expect_splitk=expect_gemv_splitk,
        rows=rows,
        out_features=out_features,
        input_features=input_features,
        block_size=block_size,
        input_dtype=input_dtype,
        bias_dtype=bias_dtype,
        variable_rows=variable_rows,
        bytes_per_block=bytes_per_block,
        num_sms=170,
    )
    assert "gluon_w8a8" in kernels
    assert ("gluon_w8a8_reduce" in kernels) is expect_gluon_splitk
    ptx = kernels["gluon_w8a8"].asm["ptx"]
    assert "mma.sync.aligned" in ptx
    assert "shfl.sync.idx.b32" in ptx
    assert "dp4a.s32.u32" in ptx
    assert "prmt.b32" in ptx
    assert "cvt.rni.s32.f32" not in ptx
    assert ("shf.r.wrap.b32" if variable_rows else "shf.r.clamp.b32") in ptx
    assert "cp.async" in ptx


@pytest.mark.parametrize(
    "spec",
    [
        pytest.param(
            (120, 1, 512, 256, 64, 36, torch.bfloat16, None, False, False, False),
            id="sm120-m1-bs64-unsplit-nobias",
        ),
        pytest.param(
            (120, 2, 14336, 4096, 64, 48, torch.float16, torch.bfloat16, False, False, False),
            id="sm120-m2-bs64-6bpw-fp16",
        ),
        pytest.param(
            (120, 4, 4096, 16384, 64, 48, torch.bfloat16, torch.float32, False, True, True),
            id="sm120-m4-bs64-6bpw-splitk-fp32bias",
        ),
        pytest.param(
            (120, 8, 4096, 4096, 64, 36, torch.float32, torch.float32, False, True, True),
            id="sm120-m8-bs64-fp32-splitk",
        ),
        pytest.param(
            (120, 1, 14336, 4096, 128, 72, torch.bfloat16, torch.bfloat16, False, False, False),
            id="sm120-m1-bs128-unsplit-bf16",
        ),
        pytest.param(
            (120, 3, 4096, 4096, 128, 96, torch.float16, torch.float16, False, True, True),
            id="sm120-m3-bs128-6bpw-splitk-fp16",
        ),
        pytest.param(
            (120, 5, 77, 1024, 128, 96, torch.bfloat16, None, False, False, False),
            id="sm120-m5-bs128-oddn-6bpw-nobias",
        ),
        pytest.param(
            (120, 1, 14336, 4224, 192, 108, torch.bfloat16, None, False, False, False),
            id="sm120-m1-bs192-unsplit-bf16",
        ),
        pytest.param(
            (120, 1, 14336, 4224, 192, 144, torch.float16, torch.float32, False, False, False),
            id="sm120-m1-bs192-6bpw-unsplit-fp16",
        ),
        pytest.param(
            (120, 8, 4096, 4224, 192, 144, torch.bfloat16, torch.bfloat16, False, True, True),
            id="sm120-m8-bs192-6bpw-splitk-bf16",
        ),
        pytest.param(
            (120, 1, 77, 576, 192, 108, torch.float32, None, False, False, False),
            id="sm120-m1-bs192-oddn-fp32",
        ),
        pytest.param(
            (120, 1, 28672, 4096, 256, 64, torch.bfloat16, None, False, False, False),
            id="sm120-m1-bs256-onewin-64",
        ),
        pytest.param(
            (120, 1, 14336, 4096, 256, 72, torch.bfloat16, None, False, False, False),
            id="sm120-m1-bs256-onewin-72",
        ),
        pytest.param(
            (120, 1, 14336, 4096, 256, 80, torch.bfloat16, None, False, False, False),
            id="sm120-m1-bs256-wholeblk-80",
        ),
        pytest.param(
            (120, 4, 4096, 4096, 256, 128, torch.float16, torch.float16, False, True, True),
            id="sm120-m4-bs256-wholeblk-128-splitk",
        ),
        pytest.param(
            (120, 1, 14336, 4096, 256, 132, torch.bfloat16, None, False, False, False),
            id="sm120-m1-bs256-oddwpb-132",
        ),
        pytest.param(
            (120, 1, 14336, 4096, 256, 144, torch.bfloat16, None, False, False, False),
            id="sm120-m1-bs256-unsplit-nobias",
        ),
        pytest.param(
            (120, 2, 4096, 4096, 256, 192, torch.float16, torch.float16, False, True, True),
            id="sm120-m2-bs256-6bpw-splitk-fp16",
        ),
        pytest.param(
            (120, 4, 4096, 4096, 256, 192, torch.float32, torch.float32, False, True, True),
            id="sm120-m4-bs256-6bpw-splitk-fp32",
        ),
        pytest.param(
            (120, 8, 77, 512, 256, 144, torch.bfloat16, torch.bfloat16, False, False, False),
            id="sm120-m8-bs256-oddn-bf16",
        ),
        # Variable-row SM120 across all 4 supported block sizes, M=1..8, unsplit & Split-K.
        pytest.param(
            (120, 1, 14336, 4096, 64, None, torch.bfloat16, None, True, False, False),
            id="sm120-m1-bs64-var-unsplit",
        ),
        pytest.param(
            (120, 4, 4096, 16384, 64, None, torch.float16, torch.float32, True, True, True),
            id="sm120-m4-bs64-var-splitk",
        ),
        pytest.param(
            (120, 1, 14336, 4096, 128, None, torch.bfloat16, torch.bfloat16, True, False, False),
            id="sm120-m1-bs128-var-unsplit",
        ),
        pytest.param(
            (120, 8, 4096, 4096, 128, None, torch.float16, torch.float16, True, True, True),
            id="sm120-m8-bs128-var-splitk",
        ),
        pytest.param(
            (120, 1, 14336, 4224, 192, None, torch.bfloat16, None, True, False, False),
            id="sm120-m1-bs192-var-unsplit",
        ),
        pytest.param(
            (120, 4, 4096, 4224, 192, None, torch.float32, torch.float32, True, True, True),
            id="sm120-m4-bs192-var-fp32-splitk",
        ),
        pytest.param(
            (120, 1, 14336, 4096, 256, None, torch.bfloat16, None, True, False, False),
            id="sm120-m1-bs256-var-unsplit",
        ),
        pytest.param(
            (120, 1, 14336, 4096, 256, None, torch.bfloat16, torch.bfloat16, True, False, False),
            id="sm120-m1-bs256-var-unsplit-bias",
        ),
        pytest.param(
            (120, 8, 4096, 4096, 256, None, torch.bfloat16, torch.float32, True, True, True),
            id="sm120-m8-bs256-var-splitk",
        ),
        # SM80/SM86/SM89/SM90 canaries covering zero-spill unsplit, Split-K, and variable-row GEMV.
        pytest.param(
            (80, 1, 4096, 4096, 256, None, torch.bfloat16, torch.bfloat16, True, False, True),
            id="sm80-m1-bs256-var-splitk-canary",
        ),
        pytest.param(
            (86, 1, 14336, 4096, 256, None, torch.bfloat16, torch.bfloat16, True, False, False),
            id="sm86-m1-bs256-var-unsplit-canary",
        ),
        pytest.param(
            (89, 8, 4096, 4224, 192, 144, torch.bfloat16, torch.bfloat16, False, False, True),
            id="sm89-m8-bs192-6bpw-splitk-canary",
        ),
        pytest.param(
            (90, 4, 4096, 4096, 256, None, torch.float16, torch.float32, True, False, True),
            id="sm90-m4-bs256-var-splitk-canary",
        ),
        # SM121 canaries covering fast Split-K and wide/variable-row bs=192/256 M=1..8 codegen.
        pytest.param(
            (121, 1, 4096, 4096, 256, 144, torch.bfloat16, torch.bfloat16, False, True, True),
            id="sm121-m1-bs256-splitk-canary",
        ),
        pytest.param(
            (121, 8, 4096, 4224, 192, 144, torch.bfloat16, torch.bfloat16, False, True, True),
            id="sm121-m8-bs192-6bpw-splitk-canary",
        ),
        pytest.param(
            (121, 4, 4096, 4096, 256, 192, torch.float16, torch.float32, False, True, True),
            id="sm121-m4-bs256-6bpw-splitk-canary",
        ),
        pytest.param(
            (121, 1, 4096, 4096, 256, None, torch.bfloat16, torch.bfloat16, True, True, True),
            id="sm121-m1-bs256-var-splitk-canary",
        ),
        pytest.param(
            (121, 4, 4096, 4224, 192, None, torch.bfloat16, torch.bfloat16, True, True, True),
            id="sm121-m4-bs192-var-splitk-canary",
        ),
        pytest.param(
            (121, 8, 4096, 4096, 256, None, torch.float16, torch.float32, True, True, True),
            id="sm121-m8-bs256-var-splitk-canary",
        ),
    ],
)
def test_trellis_sm12x_w8a8_gemv_compiles_without_spills(
    spec: tuple[
        int, int, int, int, int, int | None, torch.dtype, torch.dtype | None, bool, bool, bool
    ],
) -> None:
    (
        arch,
        rows,
        out_features,
        input_features,
        block_size,
        bytes_per_block,
        input_dtype,
        bias_dtype,
        variable_rows,
        expect_a16_splitk,
        expect_w8a8_splitk,
    ) = spec
    kernels = _compile_and_assert_zero_spills(
        GPUTarget("cuda", arch, 32),
        expect_splitk=expect_a16_splitk,
        rows=rows,
        out_features=out_features,
        input_features=input_features,
        block_size=block_size,
        input_dtype=input_dtype,
        bias_dtype=bias_dtype,
        variable_rows=variable_rows,
        bytes_per_block=bytes_per_block,
        num_sms=170,
    )
    assert "gemv_w8a8" in kernels
    assert "gemv_fp16" not in kernels
    assert ("gluon_w8a8_reduce" in kernels) is expect_w8a8_splitk
    assert kernels["gemv_w8a8"].metadata.shared == 0
    ptx = kernels["gemv_w8a8"].asm["ptx"]
    assert ".shared" not in ptx
    assert "bar.sync" not in ptx
    assert "shfl.sync.idx.b32" in ptx
    assert "dp4a.s32.s32" in ptx
    assert "dp4a.s32.u32" in ptx
    assert "prmt.b32" in ptx
    assert "cvt.rni.s32.f32" not in ptx
    assert ("shf.r.wrap.b32" if variable_rows else "shf.r.clamp.b32") in ptx


@pytest.mark.skipif(sys.platform != "linux", reason="HIP compiler is Linux-only")
@pytest.mark.parametrize("arch", ["gfx1200", "gfx1201"])
@pytest.mark.parametrize(
    (
        "rows",
        "out_features",
        "input_features",
        "block_size",
        "bytes_per_block",
        "input_dtype",
        "bias_dtype",
        "variable_rows",
        "expect_splitk",
    ),
    [
        (1, 512, 512, 256, 64, torch.bfloat16, torch.bfloat16, False, False),
        (1, 512, 512, 256, 72, torch.bfloat16, None, False, False),
        (1, 512, 512, 256, 148, torch.bfloat16, torch.bfloat16, False, False),
        (2, 129, 256, 16, 12, torch.float16, None, False, False),
        (3, 256, 512, 64, 48, torch.bfloat16, torch.float32, False, False),
        (4, 256, 384, 128, 72, torch.float16, torch.float16, False, False),
        (4, 256, 2688, 224, None, torch.bfloat16, torch.bfloat16, False, False),
        (2, 77, 400, 200, None, torch.float32, None, True, False),
        (4, 8192, 512, 256, None, torch.bfloat16, torch.bfloat16, True, False),
        (8, 512, 1024, 256, None, torch.bfloat16, torch.bfloat16, True, False),
        (8, 512, 512, 256, 188, torch.bfloat16, None, False, False),
        (8, 512, 512, 256, 192, torch.bfloat16, None, False, False),
        (4, 65, 65536, 256, 144, torch.bfloat16, torch.float32, False, True),
    ],
    ids=[
        "m1-bs256-2bpw-onewin-bf16",
        "m1-bs256-225bpw-onewin-bf16",
        "m1-bs256-4625bpw-bf16",
        "m2-oddn-bs16-fp16-nobias",
        "m3-bs64-6bpw-bf16-fp32bias",
        "m4-bs128-45bpw-fp16",
        "m4-bs224-nonpow2-bf16",
        "m2-oddn-bs200-var-fp32-nobias",
        "m4-n8192-bs256-var-nw2-bf16",
        "m8-n512-k1024-bs256-var-nw2-bf16",
        "m8-bs256-oddwpb-b64-bf16-nobias",
        "m8-bs256-6bpw-bf16-nobias",
        "m4-n65-k65536-splitk",
    ],
)
def test_trellis_rdna4_int8_gemv_compiles_without_spills(
    arch: str,
    rows: int,
    out_features: int,
    input_features: int,
    block_size: int,
    bytes_per_block: int | None,
    input_dtype: torch.dtype,
    bias_dtype: torch.dtype | None,
    variable_rows: bool,
    expect_splitk: bool,
) -> None:
    kernels = _compile_and_assert_zero_spills(
        GPUTarget("hip", arch, 32),
        expect_splitk=expect_splitk,
        rows=rows,
        out_features=out_features,
        input_features=input_features,
        block_size=block_size,
        input_dtype=input_dtype,
        bias_dtype=bias_dtype,
        variable_rows=variable_rows,
        bytes_per_block=bytes_per_block,
        num_sms=32,
    )
    assert "gemv_int8" in kernels
    assert ("gemv_int8_reduce" in kernels) == expect_splitk
    amdgcn = kernels["gemv_int8"].asm["amdgcn"]
    sgpr_spill = re.search(r"\.sgpr_spill_count:\s*(\d+)", amdgcn)
    assert sgpr_spill is not None, f"missing .sgpr_spill_count in {arch} gemv_int8"
    assert int(sgpr_spill.group(1)) == 0, f"{arch} gemv_int8 spilled {sgpr_spill.group(1)} SGPRs"
    lds = re.search(r"\.group_segment_fixed_size:\s*(\d+)", amdgcn)
    assert lds is not None
    assert int(lds.group(1)) == 0
    assert "v_dot4_i32_i8" in amdgcn
    assert "ds_bpermute_b32" in amdgcn
    assert "v_mul_u32_u24" in amdgcn
    assert "v_sad_u8" in amdgcn
    assert "v_perm_b32" in amdgcn
    assert "v_rndne_f32" not in amdgcn
    if not variable_rows:
        assert "v_alignbit_b32" in amdgcn
        assert "v_bfe_u32" in amdgcn


@pytest.mark.parametrize(
    ("target", "rows", "input_dtype", "block_size", "variable_rows"),
    [
        pytest.param(
            GPUTarget("hip", "gfx1201", 32),
            9,
            torch.bfloat16,
            256,
            False,
            marks=pytest.mark.skipif(sys.platform != "linux", reason="HIP compiler is Linux-only"),
            id="rdna4-m9",
        ),
        pytest.param(
            GPUTarget("hip", "gfx1201", 32),
            2,
            torch.bfloat16,
            18,
            False,
            marks=pytest.mark.skipif(sys.platform != "linux", reason="HIP compiler is Linux-only"),
            id="rdna4-bs18",
        ),
        pytest.param(
            GPUTarget("hip", "gfx942", 64),
            2,
            torch.bfloat16,
            256,
            False,
            marks=pytest.mark.skipif(sys.platform != "linux", reason="HIP compiler is Linux-only"),
            id="cdna3-gfx942",
        ),
        pytest.param(
            GPUTarget("cuda", 89, 32),
            2,
            torch.bfloat16,
            256,
            False,
            id="cuda-89",
        ),
        pytest.param(
            GPUTarget("cuda", 120, 32),
            2,
            torch.bfloat16,
            256,
            False,
            id="sm120-bf16-uses-w8a8-gemv",
        ),
        pytest.param(
            GPUTarget("cuda", 120, 32),
            2,
            torch.bfloat16,
            256,
            True,
            id="sm120-var-uses-w8a8-gemv",
        ),
    ],
)
def test_trellis_fast_gemv_excludes_ineligible_configs(
    target: GPUTarget,
    rows: int,
    input_dtype: torch.dtype,
    block_size: int,
    variable_rows: bool,
) -> None:
    kernels = compile_trellis_kernels(
        target,
        rows=rows,
        out_features=128,
        input_features=block_size * 4 if block_size >= 64 else block_size * 3,
        block_size=block_size,
        input_dtype=input_dtype,
        bias_dtype=input_dtype,
        variable_rows=variable_rows,
        num_sms=170 if target.backend == "cuda" else 64,
    )
    assert "gemv_fp16" not in kernels
    assert "gemv_int8" not in kernels


@pytest.mark.parametrize(
    ("target", "rows", "input_dtype", "block_size", "variable_rows"),
    [
        pytest.param(
            GPUTarget("hip", "gfx1201", 32),
            2,
            torch.bfloat16,
            256,
            False,
            marks=pytest.mark.skipif(sys.platform != "linux", reason="HIP compiler is Linux-only"),
            id="rdna4-gfx1201",
        ),
        pytest.param(
            GPUTarget("cuda", 75, 32),
            2,
            torch.bfloat16,
            256,
            False,
            id="cuda-75",
        ),
        pytest.param(
            GPUTarget("cuda", 120, 32),
            2,
            torch.bfloat16,
            224,
            False,
            id="sm120-bs224",
        ),
        pytest.param(
            GPUTarget("cuda", 120, 32),
            2,
            torch.bfloat16,
            224,
            True,
            id="sm120-var-bs224",
        ),
        pytest.param(
            GPUTarget("cuda", 120, 32),
            9,
            torch.bfloat16,
            256,
            False,
            id="sm120-m9",
        ),
        pytest.param(
            GPUTarget("cuda", 120, 32),
            9,
            torch.bfloat16,
            256,
            True,
            id="sm120-var-m9",
        ),
    ],
)
def test_trellis_w8a8_gemv_excludes_ineligible_configs(
    target: GPUTarget,
    rows: int,
    input_dtype: torch.dtype,
    block_size: int,
    variable_rows: bool,
) -> None:
    kernels = compile_trellis_kernels(
        target,
        rows=rows,
        out_features=128,
        input_features=block_size * 4,
        block_size=block_size,
        input_dtype=input_dtype,
        bias_dtype=input_dtype,
        variable_rows=variable_rows,
        num_sms=170 if target.backend == "cuda" else 64,
    )
    assert "gemv_w8a8" not in kernels


# ---------------------------------------------------------------------------
# Hardware GPU tests
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@_gpu
@pytest.mark.parametrize("variable_rows", [False, True], ids=["uniform", "variable"])
@pytest.mark.parametrize("block_size", [256, 224], ids=["bs256", "bs224"])
def test_gpu_dequantize_matches_cpu_reference(variable_rows: bool, block_size: int) -> None:
    out_features, in_features = 16, block_size * 4
    row_widths = _variable_row_widths(out_features, block_size) if variable_rows else None
    bitstreams, block_scales, scale, offsets = _make_trellis_inputs(
        out_features, in_features, block_size=block_size, row_widths=row_widths, seed=303
    )
    gpu_bs = bitstreams.cuda()
    gpu_sc = block_scales.cuda()
    gpu_scale = scale.cuda()
    gpu_offsets = None if offsets is None else offsets.cuda()

    w_trellis = ConvRotTrellisTensor.from_quantized(
        gpu_bs, gpu_sc, gpu_scale, block_size=block_size, group_size=16, row_offsets=gpu_offsets
    )
    w_cpu = ConvRotTrellisTensor.from_quantized(
        bitstreams, block_scales, scale, block_size=block_size, group_size=16, row_offsets=offsets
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
        gpu_bs, gpu_sc, gpu_scale, block_size=block_size, group_size=16, row_offsets=gpu_offsets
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
    """Assert ``F.linear`` matches unified W8A8 on SM80+/RDNA4 or A16 elsewhere."""
    actual = F.linear(x, weight, bias)
    assert torch.isfinite(actual).all()
    rtol, atol = _tolerance(x.dtype)
    atol *= atol_scale
    if sm80_plus_available(x.device):
        w_int8 = _decode_trellis_to_int8(
            weight.bitstreams,
            weight.block_scales,
            weight.scale,
            block_size=weight.block_size,
            group_size=weight.group_size,
            logical_dtype=weight.dtype,
            row_offsets=weight.row_offsets,
        )
        assert torch.equal(actual, F.linear(x, w_int8, bias))
        return
    ref_fn = (
        trellis_reference.linear_w8a8 if rdna4_available(x.device) else trellis_reference.linear_a16
    )
    expected = ref_fn(
        x.cpu(),
        weight.bitstreams.cpu(),
        weight.block_scales.cpu(),
        weight.scale.cpu(),
        None if weight.row_offsets is None else weight.row_offsets.cpu(),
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
def test_gpu_small_batch_a16_gemv_matches_reference(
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
    if sm80_plus_available(x.device) or rdna4_available(x.device):
        actual_a16 = linear_a16(
            x, weight.bitstreams, weight.block_scales, weight.scale, None, bias, 256, 256
        )
        expected_a16 = trellis_reference.linear_a16(
            x.cpu(),
            weight.bitstreams.cpu(),
            weight.block_scales.cpu(),
            weight.scale.cpu(),
            None,
            None if bias is None else bias.cpu(),
            weight.block_size,
            weight.group_size,
        )
        rtol, atol = _tolerance(dtype)
        torch.testing.assert_close(actual_a16.cpu(), expected_a16, rtol=rtol, atol=atol)


@pytest.mark.gpu
@_gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32], ids=str)
@pytest.mark.parametrize("rows", [1, 2, 3, 4])
def test_gpu_sm120_aligned_a16_gemv_matches_reference(dtype: torch.dtype, rows: int) -> None:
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
    if sm80_plus_available(x.device) or rdna4_available(x.device):
        actual_a16 = linear_a16(
            x, weight.bitstreams, weight.block_scales, weight.scale, None, bias, 256, 256
        )
        expected_a16 = trellis_reference.linear_a16(
            x.cpu(),
            weight.bitstreams.cpu(),
            weight.block_scales.cpu(),
            weight.scale.cpu(),
            None,
            bias.cpu(),
            weight.block_size,
            weight.group_size,
        )
        rtol, atol = _tolerance(dtype)
        torch.testing.assert_close(actual_a16.cpu(), expected_a16, rtol=rtol, atol=atol)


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
        (192, 2688, 224, 16, None, True, 4),
        (4101, 256, 256, 64, None, True, 4),
        (64, 65536, 256, 256, 144, False, 4),
    ],
    ids=[
        "m1-2.0bpw",
        "m4-2.0bpw",
        "m1-6.0bpw",
        "m4-6.0bpw",
        "m4-bs224-var-aligned",
        "m4-bs256-var-large-n",
        "m4-splitk-n64-k65536",
    ],
)
def test_gpu_sm120_aligned_a16_rates_var_and_splitk(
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
    if sm80_plus_available(x.device) or rdna4_available(x.device):
        actual_a16 = linear_a16(
            x,
            weight.bitstreams,
            weight.block_scales,
            weight.scale,
            weight.row_offsets,
            bias,
            block_size,
            group_size,
        )
        expected_a16 = trellis_reference.linear_a16(
            x.cpu(),
            weight.bitstreams.cpu(),
            weight.block_scales.cpu(),
            weight.scale.cpu(),
            None if weight.row_offsets is None else weight.row_offsets.cpu(),
            bias.cpu(),
            block_size,
            group_size,
        )
        rtol, atol = _tolerance(torch.bfloat16)
        torch.testing.assert_close(actual_a16.cpu(), expected_a16, rtol=rtol, atol=atol)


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
        (2, 65, 512, 256, 64, 68, False, torch.bfloat16),
        (4, 65, 512, 256, 64, 72, False, torch.float16),
        (4, 129, 768, 256, 64, 192, False, torch.bfloat16),
        (8, 129, 512, 256, 64, 192, False, torch.bfloat16),
        (2, 77, 400, 200, 16, None, True, torch.bfloat16),
        (3, 65, 448, 224, 16, None, True, torch.float16),
        (4, 129, 512, 256, 256, None, True, torch.bfloat16),
        (8, 129, 512, 256, 256, None, True, torch.float32),
        (1, 63, 448, 224, 16, None, False, torch.float16),
        (1, 65, 512, 256, 64, 132, False, torch.bfloat16),
        (2, 65, 512, 256, 64, 180, False, torch.bfloat16),
        (1, 65, 512, 256, 64, 188, False, torch.float16),
        (1, 65, 512, 128, 64, 96, False, torch.bfloat16),
    ],
    ids=[
        "m1-n1-bs16-6bpw-fp16",
        "m2-n63-bs64-6bpw-bf16",
        "m3-n65-bs128-gs256-45bpw-fp16",
        "m1-n65-bs256-2bpw-onewin-bf16",
        "m2-n65-bs256-2125bpw-onewin-bf16",
        "m4-n65-bs256-225bpw-onewin-fp16",
        "m4-n129-bs256-gs64-6bpw-bf16",
        "m8-n129-bs256-gs64-6bpw-bf16",
        "m2-n77-bs200-var-bf16",
        "m3-n65-bs224-var-fp16",
        "m4-n129-bs256-var-bf16",
        "m8-n129-bs256-var-fp32",
        "m1-n63-bs224-uniform-fp16",
        "m1-n65-bs256-bpb132-oddwpb-bf16",
        "m2-n65-bs256-bpb180-oddwpb-bf16",
        "m1-n65-bs256-bpb188-oddwpb-fp16",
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
        block_size=block_size,
        group_size=group_size,
        logical_dtype=dtype,
        row_offsets=None if offsets is None else offsets.cuda(),
    )
    w_int8 = (
        _decode_trellis_to_int8(
            weight.bitstreams,
            weight.block_scales,
            weight.scale,
            block_size=block_size,
            group_size=group_size,
            logical_dtype=dtype,
            row_offsets=weight.row_offsets,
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
    ref_fn = (
        trellis_reference.linear_w8a8
        if (
            rdna4_available()
            or sm80_plus_available(x.device)
            or (rows > 4 and convrot_int8_w8a8_available())
        )
        else trellis_reference.linear_a16
    )
    for active_bias in biases:
        actual, launched = _record_triton_launches(lambda b=active_bias: F.linear(x, weight, b))
        if rdna4_available() or sm80_plus_available(x.device):
            if rdna4_available():
                assert "trellis_int8_dot4_gemv_kernel" in launched
            assert w_int8 is not None
            expected_i8 = F.linear(x, w_int8, active_bias)
            if sm80_plus_available(x.device) or dtype != torch.float32:
                assert torch.equal(actual, expected_i8)
            else:
                torch.testing.assert_close(actual, expected_i8, rtol=1e-5, atol=1e-5)
        expected = ref_fn(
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
    bitstreams, block_scales, scale, _ = _make_trellis_inputs(
        out_features,
        in_features,
        block_size=block_size,
        bytes_per_block=148,
        seed=580 + rows + out_features,
    )
    block_scales[0, 0] = 0
    block_scales[-1, -1] = 255
    weight = ConvRotTrellisTensor.from_quantized(
        bitstreams.cuda(),
        block_scales.cuda(),
        scale.cuda(),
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
        (2, 3, 256, 256, 256, 132),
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
        (out_features, blocks_per_row, bytes_per_block), 0x44, dtype=torch.uint8
    )
    block_scales = torch.full((out_features, blocks_per_row), 0xF0, dtype=torch.uint8)
    scale = torch.ones((out_features, 1), dtype=torch.float32)
    weight = ConvRotTrellisTensor.from_quantized(
        bitstreams.cuda(),
        block_scales.cuda(),
        scale.cuda(),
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
        (128, 512, 256, 256, 68, False),  # 2.0 code bpw
        (301, 512, 256, 64, 112, False),  # 3.375 code bpw + N tail
        (128, 512, 256, 256, 180, False),  # 5.5 code bpw
        (96, 2688, 224, 16, None, True),  # non-pow2 block size + variable-row
        (64, 64, 16, 16, 8, False),  # minimal block_size=16 at 2.0 code bpw
        (64, 64, 16, 16, 12, False),  # minimal block_size=16
        (64, 65536, 256, 256, 144, False),  # triggers Split-K > 1 (> 2 MiB, low N)
    ],
    ids=[
        "2.0bpw",
        "3.5bpw-tail",
        "5.5bpw",
        "bs224-variable",
        "bs16-2bpw",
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
def test_gpu_a16_unaligned_stream_xmul4_false_tail_and_splitk_odd_n() -> None:
    rtol, atol = _tolerance(torch.bfloat16)

    # x_mul4=False (T=18, odd num_steps=9) + unaligned bitstream pointer (1-byte offset) + odd N=77.
    bs_x, sc_x, scale_x, _ = _make_trellis_inputs(
        77, 288, block_size=18, bytes_per_block=12, seed=540
    )
    padded = torch.empty(bs_x.numel() + 4, dtype=torch.uint8, device="cuda")
    offset = 1 if padded.data_ptr() % 4 == 0 else 0
    bs_unaligned = padded[offset : offset + bs_x.numel()].view(bs_x.shape)
    bs_unaligned.copy_(bs_x.cuda())
    w_unaligned = ConvRotTrellisTensor.from_quantized(
        bs_unaligned,
        sc_x.cuda(),
        scale_x.cuda(),
        block_size=18,
        group_size=16,
        logical_dtype=torch.bfloat16,
    )
    bias_x = torch.randn(77, dtype=torch.bfloat16, device="cuda")
    for rows in (1, 4):
        torch.manual_seed(541 + rows)
        x = torch.randn(rows, 288, dtype=torch.bfloat16, device="cuda") * 0.1
        _assert_gpu_small_batch_matches(x, w_unaligned, bias_x)
        # Also exercise the direct portable A16 op on unaligned/x_mul4=False storage.
        actual_a16 = linear_a16(x, bs_unaligned, sc_x.cuda(), scale_x.cuda(), None, bias_x, 18, 16)
        expected_a16 = trellis_reference.linear_a16(
            x.cpu(), bs_x, sc_x, scale_x, None, bias_x.cpu(), 18, 16
        )
        torch.testing.assert_close(actual_a16.cpu(), expected_a16, rtol=rtol, atol=atol)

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
    a16_cutoff = 0 if sm80_plus_available(w_tail.device) else 4
    for rows in (1, 4, 8):
        torch.manual_seed(546 + rows)
        x = torch.randn(rows, 16, dtype=torch.bfloat16, device="cuda") * 0.1
        actual = F.linear(x, w_tail, bias_tail)
        ref_fn = (
            trellis_reference.linear_w8a8
            if rdna4_available(x.device)
            or (rows > a16_cutoff and convrot_int8_w8a8_available(x.device))
            else trellis_reference.linear_a16
        )
        expected = ref_fn(
            x.cpu(),
            w_tail.bitstreams.cpu(),
            w_tail.block_scales.cpu(),
            w_tail.scale.cpu(),
            None,
            bias_tail.cpu(),
            16,
            16,
        )
        torch.testing.assert_close(
            actual.cpu(), expected, rtol=max(rtol, 2e-2), atol=max(atol, 5e-3)
        )

    # M=8, odd out_features=65, deep K=65536 (exercises block_m=8, block_n=2, split_k > 1).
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
    actual_a16 = linear_a16(
        x_sk, w_sk.bitstreams, w_sk.block_scales, w_sk.scale, None, bias_sk, 256, 256
    )
    expected_sk = trellis_reference.linear_a16(
        x_sk.cpu(),
        w_sk.bitstreams.cpu(),
        w_sk.block_scales.cpu(),
        w_sk.scale.cpu(),
        None,
        bias_sk.cpu(),
        256,
        256,
    )
    torch.testing.assert_close(actual_a16.cpu(), expected_sk, rtol=rtol, atol=atol)
    if convrot_int8_w8a8_available(x_sk.device):
        w_sk_int8 = _decode_trellis_to_int8(
            w_sk.bitstreams,
            w_sk.block_scales,
            w_sk.scale,
            block_size=256,
            group_size=256,
            logical_dtype=torch.bfloat16,
        )
        assert torch.equal(F.linear(x_sk, w_sk, bias_sk), F.linear(x_sk, w_sk_int8, bias_sk))


@pytest.mark.gpu
@_gpu
@pytest.mark.parametrize("rows", [5, 8, 9, 16, 32, 64])
@pytest.mark.parametrize("variable_rows", [False, True], ids=["uniform", "variable"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32], ids=str)
def test_gpu_large_batch_w8a8_prefill_matches_int8(
    rows: int, variable_rows: bool, dtype: torch.dtype
) -> None:
    block_size, out_features, in_features, group_size = (
        (224, 160, 448, 16) if variable_rows else (256, 320, 512, 256)
    )
    row_widths = _variable_row_widths(out_features, block_size) if variable_rows else None
    bitstreams, block_scales, scale, offsets = _make_trellis_inputs(
        out_features, in_features, block_size=block_size, row_widths=row_widths, seed=600 + rows
    )
    gpu_bs = bitstreams.cuda()
    gpu_sc = block_scales.cuda()
    gpu_scale = scale.cuda()
    gpu_offsets = None if offsets is None else offsets.cuda()

    w_trellis = ConvRotTrellisTensor.from_quantized(
        gpu_bs,
        gpu_sc,
        gpu_scale,
        block_size=block_size,
        group_size=group_size,
        logical_dtype=dtype,
        row_offsets=gpu_offsets,
    )
    w_int8 = _decode_trellis_to_int8(
        gpu_bs,
        gpu_sc,
        gpu_scale,
        block_size=block_size,
        group_size=group_size,
        logical_dtype=dtype,
        row_offsets=gpu_offsets,
    )
    torch.manual_seed(600 + rows)
    x = torch.randn(rows, in_features, dtype=dtype, device="cuda") * 0.1
    bias_tensor = torch.randn(out_features, dtype=torch.float32, device="cuda")

    rtol, atol = _tolerance(dtype)
    a16_cutoff = 4
    use_a16 = rows <= a16_cutoff or not convrot_int8_w8a8_available(x.device)
    for active_bias in (None, bias_tensor):
        actual = F.linear(x, w_trellis, active_bias)
        if use_a16:
            expected_a16 = trellis_reference.linear_a16(
                x.cpu(),
                bitstreams,
                block_scales,
                scale,
                offsets,
                None if active_bias is None else active_bias.cpu(),
                block_size,
                group_size,
            )
            torch.testing.assert_close(actual.cpu(), expected_a16, rtol=rtol, atol=atol)
            continue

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
    gpu_offsets = None if offsets is None else offsets.cuda()

    w_trellis = ConvRotTrellisTensor.from_quantized(
        gpu_bs,
        gpu_sc,
        gpu_scale,
        block_size=block_size,
        group_size=group_size,
        row_offsets=gpu_offsets,
    )
    w_int8 = _decode_trellis_to_int8(
        gpu_bs,
        gpu_sc,
        gpu_scale,
        block_size=block_size,
        group_size=group_size,
        row_offsets=gpu_offsets,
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
        (33, 63, 192, 112, False, torch.float16),
        (64, 77, 192, 144, False, torch.bfloat16),
        (5, 129, 256, 64, False, torch.bfloat16),
        (5, 129, 256, 148, False, torch.float32),
        (32, 77, 256, 132, False, torch.bfloat16),
        (32, 77, 256, 192, False, torch.float16),
        (64, 129, 256, 192, False, torch.bfloat16),
        (16, 1, 256, 148, False, torch.bfloat16),
        (17, 129, 64, 36, False, torch.float16),
        (33, 1, 128, 96, False, torch.float32),
        (65, 65, 64, 48, False, torch.bfloat16),
        (129, 129, 128, 72, False, torch.float16),
        (200, 129, 256, 148, False, torch.bfloat16),
        (256, 77, 256, 192, False, torch.float32),
        (512, 129, 256, 148, False, torch.bfloat16),
        (16, 77, 256, None, True, torch.bfloat16),
        (32, 129, 128, None, True, torch.float16),
        (64, 77, 192, None, True, torch.bfloat16),
        (128, 129, 256, None, True, torch.bfloat16),
        (256, 77, 64, None, True, torch.float16),
        (512, 129, 256, None, True, torch.bfloat16),
    ],
    ids=[
        "m5-n1-bs64-bf16",
        "m16-n63-bs64-6bpw-fp16",
        "m17-n77-bs128-fp32",
        "m32-n129-bs128-6bpw-bf16",
        "m33-n63-bs192-fp16",
        "m64-n77-bs192-6bpw-bf16",
        "m5-n129-bs256-2bpw-bf16",
        "m5-n129-bs256-fp32",
        "m32-n77-bs256-oddwpb-bf16",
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
        "m64-n77-bs192-var-bf16",
        "m128-n129-bs256-var-bf16",
        "m256-n77-bs64-var-fp16",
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
    gpu_offsets = None if offsets is None else offsets.cuda()

    w_trellis = ConvRotTrellisTensor.from_quantized(
        gpu_bs,
        gpu_sc,
        gpu_scale,
        block_size=block_size,
        group_size=group_size,
        logical_dtype=dtype,
        row_offsets=gpu_offsets,
    )
    w_int8 = _decode_trellis_to_int8(
        gpu_bs,
        gpu_sc,
        gpu_scale,
        block_size=block_size,
        group_size=group_size,
        logical_dtype=dtype,
        row_offsets=gpu_offsets,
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
        (9, 77, 192, 192, 144, False, torch.bfloat16, False),
        (17, 77, 384, 192, 112, False, torch.bfloat16, False),
        (17, 77, 576, 192, 112, False, torch.float32, False),
        (32, 129, 768, 256, 148, False, torch.bfloat16, False),
        (9, 77, 256, 256, 148, False, torch.bfloat16, False),
        (33, 65, 768, 256, 192, False, torch.float16, False),
        (64, 129, 512, 128, 76, False, torch.bfloat16, False),
        (65, 14336, 4096, 256, 148, False, torch.bfloat16, False),
        (128, 14336, 4096, 128, 96, False, torch.float16, False),
        (192, 4096, 4096, 256, 148, False, torch.bfloat16, False),
        (256, 2048, 4096, 256, 192, False, torch.float16, True),
        # Split-K: blocks_per_row=17 w/ split_k=8 tests empty tails; M=64/96/128 exercise Split-K.
        (16, 1024, 4352, 256, 148, False, torch.bfloat16, True),
        (64, 14336, 4096, 256, 148, False, torch.bfloat16, True),
        (96, 2048, 8448, 256, 148, False, torch.bfloat16, True),
        (128, 4096, 4096, 64, 40, False, torch.bfloat16, True),
        # Variable-row SM120 across all 4 block sizes, unsplit & Split-K, M=9..256.
        (9, 77, 192, 64, None, True, torch.bfloat16, False),
        (16, 65, 512, 128, None, True, torch.float16, False),
        (17, 77, 576, 192, None, True, torch.float32, False),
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
        "m9-oddn-bs192-1blk-w2-bf16",
        "m17-oddn-bs192-2blk-bf16",
        "m17-oddn-bs192-fp32",
        "m32-oddn-bs256-bf16",
        "m9-oddn-bs256-1blk-bf16",
        "m33-oddn-bs256-6bpw-fp16",
        "m64-oddn-bs128-bf16",
        "m65-14336x4096-bs256",
        "m128-14336x4096-bs128-w2",
        "m192-4096x4096-bs256-multi-mtile",
        "m256-bs256-w2-multi-mtile-splitk",
        "m16-1024x4352-splitk-empty-tails",
        "m64-14336x4096-splitk",
        "m96-2048x8448-splitk",
        "m128-4096x4096-bs64-splitk",
        "m9-oddn-bs64-var-bf16",
        "m16-oddn-bs128-var-fp16",
        "m17-oddn-bs192-var-fp32",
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
    gpu_offsets = None if row_offsets is None else row_offsets.cuda()
    w_trellis = ConvRotTrellisTensor.from_quantized(
        gpu_bs,
        gpu_sc,
        gpu_scale,
        block_size=block_size,
        group_size=group_size,
        logical_dtype=dtype,
        row_offsets=gpu_offsets,
    )
    w_int8 = _decode_trellis_to_int8(
        gpu_bs,
        gpu_sc,
        gpu_scale,
        block_size=block_size,
        group_size=group_size,
        logical_dtype=dtype,
        row_offsets=gpu_offsets,
    )
    torch.manual_seed(910 + rows)
    x = torch.randn(rows, in_features, dtype=dtype, device="cuda") * 0.05
    biases: list[torch.Tensor | None] = [
        None,
        torch.randn(out_features, dtype=dtype, device="cuda"),
    ]
    if dtype is not torch.float32:
        biases.append(torch.randn(out_features, dtype=torch.float32, device="cuda"))
    for active_bias in biases:
        actual, launched = _record_triton_launches(lambda b=active_bias: F.linear(x, w_trellis, b))
        assert "trellis_gluon_w8a8_kernel" in launched
        if exact_sm120_available():
            assert ("trellis_gluon_w8a8_reduce_kernel" in launched) is splitk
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
        assert "trellis_gluon_w8a8_kernel" in sliced_launched
        assert torch.equal(sliced_out, F.linear(x, w_int8, bias_slice)[:, 13:91])


@pytest.mark.gpu
@pytest.mark.skipif(not sm80_plus_available(), reason="requires NVIDIA SM80+ GPU")
@pytest.mark.parametrize(
    ("rows", "out_features", "in_features", "block_size", "group_size", "bpb", "use_var"),
    [
        (16, 160, 448, 224, 16, None, True),
        (16, 128, 448, 224, 16, None, False),
        (257, 2048, 8448, 256, 256, 148, False),
        (257, 2048, 8448, 256, 256, None, True),
        (129, 4096, 4096, 64, 64, 40, False),
        (129, 4096, 4096, 128, 64, 96, False),
        (129, 2048, 4224, 192, 64, 112, False),
    ],
    ids=[
        "m16-bs224-variable",
        "m16-bs224",
        "m257-over-max",
        "m257-over-max-variable",
        "m129-bs64",
        "m129-bs128",
        "m129-bs192",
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
    assert "trellis_gluon_w8a8_kernel" not in launched_fb
    assert "trellis_gluon_w8a8_reduce_kernel" not in launched_fb
    w_fb_i8 = _decode_trellis_to_int8(
        w_fb.bitstreams,
        w_fb.block_scales,
        w_fb.scale,
        block_size=block_size,
        group_size=group_size,
        logical_dtype=torch.bfloat16,
        row_offsets=w_fb.row_offsets,
    )
    assert torch.equal(out_fb, F.linear(x_fb, w_fb_i8))


@pytest.mark.gpu
@pytest.mark.skipif(not sm80_plus_available(), reason="requires NVIDIA SM80+ GPU")
def test_gpu_sm120_gluon_w8a8_compile_and_cuda_graph() -> None:
    w_dyn = _make_weight(
        2048, 8448, block_size=256, group_size=256, bytes_per_block=148, device="cuda", seed=940
    )
    w_dyn_i8 = _decode_trellis_to_int8(
        w_dyn.bitstreams,
        w_dyn.block_scales,
        w_dyn.scale,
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
                block_size=256,
                group_size=256,
                logical_dtype=torch.bfloat16,
                row_offsets=w_g.row_offsets,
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
def test_gpu_sm120_gluon_w8a8_misaligned_bitstream_fallback() -> None:
    bitstreams, block_scales, scale, _ = _make_trellis_inputs(
        4096, 4096, block_size=256, bytes_per_block=148, seed=960
    )
    raw = torch.empty(bitstreams.numel() + 16, dtype=torch.uint8, device="cuda")
    misaligned_bs = raw[1 : 1 + bitstreams.numel()].view_as(bitstreams)
    misaligned_bs.copy_(bitstreams.cuda())
    gpu_sc = block_scales.cuda()
    gpu_scale = scale.cuda()
    w_trellis = ConvRotTrellisTensor.from_quantized(
        misaligned_bs,
        gpu_sc,
        gpu_scale,
        block_size=256,
        group_size=256,
        logical_dtype=torch.bfloat16,
    )
    w_int8 = _decode_trellis_to_int8(
        misaligned_bs,
        gpu_sc,
        gpu_scale,
        block_size=256,
        group_size=256,
        logical_dtype=torch.bfloat16,
    )
    torch.manual_seed(961)
    x = torch.randn(16, 4096, dtype=torch.bfloat16, device="cuda") * 0.05
    actual, launched = _record_triton_launches(lambda: F.linear(x, w_trellis))
    assert "trellis_gluon_w8a8_kernel" not in launched
    assert "trellis_gluon_w8a8_reduce_kernel" not in launched
    assert torch.equal(actual, F.linear(x, w_int8))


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
        (8, 1024, 16384, 64, 48, False, torch.bfloat16, True),
        (1, 77, 384, 128, 72, False, torch.float32, False),
        (5, 1024, 4096, 128, 96, False, torch.float16, True),
        (1, 65, 192, 192, 112, False, torch.bfloat16, False),
        (2, 77, 960, 192, 144, False, torch.float16, False),
        (8, 1024, 4224, 192, 144, False, torch.bfloat16, True),
        (1, 65, 512, 256, 148, False, torch.bfloat16, False),
        (1, 28672, 1024, 256, 64, False, torch.bfloat16, False),
        (4, 1024, 8192, 256, 72, False, torch.bfloat16, True),
        (1, 2049, 1280, 256, 80, False, torch.bfloat16, False),
        (4, 1024, 4096, 256, 128, False, torch.float16, True),
        (3, 1024, 4096, 256, 148, False, torch.float16, True),
        (4, 1024, 4096, 256, 192, False, torch.float32, True),
        (8, 1024, 4352, 256, 148, False, torch.bfloat16, True),
        # Variable-row SM120 across all 4 block sizes, M=1..8, unsplit & Split-K.
        (1, 77, 512, 64, None, True, torch.bfloat16, False),
        (4, 1024, 4096, 64, None, True, torch.float16, True),
        (1, 2049, 512, 128, None, True, torch.bfloat16, False),
        (8, 1024, 4096, 128, None, True, torch.float16, True),
        (1, 77, 576, 192, None, True, torch.float32, False),
        (4, 1024, 4224, 192, None, True, torch.float16, True),
        (1, 77, 512, 256, None, True, torch.bfloat16, False),
        (1, 77, 1280, 256, 128, True, torch.bfloat16, False),
        (4, 1024, 4096, 256, 128, True, torch.float16, True),
        (8, 1024, 4352, 256, None, True, torch.bfloat16, True),
    ],
    ids=[
        "m1-oddn-bs64-1blk-bf16",
        "m2-oddn-bs64-5blk-w2-fp16",
        "m8-bs64-w2-splitk-bf16",
        "m1-oddn-bs128-fp32",
        "m5-bs128-w2-splitk-fp16",
        "m1-oddn-bs192-1blk-bf16",
        "m2-oddn-bs192-5blk-w2-fp16",
        "m8-bs192-w2-splitk-bf16",
        "m1-oddn-bs256-bf16",
        "m1-bs256-onewin-64",
        "m4-bs256-onewin-72-splitk",
        "m1-oddn-bs256-wholeblk-80-5blk",
        "m4-bs256-wholeblk-128-splitk",
        "m3-bs256-splitk-fp16",
        "m4-bs256-w2-splitk-fp32",
        "m8-1024x4352-splitk-empty-tails",
        "m1-oddn-bs64-var",
        "m4-bs64-var-splitk",
        "m1-n2049-bs128-var",
        "m8-bs128-var-splitk",
        "m1-oddn-bs192-var-fp32",
        "m4-bs192-var-splitk",
        "m1-oddn-bs256-var",
        "m1-oddn-bs256-var-wholeblk-5blk",
        "m4-bs256-var-wholeblk-splitk",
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
    gpu_offsets = None if row_offsets is None else row_offsets.cuda()
    weight = ConvRotTrellisTensor.from_quantized(
        gpu_bs,
        gpu_sc,
        gpu_scale,
        block_size=block_size,
        group_size=group_size,
        logical_dtype=dtype,
        row_offsets=gpu_offsets,
    )
    w_int8 = _decode_trellis_to_int8(
        gpu_bs,
        gpu_sc,
        gpu_scale,
        block_size=block_size,
        group_size=group_size,
        logical_dtype=dtype,
        row_offsets=gpu_offsets,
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
        assert "trellis_dp4a_w8a8_gemv_kernel" in launched
        if exact_sm120_available():
            assert ("trellis_gluon_w8a8_reduce_kernel" in launched) is splitk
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
        assert "trellis_dp4a_w8a8_gemv_kernel" in sliced_launched
        assert torch.equal(sliced_out, F.linear(x, w_int8, bias_slice)[:, 13:59])


@pytest.mark.gpu
@pytest.mark.skipif(not sm80_plus_available(), reason="requires NVIDIA SM80+ GPU")
def test_gpu_sm120_w8a8_gemv_ineligible_fallbacks() -> None:
    rtol_bf16, atol_bf16 = _tolerance(torch.bfloat16)

    for label, rows, bs, bpb, dtype, use_var in (
        ("variable-bs224", 2, 224, None, torch.bfloat16, True),
        ("bs224", 2, 224, None, torch.bfloat16, False),
    ):
        in_features = 448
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
            block_size=bs,
            group_size=16,
            logical_dtype=dtype,
            row_offsets=w.row_offsets,
        )
        x = torch.randn(rows, in_features, dtype=dtype, device="cuda") * 0.05
        bias = torch.randn(64, dtype=dtype, device="cuda") * 0.05
        actual, launched = _record_triton_launches(lambda w_=w, x_=x, b_=bias: F.linear(x_, w_, b_))
        assert "trellis_dp4a_w8a8_gemv_kernel" not in launched, label
        assert torch.equal(actual, F.linear(x, w_int8, bias))

    # Misaligned bitstream must fall back cleanly to scratch W8A8 with bit-exact ConvRotInt8 parity.
    bitstreams, block_scales, scale, _ = _make_trellis_inputs(
        64, 512, block_size=256, bytes_per_block=148, seed=1010
    )
    raw = torch.empty(bitstreams.numel() + 16, dtype=torch.uint8, device="cuda")
    misaligned_bs = raw[1 : 1 + bitstreams.numel()].view_as(bitstreams)
    misaligned_bs.copy_(bitstreams.cuda())
    gpu_sc = block_scales.cuda()
    gpu_scale = scale.cuda()
    w_misaligned = ConvRotTrellisTensor.from_quantized(
        misaligned_bs,
        gpu_sc,
        gpu_scale,
        block_size=256,
        group_size=256,
        logical_dtype=torch.bfloat16,
    )
    w_misaligned_i8 = _decode_trellis_to_int8(
        misaligned_bs,
        gpu_sc,
        gpu_scale,
        block_size=256,
        group_size=256,
        logical_dtype=torch.bfloat16,
    )
    x_m2 = torch.randn(2, 512, dtype=torch.bfloat16, device="cuda") * 0.05
    actual_m2, launched_m2 = _record_triton_launches(lambda: F.linear(x_m2, w_misaligned))
    assert "trellis_dp4a_w8a8_gemv_kernel" not in launched_m2
    assert torch.equal(actual_m2, F.linear(x_m2, w_misaligned_i8))

    # rows=9 exceeds M <= 8 -> launches Gluon SMEM mma_v2; direct linear_a16 still runs A16.
    w_m9 = _make_weight(
        64, 512, block_size=256, group_size=256, bytes_per_block=148, device="cuda", seed=1011
    )
    w_m9_i8 = _decode_trellis_to_int8(
        w_m9.bitstreams,
        w_m9.block_scales,
        w_m9.scale,
        block_size=256,
        group_size=256,
        logical_dtype=torch.bfloat16,
    )
    x_m9 = torch.randn(9, 512, dtype=torch.bfloat16, device="cuda") * 0.05
    actual_w8a8, launched_w8a8 = _record_triton_launches(lambda: F.linear(x_m9, w_m9))
    assert "trellis_dp4a_w8a8_gemv_kernel" not in launched_w8a8
    assert "trellis_gluon_w8a8_kernel" in launched_w8a8
    assert torch.equal(actual_w8a8, F.linear(x_m9, w_m9_i8))

    actual_a16, launched_a16 = _record_triton_launches(
        lambda: linear_a16(
            x_m9,
            w_m9.bitstreams,
            w_m9.block_scales,
            w_m9.scale,
            None,
            None,
            256,
            256,
        )
    )
    assert "trellis_dp4a_w8a8_gemv_kernel" not in launched_a16
    expected_a16 = trellis_reference.linear_a16(
        x_m9.cpu(),
        w_m9.bitstreams.cpu(),
        w_m9.block_scales.cpu(),
        w_m9.scale.cpu(),
        None,
        None,
        256,
        256,
    )
    torch.testing.assert_close(actual_a16.cpu(), expected_a16, rtol=rtol_bf16, atol=atol_bf16)


@pytest.mark.gpu
@pytest.mark.skipif(not sm80_plus_available(), reason="requires NVIDIA SM80+ GPU")
def test_gpu_sm120_w8a8_gemv_compile_and_cuda_graph() -> None:
    w_dyn = _make_weight(
        512, 512, block_size=256, group_size=256, bytes_per_block=148, device="cuda", seed=1020
    )
    w_dyn_i8 = _decode_trellis_to_int8(
        w_dyn.bitstreams,
        w_dyn.block_scales,
        w_dyn.scale,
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

    # CUDA Graph capture/replay for unsplit (512x512) and Split-K (1024x4096), uniform & var-row.
    for out_f, in_f, bs, bpb, var_rows, expect_sk in (
        (512, 512, 256, 148, False, False),
        (1024, 4096, 256, 148, False, True),
        (512, 512, 256, None, True, False),
        (1024, 4096, 256, None, True, True),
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
            block_size=bs,
            group_size=256,
            logical_dtype=torch.bfloat16,
            row_offsets=w_g.row_offsets,
        )
        bias_g = torch.randn(out_f, dtype=torch.bfloat16, device="cuda") * 0.05
        for rows in (1, 4, 8):
            static_x = torch.randn(rows, in_f, dtype=torch.bfloat16, device="cuda") * 0.05
            static_out = torch.empty(rows, out_f, dtype=torch.bfloat16, device="cuda")
            _, launched = _record_triton_launches(
                lambda x_=static_x, w_=w_g, b_=bias_g: F.linear(x_, w_, b_)
            )
            assert "trellis_dp4a_w8a8_gemv_kernel" in launched
            if exact_sm120_available():
                assert ("trellis_gluon_w8a8_reduce_kernel" in launched) is expect_sk
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                static_out.copy_(F.linear(static_x, w_g, bias_g))
            torch.manual_seed(1040 + out_f + rows + int(var_rows))
            static_x.copy_(torch.randn(rows, in_f, dtype=torch.bfloat16, device="cuda") * 0.05)
            graph.replay()
            assert torch.equal(static_out, F.linear(static_x, w_g_i8, bias_g))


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
        (16, 2048, 8192, 256, 148, False, torch.bfloat16),
        (19, 1797, 8192, 256, 192, False, torch.float16),
        (32, 2048, 8192, 256, 148, False, torch.float32),
        (16, 2048, 8192, 256, None, True, torch.bfloat16),
        (32, 1857, 8192, 256, None, True, torch.float16),
    ],
    ids=[
        "m16-n2048-w1-bf16",
        "m19-n1797-w2-fp16",
        "m32-n2048-w1-fp32",
        "m16-n2048-var-bf16",
        "m32-n1857-var-fp16",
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
    gpu_offsets = None if offsets is None else offsets.cuda()

    w_trellis = ConvRotTrellisTensor.from_quantized(
        gpu_bs,
        gpu_sc,
        gpu_scale,
        block_size=block_size,
        group_size=256,
        logical_dtype=dtype,
        row_offsets=gpu_offsets,
    )
    w_int8 = _decode_trellis_to_int8(
        gpu_bs,
        gpu_sc,
        gpu_scale,
        block_size=block_size,
        group_size=256,
        logical_dtype=dtype,
        row_offsets=gpu_offsets,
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

        def _record_launch(metadata: object) -> None:
            data = metadata.get()  # type: ignore[attr-defined]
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
            assert "trellis_gluon_w8a8_kernel" in launched
            assert "int8_splitk_reduce_kernel" in launched


@pytest.mark.gpu
@_gpu
def test_gpu_direct_a16_large_batch_fallback_and_truncated_variable_bounds() -> None:
    weight = _make_weight(
        64,
        256,
        block_size=128,
        group_size=64,
        dtype=torch.bfloat16,
        device="cuda",
        row_widths=_variable_row_widths(64, 128),
        seed=801,
    )
    for rows in (8, 17):
        torch.manual_seed(802 + rows)
        x = torch.randn(rows, 256, dtype=torch.bfloat16, device="cuda") * 0.1
        bias = torch.randn(64, dtype=torch.bfloat16, device="cuda")
        actual = linear_a16(
            x,
            weight.bitstreams,
            weight.block_scales,
            weight.scale,
            weight.row_offsets,
            bias,
            weight.block_size,
            weight.group_size,
        )
        expected = trellis_reference.linear_a16(
            x.cpu(),
            weight.bitstreams.cpu(),
            weight.block_scales.cpu(),
            weight.scale.cpu(),
            weight.row_offsets.cpu(),  # type: ignore[union-attr]
            bias.cpu(),
            weight.block_size,
            weight.group_size,
        )
        rtol, atol = _tolerance(torch.bfloat16)
        torch.testing.assert_close(actual.cpu(), expected, rtol=rtol, atol=atol)

    # Truncated variable-row bitstreams must clamp safely without device fault in both regimes.
    for num_bytes in (0, 1):
        trunc = ConvRotTrellisTensor.from_quantized(
            torch.zeros(num_bytes, dtype=torch.uint8, device="cuda"),
            torch.zeros(1, 1, dtype=torch.uint8, device="cuda"),
            torch.ones(1, 1, dtype=torch.float32, device="cuda"),
            block_size=16,
            group_size=16,
            row_offsets=torch.tensor([0, 8], dtype=torch.int32, device="cuda"),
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

    # Direct Triton entrypoints must handle K == 0 cleanly without ZeroDivisionError.
    if not variable_rows:
        empty_w = _make_weight(8, 0, block_size=128, group_size=64, device="cuda", seed=822)
        bias = torch.randn(8, dtype=torch.float32, device="cuda")
        for rows in (1, 16):
            x = torch.empty(rows, 0, dtype=torch.bfloat16, device="cuda")
            for fn in (linear_a16, triton_trellis_linear):
                assert torch.equal(
                    fn(
                        x,
                        empty_w.bitstreams,
                        empty_w.block_scales,
                        empty_w.scale,
                        None,
                        None,
                        empty_w.block_size,
                        empty_w.group_size,
                    ),
                    torch.zeros(rows, 8, dtype=torch.bfloat16, device="cuda"),
                )
                assert torch.equal(
                    fn(
                        x,
                        empty_w.bitstreams,
                        empty_w.block_scales,
                        empty_w.scale,
                        None,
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

    a16_cutoff = 0 if sm80_plus_available(weight.device) else 4
    has_w8a8 = convrot_int8_w8a8_available(weight.device)
    is_rdna4 = rdna4_available(weight.device)
    for rows in (1, 16):
        x = torch.randn(rows, 512, dtype=torch.bfloat16, device="cuda:1") * 0.1
        out = F.linear(x, weight, bias)
        assert out.device == torch.device("cuda:1")
        assert torch.cuda.current_device() == 0
        expected = (
            trellis_reference.linear_w8a8(
                x.cpu(),
                weight.bitstreams.cpu(),
                weight.block_scales.cpu(),
                weight.scale.cpu(),
                weight.row_offsets.cpu(),  # type: ignore[union-attr]
                bias.cpu(),
                weight.block_size,
                weight.group_size,
            )
            if (is_rdna4 or rows > a16_cutoff) and has_w8a8
            else trellis_reference.linear_a16(
                x.cpu(),
                weight.bitstreams.cpu(),
                weight.block_scales.cpu(),
                weight.scale.cpu(),
                weight.row_offsets.cpu(),  # type: ignore[union-attr]
                bias.cpu(),
                weight.block_size,
                weight.group_size,
            )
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
    in_features, out_features = 18944, 128
    weight = _make_weight(
        out_features,
        in_features,
        block_size=256,
        group_size=64,
        dtype=torch.bfloat16,
        device="cuda",
        seed=1410,
    )
    decoded_int8 = _decode_trellis_to_int8(
        weight.bitstreams,
        weight.block_scales,
        weight.scale,
        block_size=256,
        group_size=64,
        logical_dtype=torch.bfloat16,
    )
    x = torch.randn(rows, in_features, dtype=torch.bfloat16, device="cuda") * 0.1
    bias = torch.randn(out_features, dtype=torch.bfloat16, device="cuda") * 0.05

    actual, launched = _record_triton_launches(lambda: convrot_trellis_linear(x, weight, bias))
    expected = convrot_int8_linear(x, decoded_int8, bias)
    assert "rotate_quantize_split_k_kernel" in launched
    assert "quantize_split_k_rows_kernel" in launched
    assert "rotate_quantize_rows_kernel" not in launched
    rtol, atol = _tolerance(torch.bfloat16)
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)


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
    if base_table.row_offsets is None:
        bitstreams = base_table.bitstreams.repeat(reps, 1, 1)
        row_offsets = None
    else:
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
        block_size=base_table.block_size,
        group_size=base_table.group_size,
        logical_dtype=base_table.dtype,
        row_offsets=row_offsets,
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
        pytest.param(160, 80, 16, torch.bfloat16, id="ple-160-bs80-nonpow2-bf16"),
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

    # Back bitstreams, block_scales, scale (and row_offsets) by an mmap'd host file.
    blob_path = tmp_path / f"trellis_ple_{int(variable_rows)}.bin"
    parts: list[tuple[str, torch.Tensor]] = [
        ("bitstreams", source.bitstreams),
        ("block_scales", source.block_scales),
        ("scale", source.scale),
    ]
    if source.row_offsets is not None:
        parts.append(("row_offsets", source.row_offsets))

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
            block_size=block_size,
            group_size=group_size,
            logical_dtype=torch.bfloat16,
            row_offsets=views.get("row_offsets"),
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
