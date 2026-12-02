"""Contract tests for unified prepared linear inputs and shared sibling projections."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import TypeVar

import pytest
import torch
from _accelerators import (
    convrot_int8_w8a8_available,
    exact_sm120_available,
    forbid_device_probes,
    forbid_triton_driver,
    mock_cuda_target,
    rdna4_available,
    run_without_triton,
    sm80_plus_available,
)
from torch._dynamo.testing import CompileCounterWithBackend
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.nn import functional as F  # noqa: N812
from torch.utils._python_dispatch import TorchDispatchMode

from piper_kernels.gguf import GGUFQuantizationType
from piper_kernels.linear import (
    PreparedInput,
    linear_prepared,
    linear_projections,
    prepare_input,
)
from piper_kernels.linear.convrot import convrot_int8_linear
from piper_kernels.trellis import resolve_layout
from piper_kernels.weights.convrot.int8 import ConvRotInt8Tensor
from piper_kernels.weights.convrot.nvfp4 import ConvRotNVFP4Tensor
from piper_kernels.weights.convrot.trellis import ConvRotTrellisTensor
from piper_kernels.weights.gguf import GgufTensor
from piper_kernels.weights.nvfp4 import PiperNVFP4Tensor

_T = TypeVar("_T")

_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm")
_trellis_w8a8 = pytest.mark.skipif(
    not (sm80_plus_available() or rdna4_available()),
    reason="requires NVIDIA SM80+ or AMD RDNA4 for Trellis W8A8 prepared linear",
)
_sm120 = pytest.mark.skipif(not exact_sm120_available(), reason="requires exact NVIDIA SM120")
_int8_gpu = pytest.mark.skipif(
    not convrot_int8_w8a8_available(),
    reason="requires an optimized ConvRot INT8 GPU backend",
)


def _apply_reference_activation_fp32(
    x: torch.Tensor,
    activation_fn: str | None,
    *,
    up_first: bool = False,
) -> torch.Tensor:
    if activation_fn is None:
        return x.float()
    if activation_fn == "gelu_tanh":
        return F.gelu(x.float(), approximate="tanh")
    if activation_fn == "swiglu":
        first, second = x.float().chunk(2, dim=-1)
        gate, up = (second, first) if up_first else (first, second)
        return F.silu(gate) * up
    raise AssertionError(f"unexpected activation_fn {activation_fn!r}")


def _apply_reference_activation(
    x: torch.Tensor,
    activation_fn: str | None,
    *,
    up_first: bool = False,
) -> torch.Tensor:
    if activation_fn is None:
        return x
    return _apply_reference_activation_fp32(x, activation_fn, up_first=up_first).to(x.dtype)


def _make_trellis_weight(
    out_features: int,
    in_features: int,
    *,
    block_size: int = 256,
    group_size: int = 256,
    dtype: torch.dtype = torch.bfloat16,
    device: str | torch.device = "cpu",
    bits_per_weight: float = 4.0,
    variable_rows: bool = False,
    seed: int = 17,
) -> ConvRotTrellisTensor:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    blocks_per_row = in_features // block_size
    block_scales = torch.randint(
        1, 64, (out_features, blocks_per_row), dtype=torch.uint8, generator=generator
    )
    scale = 0.05 + 0.1 * torch.rand((out_features, 1), dtype=torch.float32, generator=generator)
    row_offsets: torch.Tensor | None = None
    if variable_rows:
        lo = ((2 * block_size + 31) // 32) * 4
        hi = ((6 * block_size) // 32) * 4
        mid = (((lo + hi) // 2) // 4) * 4
        choices = (lo, mid, hi)
        row_widths = [choices[idx % len(choices)] for idx in range(out_features)]
        cumulative = [0]
        for width in row_widths:
            cumulative.append(cumulative[-1] + width * blocks_per_row)
        row_offsets = torch.tensor(cumulative, dtype=torch.int32)
        bitstreams = torch.randint(
            0, 256, (cumulative[-1],), dtype=torch.uint8, generator=generator
        )
    else:
        bytes_per_block = resolve_layout(block_size, bits_per_weight).bytes_per_block
        bitstreams = torch.randint(
            0,
            256,
            (out_features, blocks_per_row, bytes_per_block),
            dtype=torch.uint8,
            generator=generator,
        )
    return ConvRotTrellisTensor.from_quantized(
        bitstreams.to(device),
        block_scales.to(device),
        scale.to(device),
        block_size=block_size,
        group_size=group_size,
        logical_dtype=dtype,
        row_offsets=None if row_offsets is None else row_offsets.to(device),
    )


def _decode_trellis_as_int8(weight: ConvRotTrellisTensor) -> ConvRotInt8Tensor:
    target = weight.empty_active(ConvRotInt8Tensor, device=weight.device)
    assert isinstance(target, ConvRotInt8Tensor)
    weight.transcode_into(target)
    return target


def _make_nvfp4_weight(
    out_features: int,
    in_features: int,
    *,
    dtype: torch.dtype = torch.bfloat16,
    device: str | torch.device = "cpu",
    act_quant: str | None = "dynamic",
    act_per_tensor_scale: torch.Tensor | None = None,
    group_size: int | None = None,
    high_first: bool = False,
    seed: int = 23,
) -> PiperNVFP4Tensor:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    dense = torch.randn((out_features, in_features), dtype=dtype, generator=generator).to(device)
    if group_size is None:
        base = PiperNVFP4Tensor.from_hp(
            dense,
            compute_per_tensor_scale=True,
            is_swizzled_scales=True,
            act_quant=act_quant,
            act_per_tensor_scale=act_per_tensor_scale,
        )
        if not high_first:
            return base
        return PiperNVFP4Tensor.from_quantized(
            base.qdata,
            base.scale,
            per_tensor_scale=base.per_tensor_scale,
            logical_dtype=base.dtype,
            is_swizzled_scales=base.is_swizzled_scales,
            act_quant=base.act_quant,
            act_per_tensor_scale=base.act_per_tensor_scale,
            high_first=True,
        )
    base_rot = ConvRotNVFP4Tensor.from_hp(
        dense,
        group_size=group_size,
        compute_per_tensor_scale=True,
        is_swizzled_scales=True,
        act_quant=act_quant,
        act_per_tensor_scale=act_per_tensor_scale,
    )
    if not high_first:
        return base_rot
    return ConvRotNVFP4Tensor.from_quantized(
        base_rot.qdata,
        base_rot.scale,
        per_tensor_scale=base_rot.per_tensor_scale,
        group_size=base_rot.group_size,
        logical_dtype=base_rot.dtype,
        is_swizzled_scales=base_rot.is_swizzled_scales,
        act_quant=base_rot.act_quant,
        act_per_tensor_scale=base_rot.act_per_tensor_scale,
        high_first=True,
    )


def _record_triton_launches(fn: Callable[[], _T]) -> tuple[_T, list[str]]:
    import triton  # noqa: PLC0415

    launched: list[str] = []

    def _on_launch(metadata: object) -> None:
        get_fn = getattr(metadata, "get", None)
        data = get_fn() if callable(get_fn) else None
        if isinstance(data, dict) and "name" in data:
            launched.append(str(data["name"]))

    triton.knobs.runtime.launch_enter_hook.add(_on_launch)
    try:
        result = fn()
    finally:
        triton.knobs.runtime.launch_enter_hook.remove(_on_launch)
    return result, launched


def _is_int8_prep_kernel(name: str) -> bool:
    lower = name.lower()
    return any(tok in lower for tok in ("rotate", "quantize"))


# ---------------------------------------------------------------------------
# Triton-free import & portable CPU contracts
# ---------------------------------------------------------------------------


def test_linear_prepared_imports_and_runs_without_triton() -> None:
    script = """
    import torch
    import torch.nn.functional as F

    from piper_kernels.linear import (
        PreparedInput,
        linear_prepared,
        linear_projections,
        prepare_input,
    )
    from piper_kernels.trellis import resolve_layout
    from piper_kernels.weights.convrot.int8 import ConvRotInt8Tensor
    from piper_kernels.weights.convrot.nvfp4 import ConvRotNVFP4Tensor
    from piper_kernels.weights.convrot.trellis import ConvRotTrellisTensor
    from piper_kernels.weights.nvfp4 import PiperNVFP4Tensor

    torch.manual_seed(0)
    x = torch.randn(4, 64, dtype=torch.bfloat16)
    w_dense = torch.randn(32, 64, dtype=torch.bfloat16)
    w_int8 = ConvRotInt8Tensor.from_hp(torch.randn(32, 64, dtype=torch.bfloat16), group_size=64)
    bpb = resolve_layout(64, 4.0).bytes_per_block
    w_trellis = ConvRotTrellisTensor.from_quantized(
        torch.randint(0, 256, (16, 1, bpb), dtype=torch.uint8),
        torch.randint(1, 64, (16, 1), dtype=torch.uint8),
        torch.full((16, 1), 0.1, dtype=torch.float32),
        block_size=64,
        group_size=64,
        logical_dtype=torch.bfloat16,
    )
    w_nvfp4 = PiperNVFP4Tensor.from_hp(
        torch.randn(32, 64, dtype=torch.bfloat16),
        compute_per_tensor_scale=True,
        is_swizzled_scales=True,
        act_quant="dynamic",
    )
    w_cnvfp4_w4a16 = ConvRotNVFP4Tensor.from_hp(
        torch.randn(32, 64, dtype=torch.bfloat16),
        group_size=64,
        compute_per_tensor_scale=True,
        is_swizzled_scales=True,
        act_quant=None,
    )

    prep = prepare_input(x, w_int8)
    assert isinstance(prep, PreparedInput)
    assert prep.format == "convrot_int8"
    assert torch.allclose(linear_prepared(prep, w_int8), F.linear(x, w_int8), atol=1e-4, rtol=1e-4)

    outs = linear_projections(x, [w_dense, w_int8, w_trellis, w_nvfp4, w_cnvfp4_w4a16])
    assert len(outs) == 5
    for out, w in zip(outs, (w_dense, w_int8, w_trellis, w_nvfp4, w_cnvfp4_w4a16), strict=True):
        assert torch.allclose(out, F.linear(x, w), atol=1e-3, rtol=1e-3)
    """
    run_without_triton(script)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("leading_shape", [(), (0,), (3,), (2, 3)])
@pytest.mark.parametrize(
    ("activation_fn", "up_first"),
    [(None, False), ("gelu_tanh", False), ("swiglu", False), ("swiglu", True)],
)
def test_dense_prepare_linear_and_projections_cpu(
    dtype: torch.dtype,
    leading_shape: tuple[int, ...],
    activation_fn: str | None,
    up_first: bool,
) -> None:
    torch.manual_seed(11)
    k = 32
    width = k * (2 if activation_fn == "swiglu" else 1)
    x = torch.randn((*leading_shape, width), dtype=dtype)
    w1 = torch.randn(24, k, dtype=dtype)
    b1 = torch.randn(24, dtype=dtype)
    w2 = torch.randn(16, k, dtype=dtype)
    w_empty = torch.randn(0, k, dtype=dtype)

    prep = prepare_input(x, w1, activation_fn=activation_fn, up_first=up_first)
    assert isinstance(prep, PreparedInput)
    assert prep.format == "dense"
    assert prep.logical_dtype is dtype
    assert prep.leading_shape == leading_shape
    assert prep.in_features == k

    expected_act = _apply_reference_activation(x, activation_fn, up_first=up_first)
    out1 = linear_prepared(prep, w1, b1)
    out2 = linear_prepared(prep, w2)
    out_empty = linear_prepared(prep, w_empty)
    assert out_empty.shape == (*leading_shape, 0)
    assert out_empty.dtype is dtype
    assert torch.allclose(out1, F.linear(expected_act, w1, b1), atol=1e-3, rtol=1e-3)
    assert torch.allclose(out2, F.linear(expected_act, w2), atol=1e-3, rtol=1e-3)

    p1, p2, p_empty = linear_projections(
        x, [(w1, b1), w2, w_empty], activation_fn=activation_fn, up_first=up_first
    )
    assert torch.equal(p1, out1)
    assert torch.equal(p2, out2)
    assert p_empty.shape == (*leading_shape, 0)


def test_dense_prepared_preserves_autograd_cpu() -> None:
    x = torch.randn(4, 32, dtype=torch.float32, requires_grad=True)
    w1 = torch.randn(16, 32, dtype=torch.float32, requires_grad=True)
    b1 = torch.randn(16, dtype=torch.float32, requires_grad=True)
    w2 = torch.randn(8, 32, dtype=torch.float32, requires_grad=True)

    y1, y2 = linear_projections(x, [(w1, b1), w2])
    loss = y1.sum() + y2.sum()
    loss.backward()
    assert x.grad is not None
    assert w1.grad is not None
    assert b1.grad is not None
    assert w2.grad is not None


@pytest.mark.parametrize("group_size", [16, 64])
@pytest.mark.parametrize("static_scale", [False, True])
@pytest.mark.parametrize(
    ("activation_fn", "up_first"),
    [(None, False), ("gelu_tanh", False), ("swiglu", False), ("swiglu", True)],
)
def test_convrot_int8_prepare_and_projections_cpu(
    group_size: int,
    static_scale: bool,
    activation_fn: str | None,
    up_first: bool,
) -> None:
    torch.manual_seed(13)
    k = 64
    width = k * (2 if activation_fn == "swiglu" else 1)
    scale_a = torch.tensor(0.04, dtype=torch.float32) if static_scale else None
    scale_b = torch.tensor(0.07, dtype=torch.float32) if static_scale else None
    w1 = ConvRotInt8Tensor.from_hp(
        torch.randn(32, k, dtype=torch.bfloat16),
        group_size=group_size,
        act_per_tensor_scale=scale_a,
    )
    w2 = ConvRotInt8Tensor.from_hp(
        torch.randn(16, k, dtype=torch.bfloat16),
        group_size=group_size,
        act_per_tensor_scale=scale_a,
    )
    w3 = ConvRotInt8Tensor.from_hp(
        torch.randn(16, k, dtype=torch.bfloat16),
        group_size=group_size,
        act_per_tensor_scale=scale_b,
    )
    b1 = torch.randn(32, dtype=torch.float32)

    for shape in ((2, 3, width), (0, width)):
        x = torch.randn(shape, dtype=torch.bfloat16)
        prep = prepare_input(x, w1, activation_fn=activation_fn, up_first=up_first)
        assert prep.format == "convrot_int8"
        assert prep.data.dtype is torch.int8
        assert prep.scale is not None
        assert prep.scale.dtype is torch.float32
        assert prep.group_size == group_size
        assert prep.input_scale_source is scale_a

        o1, o2, o3 = linear_projections(
            x, [(w1, b1), w2, w3], activation_fn=activation_fn, up_first=up_first
        )
        r1 = convrot_int8_linear(x, w1, b1, activation_fn=activation_fn, up_first=up_first)
        r2 = convrot_int8_linear(x, w2, activation_fn=activation_fn, up_first=up_first)
        r3 = convrot_int8_linear(x, w3, activation_fn=activation_fn, up_first=up_first)
        assert torch.equal(o1, r1)
        assert torch.equal(o2, r2)
        assert torch.equal(o3, r3)


@pytest.mark.parametrize("variable_rows", [False, True])
@pytest.mark.parametrize(
    ("activation_fn", "up_first"),
    [(None, False), ("gelu_tanh", False), ("swiglu", False), ("swiglu", True)],
)
def test_convrot_trellis_prepare_and_projections_cpu(
    variable_rows: bool,
    activation_fn: str | None,
    up_first: bool,
) -> None:
    torch.manual_seed(19)
    k = 64
    width = k * (2 if activation_fn == "swiglu" else 1)
    w_trellis = _make_trellis_weight(
        16, k, block_size=64, group_size=64, variable_rows=variable_rows
    )
    bias = torch.randn(16, dtype=torch.float32)
    x = torch.randn(3, width, dtype=torch.bfloat16)

    prep = prepare_input(x, w_trellis, activation_fn=activation_fn, up_first=up_first)
    assert prep.format == "dense"
    out = linear_prepared(prep, w_trellis, bias)
    expected_act = _apply_reference_activation(x, activation_fn, up_first=up_first)
    assert torch.equal(out, F.linear(expected_act, w_trellis, bias))

    # Empty batch on CPU
    x_empty = torch.randn(0, width, dtype=torch.bfloat16)
    out_empty = linear_prepared(
        prepare_input(x_empty, w_trellis, activation_fn=activation_fn, up_first=up_first),
        w_trellis,
        bias,
    )
    assert out_empty.shape == (0, 16)
    assert out_empty.dtype is torch.bfloat16

    # Explicit convrot_int8 PreparedInput from matching dynamic ConvRotInt8Tensor also works
    # on CPU through the portable W8A8 reference path.
    w_int8 = ConvRotInt8Tensor.from_hp(torch.randn(16, k, dtype=torch.bfloat16), group_size=64)
    int8_prep = prepare_input(x, w_int8, activation_fn=activation_fn, up_first=up_first)
    assert int8_prep.format == "convrot_int8"
    out_w8a8 = linear_prepared(int8_prep, w_trellis, bias)
    assert out_w8a8.shape == (3, 16)
    assert out_w8a8.dtype is torch.bfloat16


@pytest.mark.parametrize("group_size", [None, 64])
@pytest.mark.parametrize("act_quant", [None, "dynamic", "static"])
@pytest.mark.parametrize(
    ("activation_fn", "up_first"),
    [(None, False), ("swiglu", False), ("swiglu", True)],
)
def test_nvfp4_prepare_and_projections_cpu(
    group_size: int | None,
    act_quant: str | None,
    activation_fn: str | None,
    up_first: bool,
) -> None:
    torch.manual_seed(29)
    k = 64
    width = k * (2 if activation_fn == "swiglu" else 1)
    act_scale = torch.tensor(0.5, dtype=torch.float32) if act_quant == "static" else None
    w1 = _make_nvfp4_weight(
        32, k, act_quant=act_quant, act_per_tensor_scale=act_scale, group_size=group_size, seed=1
    )
    w2 = _make_nvfp4_weight(
        16, k, act_quant=act_quant, act_per_tensor_scale=act_scale, group_size=group_size, seed=2
    )
    b1 = torch.randn(32, dtype=torch.float32)

    for shape in ((2, 3, width), (0, width)):
        x = torch.randn(shape, dtype=torch.bfloat16)
        prep = prepare_input(x, w1, activation_fn=activation_fn, up_first=up_first)
        if act_quant is None:
            assert prep.format == "dense"
        else:
            assert prep.format == ("convrot_nvfp4" if group_size else "nvfp4")

        o1, o2 = linear_projections(
            x, [(w1, b1), w2], activation_fn=activation_fn, up_first=up_first
        )
        assert o1.shape == (*shape[:-1], 32)
        assert o2.shape == (*shape[:-1], 16)
        assert torch.equal(o1, linear_prepared(prep, w1, b1))
        assert torch.equal(o2, linear_prepared(prep, w2))
        if math.prod(shape[:-1]) > 0:
            if act_quant is None:
                expected_act = _apply_reference_activation(x, activation_fn, up_first=up_first)
                assert torch.equal(o1, F.linear(expected_act, w1, b1))
                assert torch.equal(o2, F.linear(expected_act, w2))
            elif group_size is None:
                ref_in = (
                    x
                    if activation_fn is None
                    else _apply_reference_activation_fp32(x, activation_fn, up_first=up_first)
                )
                ref_w1 = w1 if activation_fn is None else w1.to(torch.float32)
                ref_w2 = w2 if activation_fn is None else w2.to(torch.float32)
                assert torch.equal(o1, F.linear(ref_in, ref_w1, b1).to(x.dtype))
                assert torch.equal(o2, F.linear(ref_in, ref_w2).to(x.dtype))


def test_mixed_projections_and_empty_sequence_cpu() -> None:
    torch.manual_seed(31)
    x = torch.randn(3, 64, dtype=torch.bfloat16)
    assert linear_projections(x, ()) == ()

    w_dense = torch.randn(16, 64, dtype=torch.bfloat16)
    w_int8 = ConvRotInt8Tensor.from_hp(torch.randn(24, 64, dtype=torch.bfloat16), group_size=64)
    w_trellis = _make_trellis_weight(16, 64, block_size=64, group_size=64)
    w_nvfp4 = _make_nvfp4_weight(32, 64, act_quant="dynamic")
    w_w4a16 = _make_nvfp4_weight(32, 64, act_quant=None)

    outs = linear_projections(x, [w_dense, w_int8, w_trellis, w_nvfp4, w_w4a16])
    for out, weight in zip(outs, (w_dense, w_int8, w_trellis, w_nvfp4, w_w4a16), strict=True):
        assert torch.allclose(out, F.linear(x, weight), atol=1e-3, rtol=1e-3)


# ---------------------------------------------------------------------------
# meta & FakeTensorMode contracts (zero device or Triton driver probes)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("activation_fn", [None, "swiglu"])
def test_meta_prepare_linear_and_projections(
    monkeypatch: pytest.MonkeyPatch, activation_fn: str | None
) -> None:
    k = 64
    width = k * (2 if activation_fn == "swiglu" else 1)
    x = torch.empty(2, 3, width, dtype=torch.bfloat16, device="meta")
    w_dense = torch.empty(16, k, dtype=torch.bfloat16, device="meta")
    w_int8 = ConvRotInt8Tensor.from_quantized(
        torch.empty(32, k, dtype=torch.int8, device="meta"),
        torch.empty(32, 1, dtype=torch.float32, device="meta"),
        group_size=64,
        logical_dtype=torch.bfloat16,
    )
    bpb = resolve_layout(64, 4.0).bytes_per_block
    w_trellis = ConvRotTrellisTensor.from_quantized(
        torch.empty(24, 1, bpb, dtype=torch.uint8, device="meta"),
        torch.empty(24, 1, dtype=torch.uint8, device="meta"),
        torch.empty(24, 1, dtype=torch.float32, device="meta"),
        block_size=64,
        group_size=64,
        logical_dtype=torch.bfloat16,
    )
    w_nvfp4 = PiperNVFP4Tensor.from_quantized(
        torch.empty(128, k // 2, dtype=torch.uint8, device="meta"),
        torch.empty(32, 16, dtype=torch.float8_e4m3fn, device="meta"),
        logical_dtype=torch.bfloat16,
        is_swizzled_scales=True,
        act_quant="dynamic",
    )
    w_cnvfp4 = ConvRotNVFP4Tensor.from_quantized(
        torch.empty(128, k // 2, dtype=torch.uint8, device="meta"),
        torch.empty(32, 16, dtype=torch.float8_e4m3fn, device="meta"),
        group_size=64,
        logical_dtype=torch.bfloat16,
        is_swizzled_scales=True,
        act_quant="dynamic",
    )
    w_w4a16 = PiperNVFP4Tensor.from_quantized(
        torch.empty(128, k // 2, dtype=torch.uint8, device="meta"),
        torch.empty(32, 16, dtype=torch.float8_e4m3fn, device="meta"),
        logical_dtype=torch.bfloat16,
        is_swizzled_scales=True,
        act_quant=None,
    )

    probe = forbid_device_probes(monkeypatch)
    with forbid_triton_driver() as guard:
        outs = linear_projections(
            x, [w_dense, w_int8, w_trellis, w_nvfp4, w_cnvfp4, w_w4a16], activation_fn=activation_fn
        )
    assert probe.call_count == 0
    assert guard.call_count == 0
    expected_n = (16, 32, 24, 128, 128, 128)
    for out, n in zip(outs, expected_n, strict=True):
        assert out.device.type == "meta"
        assert out.shape == (2, 3, n)
        assert out.dtype is torch.bfloat16


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_fake_tensor_mode_avoids_driver_probes(
    monkeypatch: pytest.MonkeyPatch, device: str
) -> None:
    k = 64
    bpb = resolve_layout(64, 4.0).bytes_per_block
    probe = forbid_device_probes(monkeypatch)
    with forbid_triton_driver() as guard, FakeTensorMode():
        x = torch.empty(4, k, dtype=torch.bfloat16, device=device)
        w_dense = torch.empty(16, k, dtype=torch.bfloat16, device=device)
        w_int8 = ConvRotInt8Tensor.from_quantized(
            torch.empty(32, k, dtype=torch.int8, device=device),
            torch.empty(32, 1, dtype=torch.float32, device=device),
            group_size=64,
            logical_dtype=torch.bfloat16,
        )
        w_trellis = ConvRotTrellisTensor.from_quantized(
            torch.empty(24, 1, bpb, dtype=torch.uint8, device=device),
            torch.empty(24, 1, dtype=torch.uint8, device=device),
            torch.empty(24, 1, dtype=torch.float32, device=device),
            block_size=64,
            group_size=64,
            logical_dtype=torch.bfloat16,
        )
        w_nvfp4 = PiperNVFP4Tensor.from_quantized(
            torch.empty(128, k // 2, dtype=torch.uint8, device=device),
            torch.empty(32, 16, dtype=torch.float8_e4m3fn, device=device),
            logical_dtype=torch.bfloat16,
            is_swizzled_scales=True,
            act_quant="dynamic",
        )
        w_cnvfp4 = ConvRotNVFP4Tensor.from_quantized(
            torch.empty(128, k // 2, dtype=torch.uint8, device=device),
            torch.empty(32, 16, dtype=torch.float8_e4m3fn, device=device),
            group_size=64,
            logical_dtype=torch.bfloat16,
            is_swizzled_scales=True,
            act_quant="dynamic",
        )
        outs = linear_projections(x, [w_dense, w_int8, w_trellis, w_nvfp4, w_cnvfp4])
    assert probe.call_count == 0
    assert guard.call_count == 0
    for out, n in zip(outs, (16, 32, 24, 128, 128), strict=True):
        assert out.device.type == device
        assert out.shape == (4, n)
        assert out.dtype is torch.bfloat16


# ---------------------------------------------------------------------------
# Validation & incompatibility error contracts
# ---------------------------------------------------------------------------


def test_prepare_operand_and_projection_validation_cpu() -> None:
    k = 64
    x = torch.randn(4, k, dtype=torch.bfloat16)
    w_dense = torch.randn(16, k, dtype=torch.bfloat16)
    w_int8_64 = ConvRotInt8Tensor.from_hp(torch.randn(16, k, dtype=torch.bfloat16), group_size=64)
    w_gguf = GgufTensor.from_quantized(
        torch.zeros(16, 36, dtype=torch.uint8),
        quant_type=GGUFQuantizationType.Q4_0,
        logical_dtype=torch.bfloat16,
    )

    with pytest.raises(TypeError, match="dense tensor"):
        prepare_input(w_int8_64, w_dense)
    with pytest.raises(TypeError, match="does not support quantized weight type"):
        prepare_input(x, w_gguf)
    with pytest.raises(NotImplementedError, match="transposed"):
        prepare_input(x, w_int8_64.T)
    with pytest.raises(ValueError, match="2-D"):
        prepare_input(x, torch.randn(4, 16, k, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="non-scalar floating-point"):
        prepare_input(torch.tensor(1.0, dtype=torch.bfloat16), w_dense)
    with pytest.raises(ValueError, match="non-scalar floating-point"):
        prepare_input(torch.zeros(4, k, dtype=torch.int8), w_dense)
    with pytest.raises(ValueError, match="features"):
        prepare_input(torch.randn(4, k + 1, dtype=torch.bfloat16), w_dense)
    with pytest.raises(ValueError, match="logical dtype"):
        prepare_input(torch.randn(4, k, dtype=torch.float32), w_int8_64)
    with pytest.raises(ValueError, match="unsupported input activation"):
        prepare_input(x, w_dense, activation_fn="relu")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="up_first"):
        prepare_input(x, w_dense, up_first=1)  # type: ignore[arg-type]

    x_grad = x.detach().clone().requires_grad_(True)
    with pytest.raises(RuntimeError, match="autograd"):
        prepare_input(x_grad, w_int8_64)
    with pytest.raises(RuntimeError, match="autograd"):
        linear_projections(
            x, [(w_int8_64, torch.randn(16, dtype=torch.float32, requires_grad=True))]
        )

    with pytest.raises(TypeError, match="sequence"):
        linear_projections(x, w_dense)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="weight tensor or a"):
        linear_projections(x, [(w_dense, None, None)])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="bias dtype"):
        linear_projections(x, [(w_dense, torch.randn(16, dtype=torch.float32))])
    with pytest.raises(ValueError, match="bias must have shape"):
        linear_projections(x, [(w_int8_64, torch.randn(8, dtype=torch.float32))])
    with pytest.raises(ValueError, match="logical dtype"):
        linear_projections(x, [w_int8_64, torch.randn(16, k, dtype=torch.float32)])


def test_linear_prepared_incompatibility_errors_cpu() -> None:
    k = 64
    x = torch.randn(4, k, dtype=torch.bfloat16)
    w_dense = torch.randn(16, k, dtype=torch.bfloat16)
    w_int8_64 = ConvRotInt8Tensor.from_hp(torch.randn(16, k, dtype=torch.bfloat16), group_size=64)
    w_int8_16 = ConvRotInt8Tensor.from_hp(torch.randn(16, k, dtype=torch.bfloat16), group_size=16)
    scale_a = torch.tensor(0.05, dtype=torch.float32)
    scale_b = torch.tensor(0.05, dtype=torch.float32)
    w_int8_static_a = ConvRotInt8Tensor.from_hp(
        torch.randn(16, k, dtype=torch.bfloat16), group_size=64, act_per_tensor_scale=scale_a
    )
    w_int8_static_b = ConvRotInt8Tensor.from_hp(
        torch.randn(16, k, dtype=torch.bfloat16), group_size=64, act_per_tensor_scale=scale_b
    )
    w_trellis = _make_trellis_weight(16, k, block_size=64, group_size=64)
    w_nvfp4_dyn = _make_nvfp4_weight(32, k, act_quant="dynamic")
    w_nvfp4_hf = _make_nvfp4_weight(32, k, act_quant="dynamic", high_first=True)
    w_cnvfp4_dyn = _make_nvfp4_weight(32, k, act_quant="dynamic", group_size=64)

    prep_dense = prepare_input(x, w_dense)
    prep_int8_64 = prepare_input(x, w_int8_64)
    prep_int8_static = prepare_input(x, w_int8_static_a)
    prep_nvfp4 = prepare_input(x, w_nvfp4_dyn)

    with pytest.raises(TypeError, match="PreparedInput"):
        linear_prepared(x, w_dense)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="incompatible"):
        linear_prepared(prep_int8_64, w_dense)
    with pytest.raises(ValueError, match="incompatible"):
        linear_prepared(prep_dense, w_int8_64)
    with pytest.raises(ValueError, match="incompatible"):
        linear_prepared(prep_int8_64, w_int8_16)
    with pytest.raises(ValueError, match="incompatible"):
        linear_prepared(prep_int8_static, w_int8_64)
    with pytest.raises(ValueError, match="incompatible"):
        linear_prepared(prep_int8_static, w_int8_static_b)
    with pytest.raises(ValueError, match="incompatible"):
        linear_prepared(prep_int8_static, w_trellis)
    with pytest.raises(ValueError, match="incompatible"):
        linear_prepared(prep_nvfp4, w_trellis)
    with pytest.raises(ValueError, match="incompatible"):
        linear_prepared(prep_nvfp4, w_cnvfp4_dyn)
    with pytest.raises(ValueError, match="incompatible"):
        linear_prepared(prep_nvfp4, w_nvfp4_hf)
    with pytest.raises(ValueError, match="width"):
        linear_prepared(prep_dense, torch.randn(16, 32, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="logical dtype"):
        linear_prepared(prep_dense, torch.randn(16, k, dtype=torch.float32))
    with pytest.raises(TypeError, match="dense tensor or None"):
        linear_prepared(prep_int8_64, w_int8_64, w_int8_64)


# ---------------------------------------------------------------------------
# GPU contracts: bit-exact Trellis W8A8, shared prep, mixed formats, compile, CUDAGraph
# ---------------------------------------------------------------------------


@_trellis_w8a8
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("variable_rows", [False, True])
@pytest.mark.parametrize("rows", [0, 1, 4, 8, 16, 64, 300])
def test_trellis_prepared_linear_gpu_bit_exact_and_zero_redundant_prep(
    dtype: torch.dtype,
    variable_rows: bool,
    rows: int,
) -> None:
    torch.manual_seed(41)
    device = torch.device("cuda")
    w = _make_trellis_weight(
        128,
        256,
        block_size=256,
        group_size=256,
        dtype=dtype,
        device=device,
        variable_rows=variable_rows,
    )
    bias = torch.randn(128, device=device, dtype=torch.float32)
    x = torch.randn(rows, 256, device=device, dtype=dtype)

    prep = prepare_input(x, w)
    assert prep.format == "convrot_int8"
    assert prep.data.dtype is torch.int8
    assert prep.scale is not None
    assert prep.scale.dtype is torch.float32
    assert prep.input_scale_source is None

    # Warm up once, then verify linear_prepared launches zero rotate/quantize prep kernels.
    out = linear_prepared(prep, w, bias)
    out, launches = _record_triton_launches(lambda: linear_prepared(prep, w, bias))
    assert not any(_is_int8_prep_kernel(name) for name in launches), launches

    ref_trellis = F.linear(x, w, bias)
    assert torch.equal(out, ref_trellis)

    w_int8 = _decode_trellis_as_int8(w)
    ref_int8 = F.linear(x, w_int8, bias)
    assert torch.equal(out, ref_int8)


@_trellis_w8a8
@pytest.mark.parametrize("block_size", [224, 256])
def test_trellis_prepared_linear_gpu_3d_and_scratch_fallback(block_size: int) -> None:
    torch.manual_seed(43)
    device = torch.device("cuda")
    in_features = block_size * 2
    group_size = 64 if in_features % 64 == 0 else 16
    w = _make_trellis_weight(
        64, in_features, block_size=block_size, group_size=group_size, device=device
    )
    x = torch.randn(2, 5, in_features, device=device, dtype=torch.bfloat16)

    prep = prepare_input(x, w)
    assert prep.format == "convrot_int8"
    out = linear_prepared(prep, w)
    assert out.shape == (2, 5, 64)
    assert torch.equal(out, F.linear(x, w))


@_trellis_w8a8
def test_linear_projections_shares_single_prep_across_trellis_int8_and_mixed_gpu() -> None:
    torch.manual_seed(47)
    device = torch.device("cuda")
    x = torch.randn(16, 256, device=device, dtype=torch.bfloat16)

    # 1. Three ConvRotTrellisTensor siblings (Q/K/V) share one rotation + quantization launch.
    wq = _make_trellis_weight(128, 256, block_size=256, group_size=256, device=device, seed=1)
    wk = _make_trellis_weight(64, 256, block_size=256, group_size=256, device=device, seed=2)
    wv = _make_trellis_weight(
        64, 256, block_size=256, group_size=256, device=device, variable_rows=True, seed=3
    )
    bq = torch.randn(128, device=device, dtype=torch.bfloat16)
    _ = linear_projections(x, [(wq, bq), wk, wv])
    (oq, ok, ov), launches = _record_triton_launches(
        lambda: linear_projections(x, [(wq, bq), wk, wv])
    )
    prep_launches = [name for name in launches if _is_int8_prep_kernel(name)]
    assert len(prep_launches) == 1, launches
    assert torch.equal(oq, F.linear(x, wq, bq))
    assert torch.equal(ok, F.linear(x, wk))
    assert torch.equal(ov, F.linear(x, wv))

    # 2. Mixed ConvRotTrellisTensor + dynamic ConvRotInt8Tensor (same group_size) share 1 prep!
    w_int8 = ConvRotInt8Tensor.from_hp(
        torch.randn(128, 256, device=device, dtype=torch.bfloat16), group_size=256
    )
    _ = linear_projections(x, [wq, w_int8])
    (ot, oi), mixed_launches = _record_triton_launches(lambda: linear_projections(x, [wq, w_int8]))
    mixed_prep = [name for name in mixed_launches if _is_int8_prep_kernel(name)]
    assert len(mixed_prep) == 1, mixed_launches
    assert torch.equal(ot, F.linear(x, wq))
    assert torch.equal(oi, F.linear(x, w_int8))

    # 3. Heterogeneous mix:
    #    - wq (Trellis gs=256) + w_int8 (Int8 gs=256 dynamic) -> 1 shared prep
    #    - w_t64 (Trellis gs=64) -> 1 prep
    #    - w_s_a1, w_s_a2 (Int8 gs=256 static scale_a) -> 1 shared prep
    #    - w_s_b (Int8 gs=256 static scale_b) -> 1 prep
    #    - w_dense -> 0 Triton prep kernels
    #    Total INT8 prep launches = 4 across 7 projections.
    w_t64 = _make_trellis_weight(64, 256, block_size=128, group_size=64, device=device, seed=4)
    scale_a = torch.tensor(0.05, device=device, dtype=torch.float32)
    scale_b = torch.tensor(0.08, device=device, dtype=torch.float32)
    w_s_a1 = ConvRotInt8Tensor.from_hp(
        torch.randn(64, 256, device=device, dtype=torch.bfloat16),
        group_size=256,
        act_per_tensor_scale=scale_a,
    )
    w_s_a2 = ConvRotInt8Tensor.from_hp(
        torch.randn(64, 256, device=device, dtype=torch.bfloat16),
        group_size=256,
        act_per_tensor_scale=scale_a,
    )
    w_s_b = ConvRotInt8Tensor.from_hp(
        torch.randn(64, 256, device=device, dtype=torch.bfloat16),
        group_size=256,
        act_per_tensor_scale=scale_b,
    )
    w_dense = torch.randn(32, 256, device=device, dtype=torch.bfloat16)
    specs = [wq, w_int8, w_t64, w_s_a1, w_s_a2, w_s_b, w_dense]
    _ = linear_projections(x, specs)
    outs, hetero_launches = _record_triton_launches(lambda: linear_projections(x, specs))
    hetero_prep = [name for name in hetero_launches if _is_int8_prep_kernel(name)]
    assert len(hetero_prep) == 4, hetero_launches
    for out, weight in zip(outs, specs, strict=True):
        if weight is w_dense:
            assert torch.allclose(out, F.linear(x, weight), atol=1e-3, rtol=1e-3)
        else:
            assert torch.equal(out, F.linear(x, weight))


@_trellis_w8a8
@pytest.mark.parametrize(
    ("activation_fn", "up_first"),
    [("gelu_tanh", False), ("swiglu", False), ("swiglu", True)],
)
def test_activated_prepared_linear_gpu(activation_fn: str, up_first: bool) -> None:
    torch.manual_seed(53)
    device = torch.device("cuda")
    k = 256
    width = k * (2 if activation_fn == "swiglu" else 1)
    x = torch.randn(16, width, device=device, dtype=torch.bfloat16)

    w_trellis = _make_trellis_weight(128, k, block_size=256, group_size=256, device=device)
    w_trellis_int8 = _decode_trellis_as_int8(w_trellis)
    w_int8 = ConvRotInt8Tensor.from_hp(
        torch.randn(128, k, device=device, dtype=torch.bfloat16), group_size=256
    )
    w_dense = torch.randn(64, k, device=device, dtype=torch.bfloat16)

    ot, oi, od = linear_projections(
        x, [w_trellis, w_int8, w_dense], activation_fn=activation_fn, up_first=up_first
    )
    assert torch.equal(
        ot, convrot_int8_linear(x, w_trellis_int8, activation_fn=activation_fn, up_first=up_first)
    )
    assert torch.equal(
        oi, convrot_int8_linear(x, w_int8, activation_fn=activation_fn, up_first=up_first)
    )
    expected_act = _apply_reference_activation(x, activation_fn, up_first=up_first)
    assert torch.allclose(od, F.linear(expected_act, w_dense), atol=1e-2, rtol=1e-2)


@_sm120
@pytest.mark.parametrize(
    ("activation_fn", "up_first"),
    [(None, False), ("gelu_tanh", False), ("swiglu", False), ("swiglu", True)],
)
def test_nvfp4_and_convrot_nvfp4_prepared_and_projections_gpu(
    activation_fn: str | None,
    up_first: bool,
) -> None:
    torch.manual_seed(59)
    device = torch.device("cuda")
    k = 256
    width = k * (2 if activation_fn == "swiglu" else 1)
    x = torch.randn(16, width, device=device, dtype=torch.bfloat16)

    w_nv1 = _make_nvfp4_weight(128, k, device=device, act_quant="dynamic", seed=1)
    w_nv2 = _make_nvfp4_weight(128, k, device=device, act_quant="dynamic", seed=2)
    b_nv1 = torch.randn(128, device=device, dtype=torch.bfloat16)
    scale_s = torch.tensor(0.5, device=device, dtype=torch.float32)
    w_nv_s1 = _make_nvfp4_weight(
        128, k, device=device, act_quant="static", act_per_tensor_scale=scale_s, seed=3
    )
    w_nv_s2 = _make_nvfp4_weight(
        128, k, device=device, act_quant="static", act_per_tensor_scale=scale_s, seed=4
    )
    w_cnv1 = _make_nvfp4_weight(128, k, device=device, act_quant="dynamic", group_size=64, seed=5)
    w_cnv2 = _make_nvfp4_weight(128, k, device=device, act_quant="dynamic", group_size=64, seed=6)
    w_w4a16 = _make_nvfp4_weight(128, k, device=device, act_quant=None, seed=7)

    # Verify single prep launch across matching dynamic NVFP4 siblings
    _ = linear_projections(
        x, [(w_nv1, b_nv1), w_nv2], activation_fn=activation_fn, up_first=up_first
    )
    (o1, o2), launches = _record_triton_launches(
        lambda: linear_projections(
            x, [(w_nv1, b_nv1), w_nv2], activation_fn=activation_fn, up_first=up_first
        )
    )
    _, single_nv_launches = _record_triton_launches(
        lambda: prepare_input(x, w_nv1, activation_fn=activation_fn, up_first=up_first)
    )
    assert len(single_nv_launches) > 0
    assert len(launches) == len(single_nv_launches), (launches, single_nv_launches)

    # Verify single prep launch across matching ConvRot NVFP4 siblings
    _ = linear_projections(x, [w_cnv1, w_cnv2], activation_fn=activation_fn, up_first=up_first)
    (c1, c2), c_launches = _record_triton_launches(
        lambda: linear_projections(
            x, [w_cnv1, w_cnv2], activation_fn=activation_fn, up_first=up_first
        )
    )
    _, single_c_launches = _record_triton_launches(
        lambda: prepare_input(x, w_cnv1, activation_fn=activation_fn, up_first=up_first)
    )
    assert len(single_c_launches) > 0
    assert len(c_launches) == len(single_c_launches), (c_launches, single_c_launches)

    # Static NVFP4 siblings + W4A16
    s1, s2, a16 = linear_projections(
        x, [w_nv_s1, w_nv_s2, w_w4a16], activation_fn=activation_fn, up_first=up_first
    )
    if activation_fn is None:
        assert torch.equal(o1, F.linear(x, w_nv1, b_nv1))
        assert torch.equal(o2, F.linear(x, w_nv2))
        assert torch.equal(c1, F.linear(x, w_cnv1))
        assert torch.equal(c2, F.linear(x, w_cnv2))
        assert torch.equal(s1, F.linear(x, w_nv_s1))
        assert torch.equal(s2, F.linear(x, w_nv_s2))
        assert torch.equal(a16, F.linear(x, w_w4a16))
    else:
        expected_act = _apply_reference_activation(x, activation_fn, up_first=up_first)
        expected_act_fp32 = _apply_reference_activation_fp32(x, activation_fn, up_first=up_first)
        assert torch.allclose(a16, F.linear(expected_act, w_w4a16), atol=1e-2, rtol=1e-2)
        assert torch.allclose(
            o1,
            F.linear(expected_act_fp32, w_nv1.to(torch.float32), b_nv1).to(x.dtype),
            atol=5e-2,
            rtol=5e-2,
        )
        assert torch.allclose(
            c1,
            F.linear(expected_act_fp32, w_cnv1.to(torch.float32)).to(x.dtype),
            atol=5e-2,
            rtol=5e-2,
        )

    # Empty batch on GPU
    x_empty = torch.randn(0, width, device=device, dtype=torch.bfloat16)
    e1, e2 = linear_projections(
        x_empty, [w_nv1, w_cnv1], activation_fn=activation_fn, up_first=up_first
    )
    assert e1.shape == (0, 128)
    assert e2.shape == (0, 128)


@_trellis_w8a8
def test_autocast_parity_gpu() -> None:
    torch.manual_seed(61)
    device = torch.device("cuda")
    x_fp32 = torch.randn(8, 256, device=device, dtype=torch.float32)
    w_trellis = _make_trellis_weight(
        64, 256, block_size=256, group_size=256, dtype=torch.bfloat16, device=device
    )
    w_int8 = ConvRotInt8Tensor.from_hp(
        torch.randn(64, 256, device=device, dtype=torch.bfloat16), group_size=256
    )
    w_dense = torch.randn(32, 256, device=device, dtype=torch.float32)
    b_t = torch.randn(64, device=device, dtype=torch.float32)
    b_d = torch.randn(32, device=device, dtype=torch.float32)

    with torch.autocast("cuda", dtype=torch.bfloat16):
        ot, oi, od = linear_projections(x_fp32, [(w_trellis, b_t), w_int8, (w_dense, b_d)])
        rt = F.linear(x_fp32, w_trellis, b_t)
        ri = F.linear(x_fp32, w_int8)
        rd = F.linear(x_fp32, w_dense, b_d)

    assert ot.dtype is torch.bfloat16
    assert oi.dtype is torch.bfloat16
    assert od.dtype is torch.bfloat16
    assert torch.equal(ot, rt)
    assert torch.equal(oi, ri)
    assert torch.allclose(od, rd, atol=1e-3, rtol=1e-3)


@_int8_gpu
@pytest.mark.parametrize(
    ("capability", "expected_format"),
    [
        ((7, 5), "dense"),
        ((8, 0), "convrot_int8"),
        ((8, 6), "convrot_int8"),
        ((8, 9), "convrot_int8"),
        ((9, 0), "convrot_int8"),
        ((12, 0), "convrot_int8"),
    ],
)
def test_trellis_cuda_capability_gate(
    monkeypatch: pytest.MonkeyPatch,
    capability: tuple[int, int],
    expected_format: str,
) -> None:
    if torch.version.hip is not None:
        pytest.skip("CUDA capability gate test runs on NVIDIA CUDA builds")
    device = torch.device("cuda")
    x = torch.randn(4, 256, device=device, dtype=torch.bfloat16)
    w = _make_trellis_weight(64, 256, block_size=256, group_size=256, device=device)

    mock_cuda_target(monkeypatch, capability)
    prep = prepare_input(x, w)
    assert prep.format == expected_format


@_trellis_w8a8
@pytest.mark.parametrize("variable_rows", [False, True])
@pytest.mark.parametrize("with_bias", [False, True])
def test_opcheck_convrot_trellis_linear_raw_and_prepared_gpu(
    variable_rows: bool,
    with_bias: bool,
) -> None:
    torch.manual_seed(67)
    device = torch.device("cuda")
    w = _make_trellis_weight(
        64, 256, block_size=256, group_size=256, device=device, variable_rows=variable_rows
    )
    bias = torch.randn(64, device=device, dtype=torch.bfloat16) if with_bias else None
    x = torch.randn(16, 256, device=device, dtype=torch.bfloat16)
    prep = prepare_input(x, w)
    assert prep.format == "convrot_int8"
    assert prep.scale is not None

    torch.library.opcheck(
        torch.ops.piper_kernels.convrot_trellis_linear.default,
        (
            x,
            w.bitstreams,
            w.block_scales,
            w.scale,
            w.row_offsets,
            bias,
            w.block_size,
            w.group_size,
        ),
    )
    torch.library.opcheck(
        torch.ops.piper_kernels.convrot_trellis_linear.default,
        (
            prep.data,
            w.bitstreams,
            w.block_scales,
            w.scale,
            w.row_offsets,
            bias,
            w.block_size,
            w.group_size,
            prep.scale,
            w.dtype,
        ),
    )


@_trellis_w8a8
def test_torch_compile_fullgraph_dynamic_and_single_prep_gpu() -> None:
    torch.manual_seed(71)
    device = torch.device("cuda")
    w_trellis = _make_trellis_weight(128, 256, block_size=256, group_size=256, device=device)
    w_int8 = ConvRotInt8Tensor.from_hp(
        torch.randn(128, 256, device=device, dtype=torch.bfloat16), group_size=256
    )
    w_dense = torch.randn(64, 256, device=device, dtype=torch.bfloat16)
    bias = torch.randn(128, device=device, dtype=torch.bfloat16)

    counter = CompileCounterWithBackend("inductor")

    def fn(inp: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return linear_projections(inp, [(w_trellis, bias), w_int8, w_dense])

    compiled = torch.compile(fn, backend=counter, fullgraph=True, dynamic=True)
    for rows in (2, 4, 16, 32):
        xi = torch.randn(rows, 256, device=device, dtype=torch.bfloat16)
        (ct, ci, cd), launches = _record_triton_launches(lambda xi=xi: compiled(xi))
        assert len([n for n in launches if _is_int8_prep_kernel(n)]) == 1, (rows, launches)
        assert torch.equal(ct, F.linear(xi, w_trellis, bias))
        assert torch.equal(ci, F.linear(xi, w_int8))
        assert torch.allclose(cd, F.linear(xi, w_dense), atol=1e-2, rtol=1e-2)
    assert counter.frame_count == 1
    x1 = torch.randn(1, 256, device=device, dtype=torch.bfloat16)
    (ct1, ci1, cd1), launches1 = _record_triton_launches(lambda: compiled(x1))
    assert len([n for n in launches1 if _is_int8_prep_kernel(n)]) == 1, launches1
    assert torch.equal(ct1, F.linear(x1, w_trellis, bias))
    assert torch.equal(ci1, F.linear(x1, w_int8))
    assert torch.allclose(cd1, F.linear(x1, w_dense), atol=1e-2, rtol=1e-2)


@_sm120
def test_torch_compile_fullgraph_dynamic_nvfp4_gpu() -> None:
    torch.manual_seed(73)
    device = torch.device("cuda")
    w_nv1 = _make_nvfp4_weight(128, 256, device=device, act_quant="dynamic", seed=1)
    w_nv2 = _make_nvfp4_weight(128, 256, device=device, act_quant="dynamic", seed=2)
    w_cnv = _make_nvfp4_weight(128, 256, device=device, act_quant="dynamic", group_size=64, seed=3)

    counter = CompileCounterWithBackend("inductor")

    def fn(inp: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return linear_projections(inp, [w_nv1, w_nv2, w_cnv])

    compiled = torch.compile(fn, backend=counter, fullgraph=True, dynamic=True)
    for rows in (2, 8, 16):
        xi = torch.randn(rows, 256, device=device, dtype=torch.bfloat16)
        o1, o2, oc = compiled(xi)
        assert torch.equal(o1, F.linear(xi, w_nv1))
        assert torch.equal(o2, F.linear(xi, w_nv2))
        assert torch.equal(oc, F.linear(xi, w_cnv))
    assert counter.frame_count == 1


@_trellis_w8a8
def test_cudagraph_capture_and_replay_gpu() -> None:
    torch.manual_seed(79)
    device = torch.device("cuda")
    w_trellis = _make_trellis_weight(128, 256, block_size=256, group_size=256, device=device)
    w_int8 = ConvRotInt8Tensor.from_hp(
        torch.randn(128, 256, device=device, dtype=torch.bfloat16), group_size=256
    )
    w_dense = torch.randn(64, 256, device=device, dtype=torch.bfloat16)
    static_x = torch.randn(16, 256, device=device, dtype=torch.bfloat16)

    # Warm up kernels on a side stream before CUDA Graph capture.
    warmup_stream = torch.cuda.Stream(device=device)
    warmup_stream.wait_stream(torch.cuda.current_stream(device=device))
    with torch.cuda.stream(warmup_stream):
        _ = linear_projections(static_x, [w_trellis, w_int8, w_dense])
    torch.cuda.current_stream(device=device).wait_stream(warmup_stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_t, out_i, out_d = linear_projections(static_x, [w_trellis, w_int8, w_dense])

    for step in range(3):
        new_x = torch.randn(16, 256, device=device, dtype=torch.bfloat16) * (step + 1)
        static_x.copy_(new_x)
        graph.replay()
        assert torch.equal(out_t, F.linear(new_x, w_trellis))
        assert torch.equal(out_i, F.linear(new_x, w_int8))
        assert torch.allclose(out_d, F.linear(new_x, w_dense), atol=1e-2, rtol=1e-2)


class _InputCastCounter(TorchDispatchMode):
    def __init__(self, target: torch.Tensor) -> None:
        self.target = target
        self.count = 0

    def __torch_dispatch__(
        self,
        func: object,
        types: tuple[type, ...],
        args: tuple[object, ...] = (),
        kwargs: dict[str, object] | None = None,
    ) -> object:
        if func is torch.ops.aten._to_copy.default and args and args[0] is self.target:
            self.count += 1
        return func(*args, **(kwargs or {}))  # type: ignore[operator]


def test_autocast_linear_projections_casts_input_once_cpu() -> None:
    torch.manual_seed(83)
    x_fp32 = torch.randn(6, 64, dtype=torch.float32)
    w1 = ConvRotInt8Tensor.from_hp(torch.randn(32, 64, dtype=torch.bfloat16), group_size=64)
    w2 = ConvRotInt8Tensor.from_hp(torch.randn(16, 64, dtype=torch.bfloat16), group_size=64)
    w3 = torch.randn(24, 64, dtype=torch.float32)
    b3 = torch.randn(24, dtype=torch.float32)

    counter = _InputCastCounter(x_fp32)
    with torch.autocast("cpu", dtype=torch.bfloat16), counter:
        o1, o2, o3 = linear_projections(x_fp32, [w1, w2, (w3, b3)])
    assert counter.count == 1
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert torch.equal(o1, F.linear(x_fp32, w1))
        assert torch.equal(o2, F.linear(x_fp32, w2))
        assert torch.allclose(o3, F.linear(x_fp32, w3, b3), atol=1e-3, rtol=1e-3)

    # Failing validation on a later sibling performs zero input casts.
    bad_w = torch.randn(16, 32, dtype=torch.bfloat16)
    fail_counter = _InputCastCounter(x_fp32)
    with (
        torch.autocast("cpu", dtype=torch.bfloat16),
        fail_counter,
        pytest.raises(ValueError, match="features"),
    ):
        linear_projections(x_fp32, [w1, bad_w])
    assert fail_counter.count == 0


@_trellis_w8a8
def test_autocast_linear_projections_casts_input_once_gpu() -> None:
    torch.manual_seed(89)
    device = torch.device("cuda")
    x_fp32 = torch.randn(8, 256, device=device, dtype=torch.float32)
    wq = _make_trellis_weight(
        64, 256, block_size=256, group_size=256, dtype=torch.bfloat16, device=device, seed=1
    )
    wk = _make_trellis_weight(
        64, 256, block_size=256, group_size=256, dtype=torch.bfloat16, device=device, seed=2
    )
    wv = ConvRotInt8Tensor.from_hp(
        torch.randn(64, 256, device=device, dtype=torch.bfloat16), group_size=256
    )

    counter = _InputCastCounter(x_fp32)
    with torch.autocast("cuda", dtype=torch.bfloat16), counter:
        oq, ok, ov = linear_projections(x_fp32, [wq, wk, wv])
    assert counter.count == 1
    with torch.autocast("cuda", dtype=torch.bfloat16):
        assert torch.equal(oq, F.linear(x_fp32, wq))
        assert torch.equal(ok, F.linear(x_fp32, wk))
        assert torch.equal(ov, F.linear(x_fp32, wv))


@_gpu
def test_torch_compile_convrot_int8_preserves_portable_fallback_on_sm70_gpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if torch.version.hip is not None:
        pytest.skip("SM70 capability mock runs on NVIDIA CUDA builds")
    torch.manual_seed(97)
    device = torch.device("cuda")
    w1 = ConvRotInt8Tensor.from_hp(
        torch.randn(64, 128, device=device, dtype=torch.bfloat16), group_size=64
    )
    w2 = ConvRotInt8Tensor.from_hp(
        torch.randn(32, 128, device=device, dtype=torch.bfloat16), group_size=64
    )
    b1 = torch.randn(64, device=device, dtype=torch.bfloat16)

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device=None: (7, 0))

    captured_targets: list[object] = []

    def _capture_eager(
        gm: torch.fx.GraphModule, _example_inputs: list[torch.Tensor]
    ) -> torch.fx.GraphModule:
        captured_targets.extend(
            node.target for node in gm.graph.nodes if node.op == "call_function"
        )
        return gm

    @torch.compile(backend=_capture_eager, fullgraph=True, dynamic=True)
    def compiled_fn(inp: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return linear_projections(inp, [(w1, b1), w2])

    for rows in (2, 4, 8):
        xi = torch.randn(rows, 128, device=device, dtype=torch.bfloat16)
        c1, c2 = compiled_fn(xi)
        e1, e2 = linear_projections(xi, [(w1, b1), w2])
        assert torch.allclose(c1, e1, atol=1e-2, rtol=1e-2)
        assert torch.allclose(c2, e2, atol=1e-2, rtol=1e-2)
    assert torch.ops.piper_kernels.convrot_int8_linear_prepared.default not in captured_targets


@pytest.mark.parametrize("mode", ["meta", "fake"])
def test_scale_alias_compatibility_on_meta_and_fake_tensor(mode: str) -> None:
    if mode == "meta":
        base = torch.empty(2, dtype=torch.float32, device="meta")
        w1 = ConvRotInt8Tensor.from_quantized(
            torch.empty(32, 64, dtype=torch.int8, device="meta"),
            torch.empty(32, 1, dtype=torch.float32, device="meta"),
            group_size=64,
            logical_dtype=torch.bfloat16,
            act_per_tensor_scale=base[0],
        )
        w2 = ConvRotInt8Tensor.from_quantized(
            torch.empty(16, 64, dtype=torch.int8, device="meta"),
            torch.empty(16, 1, dtype=torch.float32, device="meta"),
            group_size=64,
            logical_dtype=torch.bfloat16,
            act_per_tensor_scale=base[0].view(()),
        )
        w_other = ConvRotInt8Tensor.from_quantized(
            torch.empty(16, 64, dtype=torch.int8, device="meta"),
            torch.empty(16, 1, dtype=torch.float32, device="meta"),
            group_size=64,
            logical_dtype=torch.bfloat16,
            act_per_tensor_scale=base[1],
        )
        x = torch.empty(4, 64, dtype=torch.bfloat16, device="meta")
        prep = prepare_input(x, w1)
        out = linear_prepared(prep, w2)
        assert out.shape == (4, 16)
        with pytest.raises(ValueError, match="incompatible"):
            linear_prepared(prep, w_other)
        return

    with FakeTensorMode():
        base = torch.empty(2, dtype=torch.float32, device="cuda")
        w1 = ConvRotInt8Tensor.from_quantized(
            torch.empty(32, 64, dtype=torch.int8, device="cuda"),
            torch.empty(32, 1, dtype=torch.float32, device="cuda"),
            group_size=64,
            logical_dtype=torch.bfloat16,
            act_per_tensor_scale=base[0],
        )
        w2 = ConvRotInt8Tensor.from_quantized(
            torch.empty(16, 64, dtype=torch.int8, device="cuda"),
            torch.empty(16, 1, dtype=torch.float32, device="cuda"),
            group_size=64,
            logical_dtype=torch.bfloat16,
            act_per_tensor_scale=base[0].view(()),
        )
        w_other = ConvRotInt8Tensor.from_quantized(
            torch.empty(16, 64, dtype=torch.int8, device="cuda"),
            torch.empty(16, 1, dtype=torch.float32, device="cuda"),
            group_size=64,
            logical_dtype=torch.bfloat16,
            act_per_tensor_scale=base[1],
        )
        x = torch.empty(4, 64, dtype=torch.bfloat16, device="cuda")
        prep = prepare_input(x, w1)
        out = linear_prepared(prep, w2)
        assert out.shape == (4, 16)
        with pytest.raises(ValueError, match="incompatible"):
            linear_prepared(prep, w_other)


@_int8_gpu
def test_torch_compile_preserves_scale_alias_reuse_and_guards_soundness_gpu() -> None:
    torch.manual_seed(101)
    device = torch.device("cuda")
    base_scale = torch.tensor([0.05, 0.08], device=device, dtype=torch.float32)
    distinct_scale = torch.tensor(0.05, device=device, dtype=torch.float32)
    w1 = ConvRotInt8Tensor.from_hp(
        torch.randn(64, 256, device=device, dtype=torch.bfloat16),
        group_size=256,
        act_per_tensor_scale=base_scale[0],
    )
    w2 = ConvRotInt8Tensor.from_hp(
        torch.randn(64, 256, device=device, dtype=torch.bfloat16),
        group_size=256,
        act_per_tensor_scale=base_scale[0].view(()),
    )
    w_distinct = ConvRotInt8Tensor.from_hp(
        torch.randn(64, 256, device=device, dtype=torch.bfloat16),
        group_size=256,
        act_per_tensor_scale=distinct_scale,
    )

    # 1. Explicit prepare_input + linear_prepared across aliased scale views under compile.
    counter = CompileCounterWithBackend("inductor")

    def reuse_fn(inp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        prep = prepare_input(inp, w1)
        return linear_prepared(prep, w1), linear_prepared(prep, w2)

    compiled_reuse = torch.compile(reuse_fn, backend=counter, fullgraph=True, dynamic=True)
    for rows in (3, 8, 16):
        xi = torch.randn(rows, 256, device=device, dtype=torch.bfloat16)
        (y1, y2), launches = _record_triton_launches(lambda xi=xi: compiled_reuse(xi))
        assert len([n for n in launches if _is_int8_prep_kernel(n)]) == 1, (rows, launches)
        assert torch.equal(y1, F.linear(xi, w1))
        assert torch.equal(y2, F.linear(xi, w2))
    assert counter.frame_count == 1

    # 2. linear_projections shares one prep across aliased scale views under compile.
    @torch.compile(fullgraph=True, dynamic=True)
    def proj_fn(inp: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return linear_projections(inp, [w1, w2])

    x_test = torch.randn(8, 256, device=device, dtype=torch.bfloat16)
    _ = proj_fn(x_test)
    (p1, p2), proj_launches = _record_triton_launches(lambda: proj_fn(x_test))
    assert len([n for n in proj_launches if _is_int8_prep_kernel(n)]) == 1, proj_launches
    assert torch.equal(p1, F.linear(x_test, w1))
    assert torch.equal(p2, F.linear(x_test, w2))

    # 3. Guard soundness: compiling with aliased arg weights must still reject non-aliased weights.
    @torch.compile(fullgraph=True)
    def arg_reuse_fn(
        inp: torch.Tensor, wa: ConvRotInt8Tensor, wb: ConvRotInt8Tensor
    ) -> torch.Tensor:
        prep = prepare_input(inp, wa)
        return linear_prepared(prep, wb)

    assert torch.equal(arg_reuse_fn(x_test, w1, w2), F.linear(x_test, w2))
    with pytest.raises((ValueError, torch._dynamo.exc.Unsupported), match="incompatible"):
        arg_reuse_fn(x_test, w1, w_distinct)


@_sm120
def test_torch_compile_preserves_nvfp4_scale_alias_reuse_gpu() -> None:
    torch.manual_seed(103)
    device = torch.device("cuda")
    base_scale = torch.tensor([0.5, 0.8], device=device, dtype=torch.float32)
    w1 = _make_nvfp4_weight(
        128, 256, device=device, act_quant="static", act_per_tensor_scale=base_scale[0], seed=1
    )
    w2 = _make_nvfp4_weight(
        128,
        256,
        device=device,
        act_quant="static",
        act_per_tensor_scale=base_scale[0].view(()),
        seed=2,
    )

    @torch.compile(fullgraph=True, dynamic=True)
    def fn(inp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        prep = prepare_input(inp, w1)
        return linear_prepared(prep, w1), linear_prepared(prep, w2)

    for rows in (3, 8, 16):
        xi = torch.randn(rows, 256, device=device, dtype=torch.bfloat16)
        o1, o2 = fn(xi)
        assert torch.equal(o1, F.linear(xi, w1))
        assert torch.equal(o2, F.linear(xi, w2))


def test_torch_compile_dense_nn_parameter_fullgraph() -> None:
    torch.manual_seed(104)
    w = torch.nn.Parameter(torch.randn(16, 32, dtype=torch.float32))
    b = torch.nn.Parameter(torch.randn(16, dtype=torch.float32))
    x = torch.randn(4, 32, dtype=torch.float32)

    @torch.compile(fullgraph=True, backend="eager")
    def fn(inp: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        prep = prepare_input(inp, weight)
        y1 = linear_prepared(prep, weight, bias)
        (y2,) = linear_projections(inp, [(weight, bias)])
        return y1 + y2

    expected = 2.0 * F.linear(x, w, b)
    torch.testing.assert_close(fn(x, w, b), expected)


def test_unified_prepare_input_shared_across_linear_ffn_and_moe_cpu() -> None:
    from piper_kernels.ffn import ffn  # noqa: PLC0415
    from piper_kernels.moe import MoEWeights, moe_ffn  # noqa: PLC0415

    torch.manual_seed(105)
    hidden, inter, slots = 64, 64, 3
    w_router = ConvRotInt8Tensor.from_hp(
        torch.randn(slots, hidden, dtype=torch.bfloat16) * 0.1, group_size=64
    )
    w_shared_gu = ConvRotInt8Tensor.from_hp(
        torch.randn(2 * inter, hidden, dtype=torch.bfloat16) * 0.1, group_size=64
    )
    w_shared_down = ConvRotInt8Tensor.from_hp(
        torch.randn(hidden, inter, dtype=torch.bfloat16) * 0.1, group_size=64
    )
    moe_weights = MoEWeights.from_hp(
        torch.randn(slots, 2 * inter, hidden, dtype=torch.bfloat16) * 0.1,
        torch.randn(slots, hidden, inter, dtype=torch.bfloat16) * 0.1,
        weight_format="convrot_int8",
        group_size=64,
    )

    for shape in ((2, hidden), (2, 3, hidden)):
        x = torch.randn(shape, dtype=torch.bfloat16) * 0.25
        topk_ids = torch.randint(0, slots, (*shape[:-1], 2), dtype=torch.int64)
        topk_weights = torch.full((*shape[:-1], 2), 0.5, dtype=torch.bfloat16)

        prep = prepare_input(x, moe_weights)
        assert isinstance(prep, PreparedInput)
        assert prep.format == "convrot_int8"
        assert prep.data.shape == shape
        assert prep.scale is not None
        assert prep.scale.shape == shape[:-1]

        router_out = linear_prepared(prep, w_router)
        shared_out = ffn(x, w_shared_gu, w_shared_down, prepared_input=prep)
        routed_out = moe_ffn(x, moe_weights, topk_ids, topk_weights, prepared_input=prep)

        assert torch.equal(router_out, F.linear(x, w_router))
        assert torch.equal(shared_out, ffn(x, w_shared_gu, w_shared_down))
        assert torch.equal(routed_out, moe_ffn(x, moe_weights, topk_ids, topk_weights))

    # Validation boundaries between MoE and linear/FFN preparation contracts.
    x2d = torch.randn(2, hidden, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="activation_fn"):
        prepare_input(x2d, moe_weights, activation_fn="swiglu")
    with pytest.raises(ValueError, match="up_first"):
        prepare_input(x2d, moe_weights, up_first=True)

    # convrot_rotated snapshot is valid for MoE but rejected by linear_prepared and ffn.
    cnv_moe = MoEWeights.from_hp(
        torch.randn(slots, 2 * inter, hidden, dtype=torch.bfloat16) * 0.1,
        torch.randn(slots, hidden, inter, dtype=torch.bfloat16) * 0.1,
        weight_format="convrot_nvfp4_w4a16",
        group_size=64,
    )
    rot_prep = prepare_input(x2d, cnv_moe)
    assert rot_prep.format == "convrot_rotated"
    assert rot_prep.scale is None
    with pytest.raises(ValueError, match="incompatible"):
        linear_prepared(rot_prep, w_router)
    with pytest.raises(ValueError, match="incompatible"):
        ffn(x2d, w_shared_gu, w_shared_down, prepared_input=rot_prep)

    # Static-scaled ConvRot INT8 PreparedInput is rejected by dynamic-only MoE.
    w_static = ConvRotInt8Tensor.from_hp(
        torch.randn(slots, hidden, dtype=torch.bfloat16) * 0.1,
        group_size=64,
        act_per_tensor_scale=torch.tensor(0.25, dtype=torch.float32),
    )
    static_prep = prepare_input(x2d, w_static)
    ids2d = torch.zeros((2, 1), dtype=torch.int64)
    wts2d = torch.ones((2, 1), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="prepared_input"):
        moe_ffn(x2d, moe_weights, ids2d, wts2d, prepared_input=static_prep)


def _make_shared_moe_block_weights(
    moe_kind: str,
    *,
    hidden: int,
    inter: int,
    slots: int,
    device: torch.device,
) -> tuple[ConvRotInt8Tensor, torch.Tensor, torch.Tensor, object]:
    from piper_kernels.moe import MoEWeights  # noqa: PLC0415

    w_router = ConvRotInt8Tensor.from_hp(
        torch.randn(slots, hidden, dtype=torch.bfloat16) * 0.05, group_size=256
    ).to(device)
    if moe_kind == "convrot_int8":
        w_shared_gu: torch.Tensor = ConvRotInt8Tensor.from_hp(
            torch.randn(2 * inter, hidden, dtype=torch.bfloat16) * 0.05, group_size=256
        ).to(device)
        w_shared_down: torch.Tensor = ConvRotInt8Tensor.from_hp(
            torch.randn(hidden, inter, dtype=torch.bfloat16) * 0.05, group_size=256
        ).to(device)
        moe_weights = MoEWeights.from_hp(
            torch.randn(slots, 2 * inter, hidden, device=device, dtype=torch.bfloat16) * 0.05,
            torch.randn(slots, hidden, inter, device=device, dtype=torch.bfloat16) * 0.05,
            weight_format="convrot_int8",
            group_size=256,
        )
        return w_router, w_shared_gu, w_shared_down, moe_weights

    w_shared_gu = _make_trellis_weight(
        2 * inter, hidden, block_size=256, group_size=256, device=device, seed=31
    )
    w_shared_down = _make_trellis_weight(
        hidden, inter, block_size=256, group_size=256, device=device, seed=32
    )
    bpb = resolve_layout(256, 4.0).bytes_per_block
    moe_weights = MoEWeights.from_quantized(
        torch.randint(0, 256, (slots, 2 * inter, 1, bpb), device=device, dtype=torch.uint8),
        torch.full((slots, 2 * inter), 0.02, device=device, dtype=torch.float32),
        torch.randint(0, 256, (slots, hidden, 1, bpb), device=device, dtype=torch.uint8),
        torch.full((slots, hidden), 0.02, device=device, dtype=torch.float32),
        logical_dtype=torch.bfloat16,
        group_size=256,
        gate_up_block_scales=torch.randint(
            1, 64, (slots, 2 * inter, 1), device=device, dtype=torch.uint8
        ),
        down_block_scales=torch.randint(
            1, 64, (slots, hidden, 1), device=device, dtype=torch.uint8
        ),
        gate_up_block_size=256,
        down_block_size=256,
    )
    return w_router, w_shared_gu, w_shared_down, moe_weights


def _assert_shared_moe_block_compile_and_cudagraph(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w_router: ConvRotInt8Tensor,
    w_shared_gu: torch.Tensor,
    w_shared_down: torch.Tensor,
    moe_weights: object,
    *,
    slots: int,
) -> None:
    from piper_kernels.ffn import ffn  # noqa: PLC0415
    from piper_kernels.moe import MoEWeights, moe_ffn  # noqa: PLC0415

    assert isinstance(moe_weights, MoEWeights)
    hidden = x.shape[-1]
    device = x.device

    @torch.compile(fullgraph=True, dynamic=True)
    def compiled_block(
        inp: torch.Tensor, ids: torch.Tensor, wts: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        p = prepare_input(inp, moe_weights)
        r = linear_prepared(p, w_router)
        shared = ffn(inp, w_shared_gu, w_shared_down, prepared_input=p)
        routed = moe_ffn(inp, moe_weights, ids, wts, prepared_input=p)
        return r, (shared.float() + routed.float()).to(inp.dtype)

    for rows in (3, 7):
        xi = torch.randn(rows, hidden, device=device, dtype=torch.bfloat16) * 0.25
        ids_i = torch.randint(0, slots, (rows, 2), device=device, dtype=torch.int64)
        wts_i = torch.full((rows, 2), 0.5, device=device, dtype=torch.bfloat16)
        r_c, y_c = compiled_block(xi, ids_i, wts_i)
        assert torch.equal(r_c, F.linear(xi, w_router))
        ref_y = (
            ffn(xi, w_shared_gu, w_shared_down).float()
            + moe_ffn(xi, moe_weights, ids_i, wts_i).float()
        ).to(xi.dtype)
        torch.testing.assert_close(y_c, ref_y, rtol=1e-2, atol=1e-2)

    static_x = x.clone()
    static_ids = topk_ids.clone()
    static_wts = topk_weights.clone()
    static_out = torch.empty_like(static_x)
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        p_g = prepare_input(static_x, moe_weights)
        ffn(static_x, w_shared_gu, w_shared_down, out=static_out, prepared_input=p_g)
        moe_ffn(
            static_x,
            moe_weights,
            static_ids,
            static_wts,
            out=static_out,
            accumulate=True,
            prepared_input=p_g,
        )
    static_x.copy_(torch.randn_like(static_x) * 0.25)
    graph.replay()
    torch.cuda.synchronize()
    expected_g = ffn(static_x, w_shared_gu, w_shared_down)
    expected_g = moe_ffn(
        static_x, moe_weights, static_ids, static_wts, out=expected_g, accumulate=True
    )
    assert torch.equal(static_out, expected_g)


@_trellis_w8a8
@pytest.mark.parametrize("moe_kind", ["convrot_int8", "convrot_trellis"])
def test_unified_prepare_input_shared_across_linear_ffn_and_moe_gpu(moe_kind: str) -> None:
    from piper_kernels.ffn import ffn  # noqa: PLC0415
    from piper_kernels.moe import MoEWeights, moe_ffn  # noqa: PLC0415

    torch.manual_seed(106)
    device = torch.device("cuda")
    hidden, inter, slots = 256, 256, 4
    w_router, w_shared_gu, w_shared_down, moe_weights_obj = _make_shared_moe_block_weights(
        moe_kind, hidden=hidden, inter=inter, slots=slots, device=device
    )
    assert isinstance(moe_weights_obj, MoEWeights)
    moe_weights = moe_weights_obj

    x = torch.randn(4, hidden, device=device, dtype=torch.bfloat16) * 0.25
    topk_ids = torch.randint(0, slots, (4, 2), device=device, dtype=torch.int64)
    topk_weights = torch.full((4, 2), 0.5, device=device, dtype=torch.bfloat16)

    # Warm up Triton compilation before measuring launch counts.
    prep = prepare_input(x, moe_weights)
    assert prep.format == "convrot_int8"
    _ = linear_prepared(prep, w_router)
    _ = ffn(x, w_shared_gu, w_shared_down)
    _ = ffn(x, w_shared_gu, w_shared_down, prepared_input=prep)
    _ = moe_ffn(x, moe_weights, topk_ids, topk_weights)
    _ = moe_ffn(x, moe_weights, topk_ids, topk_weights, prepared_input=prep)

    def _count_preps(fn: Callable[[], _T]) -> tuple[_T, int]:
        out, launches = _record_triton_launches(fn)
        return out, len([name for name in launches if _is_int8_prep_kernel(name)])

    p, prep_count = _count_preps(lambda: prepare_input(x, moe_weights))
    assert prep_count == 1
    router_out, router_preps = _count_preps(lambda: linear_prepared(p, w_router))
    assert router_preps == 0
    expected_shared, ffn_direct_preps = _count_preps(lambda: ffn(x, w_shared_gu, w_shared_down))
    shared_out, ffn_reused_preps = _count_preps(
        lambda: ffn(x, w_shared_gu, w_shared_down, prepared_input=p)
    )
    assert ffn_reused_preps == ffn_direct_preps - 1
    expected_block, moe_direct_preps = _count_preps(
        lambda: moe_ffn(
            x,
            moe_weights,
            topk_ids,
            topk_weights,
            out=expected_shared.clone(),
            accumulate=True,
        )
    )
    block_out, moe_reused_preps = _count_preps(
        lambda: moe_ffn(
            x,
            moe_weights,
            topk_ids,
            topk_weights,
            out=shared_out.clone(),
            accumulate=True,
            prepared_input=p,
        )
    )
    assert moe_reused_preps == moe_direct_preps - 1

    assert torch.equal(router_out, F.linear(x, w_router))
    assert torch.equal(shared_out, expected_shared)
    assert torch.equal(block_out, expected_block)

    _assert_shared_moe_block_compile_and_cudagraph(
        x,
        topk_ids,
        topk_weights,
        w_router,
        w_shared_gu,
        w_shared_down,
        moe_weights,
        slots=slots,
    )
