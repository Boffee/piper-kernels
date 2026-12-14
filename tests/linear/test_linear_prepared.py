"""Contract tests for unified prepared linear inputs and shared sibling projections."""

from __future__ import annotations

import re
import sys
from collections.abc import Callable
from typing import TypeVar

import pytest
import torch
from _accelerators import (
    convrot_int8_w8a8_available,
    forbid_device_probes,
    forbid_triton_driver,
    mock_cuda_target,
    rdna4_available,
    sm80_plus_available,
)
from _nvidia_resources import compile_with_spill_stores
from torch._dynamo.testing import CompileCounterWithBackend
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.nn import functional as F  # noqa: N812
from torch.utils._python_dispatch import TorchDispatchMode

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops import (
    NormGateType,
    PreparedActivation,
    linear,
    linear_projections,
    prepare_input,
    rms_norm,
)
from piper_kernels.ops._linear.convrot.int8 import ops as int8_ops
from piper_kernels.ops._recurrent.reference import rms_norm_reference
from piper_kernels.weights import ConvRotInt8Tensor, ConvRotTrellisTensor, QuantizedWeight
from piper_kernels.weights.trellis import TrellisLayout

_T = TypeVar("_T")

_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm")
_trellis_w8a8 = pytest.mark.skipif(
    not (sm80_plus_available() or rdna4_available()),
    reason="requires NVIDIA SM80+ or AMD RDNA4 for Trellis W8A8 prepared linear",
)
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
    code_bits: float = 4.0,
    variable_rows: bool = False,
    seed: int = 17,
) -> ConvRotTrellisTensor:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    blocks_per_row = in_features // block_size
    block_scales = torch.randint(
        1, 64, (out_features, blocks_per_row), dtype=torch.uint8, generator=generator
    )
    scale = 0.05 + 0.1 * torch.rand((out_features, 1), dtype=torch.float32, generator=generator)
    if variable_rows:
        step = max(4, block_size // 16)
        lo = block_size // 4
        hi = 3 * block_size // 4
        mid = (((lo + hi) // 2) // step) * step
        choices = (lo, mid, hi)
        row_widths = [choices[idx % len(choices)] for idx in range(out_features)]
        cumulative = [0]
        for width in row_widths:
            cumulative.append(cumulative[-1] + width)
        row_offsets = torch.tensor(cumulative, dtype=torch.int32)
        bitstreams = torch.randint(
            0, 256, (cumulative[-1] * blocks_per_row,), dtype=torch.uint8, generator=generator
        )
    else:
        bytes_per_block = TrellisLayout.from_code_bits(block_size, code_bits).bytes_per_block
        row_offsets = torch.arange(out_features + 1, dtype=torch.int32) * bytes_per_block
        bitstreams = torch.randint(
            0,
            256,
            (out_features * blocks_per_row * bytes_per_block,),
            dtype=torch.uint8,
            generator=generator,
        )
    return ConvRotTrellisTensor.from_quantized(
        bitstreams.to(device),
        block_scales.to(device),
        scale.to(device),
        row_offsets.to(device),
        block_size=block_size,
        group_size=group_size,
        logical_dtype=dtype,
    )


def _decode_trellis_as_int8(weight: ConvRotTrellisTensor) -> ConvRotInt8Tensor:
    target = weight.empty_active(ConvRotInt8Tensor, device=weight.device)
    assert isinstance(target, ConvRotInt8Tensor)
    weight.transcode_into(target)
    return target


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
    return "unquantized" not in lower and any(tok in lower for tok in ("rotate", "quantize"))


# ---------------------------------------------------------------------------
# CPU dense contracts & quantized/fused-norm CPU rejection
# ---------------------------------------------------------------------------


def test_linear_prepared_cpu_rejects_quantized_and_fused_norm_without_mutation() -> None:
    torch.manual_seed(0)
    x = torch.randn(4, 64, dtype=torch.bfloat16)
    w_dense = torch.randn(32, 64, dtype=torch.bfloat16)
    w_int8 = ConvRotInt8Tensor.from_hp(torch.randn(32, 64, dtype=torch.bfloat16), group_size=64)
    w_trellis = _make_trellis_weight(16, 64, block_size=64, group_size=64)
    nw = torch.randn(64, dtype=torch.bfloat16)

    # Plain dense linear preparation and empty projection sequences remain supported on CPU.
    assert linear_projections(x, ()) == ()
    prep_dense = prepare_input(x, w_dense)
    assert prep_dense.format == "dense"
    assert torch.equal(linear(prep_dense, w_dense), F.linear(x, w_dense))
    assert torch.equal(linear(x, w_dense), F.linear(x, w_dense))
    assert torch.equal(linear_projections(prep_dense, [w_dense])[0], F.linear(x, w_dense))

    for call in (
        lambda: prepare_input(x, w_int8),
        lambda: prepare_input(x, w_trellis),
        lambda: linear_projections(x, [w_dense, w_int8, w_trellis]),
    ):
        with pytest.raises(ValueError, match=r"requires? a supported CUDA or ROCm GPU"):
            call()

    # Quantized / fused-norm rejections must never mutate caller-owned residual storage.
    h1 = torch.randn_like(x)
    h1_orig = h1.clone()
    h1_ver = h1._version
    with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
        prepare_input(x, w_int8, residual=h1, norm_weight=nw, norm_weight_offset=1.0)
    assert torch.equal(h1, h1_orig)
    assert h1._version == h1_ver

    h2 = torch.randn_like(x)
    h2_orig = h2.clone()
    h2_ver = h2._version
    with pytest.raises(ValueError, match="require a supported CUDA or ROCm GPU"):
        linear_projections(
            x, [w_dense, w_int8, w_trellis], residual=h2, norm_weight=nw, norm_weight_offset=1.0
        )
    assert torch.equal(h2, h2_orig)
    assert h2._version == h2_ver

    h3 = torch.randn_like(x)
    h3_orig = h3.clone()
    h3_ver = h3._version
    with pytest.raises(ValueError, match="require a supported CUDA or ROCm GPU"):
        linear_projections(x, [w_dense, w_int8], residual=h3)
    assert torch.equal(h3, h3_orig)
    assert h3._version == h3_ver

    h4 = torch.randn_like(x)
    h4_orig = h4.clone()
    h4_ver = h4._version
    with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
        prepare_input(x, w_dense, residual=h4, norm_weight=nw)
    assert torch.equal(h4, h4_orig)
    assert h4._version == h4_ver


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

    prep = prepare_input(x, w1, activation=activation_fn, up_first=up_first)
    assert isinstance(prep, PreparedActivation)
    assert prep.format == "dense"
    assert prep.logical_dtype is dtype
    assert prep.leading_shape == leading_shape
    assert prep.in_features == k

    expected_act = _apply_reference_activation(x, activation_fn, up_first=up_first)
    out1 = linear(prep, w1, b1)
    out2 = linear(prep, w2)
    out_empty = linear(prep, w_empty)
    assert out_empty.shape == (*leading_shape, 0)
    assert out_empty.dtype is dtype
    assert torch.allclose(out1, F.linear(expected_act, w1, b1), atol=1e-3, rtol=1e-3)
    assert torch.allclose(out2, F.linear(expected_act, w2), atol=1e-3, rtol=1e-3)

    p1, p2, p_empty = linear_projections(
        x, [(w1, b1), w2, w_empty], activation=activation_fn, up_first=up_first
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


@pytest.mark.gpu
@_int8_gpu
@pytest.mark.parametrize("group_size", [16, 64])
@pytest.mark.parametrize("static_scale", [False, True])
@pytest.mark.parametrize(
    ("activation_fn", "up_first"),
    [(None, False), ("gelu_tanh", False), ("swiglu", False), ("swiglu", True)],
)
def test_convrot_int8_prepare_and_projections_gpu(
    group_size: int,
    static_scale: bool,
    activation_fn: str | None,
    up_first: bool,
) -> None:
    torch.manual_seed(13)
    device = torch.device("cuda")
    k = 64
    width = k * (2 if activation_fn == "swiglu" else 1)
    scale_a = torch.tensor(0.04, device=device, dtype=torch.float32) if static_scale else None
    scale_b = torch.tensor(0.07, device=device, dtype=torch.float32) if static_scale else None
    w1 = ConvRotInt8Tensor.from_hp(
        torch.randn(32, k, device=device, dtype=torch.bfloat16),
        group_size=group_size,
        act_per_tensor_scale=scale_a,
    )
    w2 = ConvRotInt8Tensor.from_hp(
        torch.randn(16, k, device=device, dtype=torch.bfloat16),
        group_size=group_size,
        act_per_tensor_scale=scale_a,
    )
    w3 = ConvRotInt8Tensor.from_hp(
        torch.randn(16, k, device=device, dtype=torch.bfloat16),
        group_size=group_size,
        act_per_tensor_scale=scale_b,
    )
    b1 = torch.randn(32, device=device, dtype=torch.float32)

    for shape in ((2, 3, width), (0, width)):
        x = torch.randn(shape, device=device, dtype=torch.bfloat16)
        prep = prepare_input(x, w1, activation=activation_fn, up_first=up_first)
        assert prep.format == "convrot_int8"
        assert prep.data.dtype is torch.int8
        assert prep.scale is not None
        assert prep.scale.dtype is torch.float32
        assert prep.group_size == group_size
        assert prep.input_scale_source is scale_a

        o1, o2, o3 = linear_projections(
            x, [(w1, b1), w2, w3], activation=activation_fn, up_first=up_first
        )
        r1 = int8_ops.linear(
            x,
            w1.qdata,
            w1.scale,
            w1.dtype,
            w1.group_size,
            b1,
            activation_fn=activation_fn,
            input_scale=w1.act_per_tensor_scale,
            up_first=up_first,
        )
        r2 = int8_ops.linear(
            x,
            w2.qdata,
            w2.scale,
            w2.dtype,
            w2.group_size,
            None,
            activation_fn=activation_fn,
            input_scale=w2.act_per_tensor_scale,
            up_first=up_first,
        )
        r3 = int8_ops.linear(
            x,
            w3.qdata,
            w3.scale,
            w3.dtype,
            w3.group_size,
            None,
            activation_fn=activation_fn,
            input_scale=w3.act_per_tensor_scale,
            up_first=up_first,
        )
        assert torch.equal(o1, r1)
        assert torch.equal(o2, r2)
        assert torch.equal(o3, r3)


@pytest.mark.gpu
@_trellis_w8a8
@pytest.mark.parametrize("variable_rows", [False, True])
@pytest.mark.parametrize(
    ("activation_fn", "up_first"),
    [(None, False), ("gelu_tanh", False), ("swiglu", False), ("swiglu", True)],
)
def test_convrot_trellis_prepare_and_projections_gpu(
    variable_rows: bool,
    activation_fn: str | None,
    up_first: bool,
) -> None:
    torch.manual_seed(19)
    device = torch.device("cuda")
    k = 64
    width = k * (2 if activation_fn == "swiglu" else 1)
    w_trellis = _make_trellis_weight(
        16, k, block_size=64, group_size=64, device=device, variable_rows=variable_rows
    )
    bias = torch.randn(16, device=device, dtype=torch.float32)
    x = torch.randn(3, width, device=device, dtype=torch.bfloat16)

    prep = prepare_input(x, w_trellis, activation=activation_fn, up_first=up_first)
    assert prep.format == "convrot_int8"
    out = linear(prep, w_trellis, bias)
    w_trellis_int8 = _decode_trellis_as_int8(w_trellis)
    expected = int8_ops.linear(
        x,
        w_trellis_int8.qdata,
        w_trellis_int8.scale,
        w_trellis_int8.dtype,
        w_trellis_int8.group_size,
        bias,
        activation_fn=activation_fn,
        input_scale=w_trellis_int8.act_per_tensor_scale,
        up_first=up_first,
    )
    assert torch.equal(out, expected)

    # Empty batch on GPU
    x_empty = torch.randn(0, width, device=device, dtype=torch.bfloat16)
    out_empty = linear(
        prepare_input(x_empty, w_trellis, activation=activation_fn, up_first=up_first),
        w_trellis,
        bias,
    )
    assert out_empty.shape == (0, 16)
    assert out_empty.dtype is torch.bfloat16

    # Explicit convrot_int8 PreparedActivation from a matching ConvRotInt8Tensor works directly.
    w_int8 = ConvRotInt8Tensor.from_hp(
        torch.randn(16, k, device=device, dtype=torch.bfloat16), group_size=64
    )
    int8_prep = prepare_input(x, w_int8, activation=activation_fn, up_first=up_first)
    assert int8_prep.format == "convrot_int8"
    out_w8a8 = linear(int8_prep, w_trellis, bias)
    assert torch.equal(out_w8a8, out)


@pytest.mark.gpu
@_int8_gpu
def test_mixed_projections_and_empty_sequence_gpu() -> None:
    torch.manual_seed(31)
    device = torch.device("cuda")
    x = torch.randn(3, 64, device=device, dtype=torch.bfloat16)
    assert linear_projections(x, ()) == ()

    w_dense = torch.randn(16, 64, device=device, dtype=torch.bfloat16)
    w_int8 = ConvRotInt8Tensor.from_hp(
        torch.randn(24, 64, device=device, dtype=torch.bfloat16), group_size=64
    )
    w_trellis = _make_trellis_weight(16, 64, block_size=64, group_size=64, device=device)

    outs = linear_projections(x, [w_dense, w_int8, w_trellis])
    for out, weight in zip(outs, (w_dense, w_int8, w_trellis), strict=True):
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
    bpb = TrellisLayout.from_code_bits(64, 4.0).bytes_per_block
    w_trellis = ConvRotTrellisTensor.from_quantized(
        torch.empty(24 * bpb, dtype=torch.uint8, device="meta"),
        torch.empty(24, 1, dtype=torch.uint8, device="meta"),
        torch.empty(24, 1, dtype=torch.float32, device="meta"),
        torch.empty(25, dtype=torch.int32, device="meta"),
        block_size=64,
        group_size=64,
        logical_dtype=torch.bfloat16,
    )

    probe = forbid_device_probes(monkeypatch)
    with forbid_triton_driver() as guard:
        prep_trellis = prepare_input(x, w_trellis, activation=activation_fn)
        outs = linear_projections(x, [w_dense, w_int8, w_trellis], activation=activation_fn)
    assert probe.call_count == 0
    assert guard.call_count == 0
    assert prep_trellis.format == "convrot_int8"
    assert prep_trellis.scale is not None
    expected_n = (16, 32, 24)
    for out, n in zip(outs, expected_n, strict=True):
        assert out.device.type == "meta"
        assert out.shape == (2, 3, n)
        assert out.dtype is torch.bfloat16


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_fake_tensor_mode_avoids_driver_probes(
    monkeypatch: pytest.MonkeyPatch, device: str
) -> None:
    k = 64
    bpb = TrellisLayout.from_code_bits(64, 4.0).bytes_per_block
    probe = forbid_device_probes(monkeypatch)
    with forbid_triton_driver() as guard, FakeTensorMode():
        x = torch.empty(4, k, dtype=torch.bfloat16, device=device)
        w_dense = torch.empty(16, k, dtype=torch.bfloat16, device=device)
        if device == "cpu":
            projections: list[torch.Tensor] = [w_dense]
            expected_n: tuple[int, ...] = (16,)
        else:
            w_int8 = ConvRotInt8Tensor.from_quantized(
                torch.empty(32, k, dtype=torch.int8, device=device),
                torch.empty(32, 1, dtype=torch.float32, device=device),
                group_size=64,
                logical_dtype=torch.bfloat16,
            )
            w_trellis = ConvRotTrellisTensor.from_quantized(
                torch.empty(24 * bpb, dtype=torch.uint8, device=device),
                torch.empty(24, 1, dtype=torch.uint8, device=device),
                torch.empty(24, 1, dtype=torch.float32, device=device),
                torch.empty(25, dtype=torch.int32, device=device),
                block_size=64,
                group_size=64,
                logical_dtype=torch.bfloat16,
            )
            projections = [w_dense, w_int8, w_trellis]
            expected_n = (16, 32, 24)
        outs = linear_projections(x, projections)
    assert probe.call_count == 0
    assert guard.call_count == 0
    for out, n in zip(outs, expected_n, strict=True):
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

    class _UnsupportedQuantizedWeight(QuantizedWeight):
        def __new__(cls):
            return torch.Tensor._make_wrapper_subclass(
                cls, (16, k), dtype=torch.bfloat16, requires_grad=False
            )

    w_unsupported = _UnsupportedQuantizedWeight()

    with pytest.raises(TypeError, match="dense tensor"):
        prepare_input(w_int8_64, w_dense)
    with pytest.raises(TypeError, match="does not support quantized weight type"):
        prepare_input(x, w_unsupported)
    with pytest.raises(NotImplementedError, match="transposed"):
        prepare_input(x, w_int8_64.T)
    with pytest.raises(ValueError, match="2-D"):
        prepare_input(x, torch.randn(2, 4, 16, k, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="GPU"):
        prepare_input(x, torch.randn(4, 16, k, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="2-D"):
        linear_projections(x, [torch.randn(4, 16, k, dtype=torch.bfloat16)])
    with pytest.raises(ValueError, match="non-scalar floating-point"):
        prepare_input(torch.tensor(1.0, dtype=torch.bfloat16), w_dense)
    with pytest.raises(ValueError, match="non-scalar floating-point"):
        prepare_input(torch.zeros(4, k, dtype=torch.int8), w_dense)
    with pytest.raises(ValueError, match="features"):
        prepare_input(torch.randn(4, k + 1, dtype=torch.bfloat16), w_dense)
    with pytest.raises(ValueError, match="logical dtype"):
        prepare_input(torch.randn(4, k, dtype=torch.float32), w_int8_64)
    with pytest.raises(ValueError, match="unsupported input activation"):
        prepare_input(x, w_dense, activation="relu")  # type: ignore[arg-type]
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
    w_int8_static_b = ConvRotInt8Tensor.from_hp(
        torch.randn(16, k, dtype=torch.bfloat16), group_size=64, act_per_tensor_scale=scale_b
    )
    w_trellis = _make_trellis_weight(16, k, block_size=64, group_size=64)

    prep_dense = prepare_input(x, w_dense)
    prep_int8_64 = PreparedActivation(
        format="convrot_int8",
        data=torch.zeros(4, k, dtype=torch.int8),
        logical_dtype=torch.bfloat16,
        leading_shape=(4,),
        in_features=k,
        scale=torch.ones(4, dtype=torch.float32),
        group_size=64,
        input_scale_source=None,
    )
    prep_int8_static = PreparedActivation(
        format="convrot_int8",
        data=torch.zeros(4, k, dtype=torch.int8),
        logical_dtype=torch.bfloat16,
        leading_shape=(4,),
        in_features=k,
        scale=torch.ones(4, dtype=torch.float32),
        group_size=64,
        input_scale_source=scale_a,
    )

    assert torch.equal(linear(x, w_dense), F.linear(x, w_dense))
    with pytest.raises(TypeError, match="PreparedActivation"):
        linear("bad", w_dense)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="PreparedActivation"):
        linear(w_int8_64, w_dense)
    with pytest.raises(ValueError, match="Cannot combine PreparedActivation"):
        linear_projections(prep_dense, [w_dense], norm_weight=torch.ones(k, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="incompatible"):
        linear(prep_int8_64, w_dense)
    with pytest.raises(ValueError, match="incompatible"):
        linear(prep_dense, w_int8_64)
    with pytest.raises(ValueError, match="incompatible"):
        linear(prep_int8_64, w_int8_16)
    with pytest.raises(ValueError, match="incompatible"):
        linear(prep_int8_static, w_int8_64)
    with pytest.raises(ValueError, match="incompatible"):
        linear(prep_int8_static, w_int8_static_b)
    with pytest.raises(ValueError, match="incompatible"):
        linear(prep_int8_static, w_trellis)
    with pytest.raises(ValueError, match="incompatible"):
        linear(prep_dense, w_trellis)
    with pytest.raises(ValueError, match="width"):
        linear(prep_dense, torch.randn(16, 32, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="logical dtype"):
        linear(prep_dense, torch.randn(16, k, dtype=torch.float32))
    with pytest.raises(TypeError, match="dense tensor or None"):
        linear(prep_int8_64, w_int8_64, w_int8_64)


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

    # Warm up once, then verify linear(prep, w) launches zero rotate/quantize prep kernels.
    out = linear(prep, w, bias)
    out, launches = _record_triton_launches(lambda: linear(prep, w, bias))
    assert not any(_is_int8_prep_kernel(name) for name in launches), launches

    ref_trellis = F.linear(x, w, bias)
    assert torch.equal(out, ref_trellis)

    w_int8 = _decode_trellis_as_int8(w)
    ref_int8 = F.linear(x, w_int8, bias)
    assert torch.equal(out, ref_int8)


@_trellis_w8a8
@pytest.mark.parametrize("block_size", [32, 256])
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
    out = linear(prep, w)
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
        x, [w_trellis, w_int8, w_dense], activation=activation_fn, up_first=up_first
    )
    assert torch.equal(
        ot,
        int8_ops.linear(
            x,
            w_trellis_int8.qdata,
            w_trellis_int8.scale,
            w_trellis_int8.dtype,
            w_trellis_int8.group_size,
            None,
            activation_fn=activation_fn,
            input_scale=w_trellis_int8.act_per_tensor_scale,
            up_first=up_first,
        ),
    )
    assert torch.equal(
        oi,
        int8_ops.linear(
            x,
            w_int8.qdata,
            w_int8.scale,
            w_int8.dtype,
            w_int8.group_size,
            None,
            activation_fn=activation_fn,
            input_scale=w_int8.act_per_tensor_scale,
            up_first=up_first,
        ),
    )
    expected_act = _apply_reference_activation(x, activation_fn, up_first=up_first)
    assert torch.allclose(od, F.linear(expected_act, w_dense), atol=1e-2, rtol=1e-2)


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


@pytest.mark.parametrize(
    "capability",
    [(8, 0), (8, 6), (8, 9), (9, 0), (12, 0)],
)
def test_trellis_cuda_capability_always_prepares_convrot_int8(
    monkeypatch: pytest.MonkeyPatch,
    capability: tuple[int, int],
) -> None:
    bpb = TrellisLayout.from_code_bits(256, 4.0).bytes_per_block
    mock_cuda_target(monkeypatch, capability)
    with FakeTensorMode():
        x = torch.empty(4, 256, device="cuda", dtype=torch.bfloat16)
        w = ConvRotTrellisTensor.from_quantized(
            torch.empty(64 * bpb, dtype=torch.uint8, device="cuda"),
            torch.empty(64, 1, dtype=torch.uint8, device="cuda"),
            torch.empty(64, 1, dtype=torch.float32, device="cuda"),
            torch.empty(65, dtype=torch.int32, device="cuda"),
            block_size=256,
            group_size=256,
            logical_dtype=torch.bfloat16,
        )
        prep = prepare_input(x, w)
    assert prep.format == "convrot_int8"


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
    w1 = torch.randn(32, 64, dtype=torch.float32)
    w2 = torch.randn(16, 64, dtype=torch.float32)
    w3 = torch.randn(24, 64, dtype=torch.float32)
    b3 = torch.randn(24, dtype=torch.float32)

    counter = _InputCastCounter(x_fp32)
    with torch.autocast("cpu", dtype=torch.bfloat16), counter:
        o1, o2, o3 = linear_projections(x_fp32, [w1, w2, (w3, b3)])
    assert counter.count == 1
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert torch.allclose(o1, F.linear(x_fp32, w1), atol=1e-3, rtol=1e-3)
        assert torch.allclose(o2, F.linear(x_fp32, w2), atol=1e-3, rtol=1e-3)
        assert torch.allclose(o3, F.linear(x_fp32, w3, b3), atol=1e-3, rtol=1e-3)

    # Failing validation on a later sibling performs zero input casts.
    w_int8 = ConvRotInt8Tensor.from_hp(torch.randn(32, 64, dtype=torch.bfloat16), group_size=64)
    bad_w = torch.randn(16, 32, dtype=torch.bfloat16)
    fail_counter = _InputCastCounter(x_fp32)
    with (
        torch.autocast("cpu", dtype=torch.bfloat16),
        fail_counter,
        pytest.raises(ValueError, match="features"),
    ):
        linear_projections(x_fp32, [w_int8, bad_w])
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
@pytest.mark.gpu
def test_sm70_rejects_convrot_int8_linear_projections_gpu(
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

    # Initialize Triton driver before stubbing get_device_capability so CUDADriver
    # binds the real capability.
    import triton  # noqa: PLC0415

    assert triton.runtime.driver.active is not None
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device=None: (7, 0))

    xi = torch.randn(4, 128, device=device, dtype=torch.bfloat16)
    h = torch.randn_like(xi)
    h_orig = h.clone()
    h_ver = h._version
    with pytest.raises(ValueError, match="unavailable"):
        linear_projections(xi, [(w1, b1), w2], residual=h)
    assert torch.equal(h, h_orig)
    assert h._version == h_ver

    @torch.compile(backend="eager", fullgraph=True, dynamic=True)
    def compiled_fn(inp: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return linear_projections(inp, [(w1, b1), w2])

    with pytest.raises((ValueError, torch._dynamo.exc.Unsupported), match="unavailable"):
        compiled_fn(xi)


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
        out = linear(prep, w2)
        assert out.shape == (4, 16)
        with pytest.raises(ValueError, match="incompatible"):
            linear(prep, w_other)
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
        out = linear(prep, w2)
        assert out.shape == (4, 16)
        with pytest.raises(ValueError, match="incompatible"):
            linear(prep, w_other)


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

    # 1. Explicit prepare_input + linear across aliased scale views under compile.
    counter = CompileCounterWithBackend("inductor")

    def reuse_fn(inp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        prep = prepare_input(inp, w1)
        return linear(prep, w1), linear(prep, w2)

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
        return linear(prep, wb)

    assert torch.equal(arg_reuse_fn(x_test, w1, w2), F.linear(x_test, w2))
    with pytest.raises((ValueError, torch._dynamo.exc.Unsupported), match="incompatible"):
        arg_reuse_fn(x_test, w1, w_distinct)


def test_torch_compile_dense_nn_parameter_fullgraph() -> None:
    torch.manual_seed(104)
    w = torch.nn.Parameter(torch.randn(16, 32, dtype=torch.float32))
    b = torch.nn.Parameter(torch.randn(16, dtype=torch.float32))
    x = torch.randn(4, 32, dtype=torch.float32)

    @torch.compile(fullgraph=True, backend="eager")
    def fn(inp: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        prep = prepare_input(inp, weight)
        y1 = linear(prep, weight, bias)
        (y2,) = linear_projections(inp, [(weight, bias)])
        return y1 + y2

    expected = 2.0 * F.linear(x, w, b)
    torch.testing.assert_close(fn(x, w, b), expected)


def test_unified_prepare_input_validation_boundaries_cpu() -> None:
    from piper_kernels.ops import moe_ffn  # noqa: PLC0415

    torch.manual_seed(105)
    hidden, inter, slots = 64, 64, 3
    moe_gu = ConvRotInt8Tensor.from_hp(
        torch.randn(slots, 2 * inter, hidden, dtype=torch.bfloat16) * 0.1,
        group_size=64,
    )
    moe_down = ConvRotInt8Tensor.from_hp(
        torch.randn(slots, hidden, inter, dtype=torch.bfloat16) * 0.1,
        group_size=64,
    )

    # Validation boundaries between MoE and linear/FFN preparation contracts.
    x2d = torch.randn(2, hidden, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="activation"):
        prepare_input(x2d, moe_gu, activation="swiglu")
    with pytest.raises(ValueError, match="up_first"):
        prepare_input(x2d, moe_gu, up_first=True)
    with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
        prepare_input(x2d, moe_gu)

    # Static-scaled ConvRot INT8 PreparedActivation is rejected by dynamic-only MoE.
    static_scale = torch.tensor(0.25, dtype=torch.float32)
    static_prep = PreparedActivation(
        format="convrot_int8",
        data=torch.zeros(2, hidden, dtype=torch.int8),
        logical_dtype=torch.bfloat16,
        leading_shape=(2,),
        in_features=hidden,
        scale=torch.ones(2, dtype=torch.float32),
        group_size=64,
        input_scale_source=static_scale,
    )
    ids2d = torch.zeros((2, 1), dtype=torch.int64)
    wts2d = torch.ones((2, 1), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="PreparedActivation"):
        moe_ffn(static_prep, moe_gu, moe_down, ids2d, wts2d)
    with pytest.raises(TypeError):
        moe_ffn(x2d, moe_gu, moe_down, ids2d, wts2d, prepared_input=static_prep)  # type: ignore[call-arg]


def _make_shared_moe_block_weights(
    moe_kind: str,
    *,
    hidden: int,
    inter: int,
    slots: int,
    device: torch.device,
) -> tuple[ConvRotInt8Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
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
        moe_gu: torch.Tensor = ConvRotInt8Tensor.from_hp(
            torch.randn(slots, 2 * inter, hidden, device=device, dtype=torch.bfloat16) * 0.05,
            group_size=256,
        )
        moe_down: torch.Tensor = ConvRotInt8Tensor.from_hp(
            torch.randn(slots, hidden, inter, device=device, dtype=torch.bfloat16) * 0.05,
            group_size=256,
        )
        return w_router, w_shared_gu, w_shared_down, moe_gu, moe_down

    w_shared_gu = _make_trellis_weight(
        2 * inter, hidden, block_size=256, group_size=256, device=device, seed=31
    )
    w_shared_down = _make_trellis_weight(
        hidden, inter, block_size=256, group_size=256, device=device, seed=32
    )
    bpb = TrellisLayout.from_code_bits(256, 4.0).bytes_per_block
    gu_row_offsets = (
        (torch.arange(2 * inter + 1, dtype=torch.int32, device=device) * bpb)
        .unsqueeze(0)
        .expand(slots, -1)
        .contiguous()
    )
    down_row_offsets = (
        (torch.arange(hidden + 1, dtype=torch.int32, device=device) * bpb)
        .unsqueeze(0)
        .expand(slots, -1)
        .contiguous()
    )
    gu_slot_bytes = 2 * inter * bpb
    down_slot_bytes = hidden * bpb
    slot_idx = torch.arange(slots, device=device, dtype=torch.int64)
    moe_gu = ConvRotTrellisTensor.from_quantized(
        torch.randint(0, 256, (slots * gu_slot_bytes,), device=device, dtype=torch.uint8),
        torch.randint(1, 64, (slots, 2 * inter, 1), device=device, dtype=torch.uint8),
        torch.full((slots, 2 * inter), 0.02, device=device, dtype=torch.float32),
        gu_row_offsets,
        block_size=256,
        group_size=256,
        logical_dtype=torch.bfloat16,
        slot_offsets=slot_idx * gu_slot_bytes,
    )
    moe_down = ConvRotTrellisTensor.from_quantized(
        torch.randint(0, 256, (slots * down_slot_bytes,), device=device, dtype=torch.uint8),
        torch.randint(1, 64, (slots, hidden, 1), device=device, dtype=torch.uint8),
        torch.full((slots, hidden), 0.02, device=device, dtype=torch.float32),
        down_row_offsets,
        block_size=256,
        group_size=256,
        logical_dtype=torch.bfloat16,
        slot_offsets=slot_idx * down_slot_bytes,
    )
    return w_router, w_shared_gu, w_shared_down, moe_gu, moe_down


def _assert_shared_moe_block_compile_and_cudagraph(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w_router: ConvRotInt8Tensor,
    w_shared_gu: torch.Tensor,
    w_shared_down: torch.Tensor,
    moe_gu: torch.Tensor,
    moe_down: torch.Tensor,
    *,
    slots: int,
) -> None:
    from piper_kernels.ops import (  # noqa: PLC0415
        ffn,
        moe_ffn,
    )

    hidden = x.shape[-1]
    device = x.device

    @torch.compile(fullgraph=True, dynamic=True)
    def compiled_block(
        inp: torch.Tensor, ids: torch.Tensor, wts: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        p = prepare_input(inp, moe_gu)
        r = linear(p, w_router)
        shared = ffn(p, w_shared_gu, w_shared_down)
        routed = moe_ffn(p, moe_gu, moe_down, ids, wts)
        return r, (shared.float() + routed.float()).to(inp.dtype)

    for rows in (3, 7):
        xi = torch.randn(rows, hidden, device=device, dtype=torch.bfloat16) * 0.25
        ids_i = torch.randint(0, slots, (rows, 2), device=device, dtype=torch.int64)
        wts_i = torch.full((rows, 2), 0.5, device=device, dtype=torch.bfloat16)
        r_c, y_c = compiled_block(xi, ids_i, wts_i)
        assert torch.equal(r_c, F.linear(xi, w_router))
        ref_y = (
            ffn(xi, w_shared_gu, w_shared_down).float()
            + moe_ffn(xi, moe_gu, moe_down, ids_i, wts_i).float()
        ).to(xi.dtype)
        torch.testing.assert_close(y_c, ref_y, rtol=1e-2, atol=1e-2)

    static_x = x.clone()
    static_ids = topk_ids.clone()
    static_wts = topk_weights.clone()
    static_out = torch.empty_like(static_x)
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        p_g = prepare_input(static_x, moe_gu)
        ffn(p_g, w_shared_gu, w_shared_down, out=static_out)
        moe_ffn(
            p_g,
            moe_gu,
            moe_down,
            static_ids,
            static_wts,
            out=static_out,
            accumulate=True,
        )
    static_x.copy_(torch.randn_like(static_x) * 0.25)
    graph.replay()
    torch.cuda.synchronize()
    expected_g = ffn(static_x, w_shared_gu, w_shared_down)
    expected_g = moe_ffn(
        static_x, moe_gu, moe_down, static_ids, static_wts, out=expected_g, accumulate=True
    )
    assert torch.equal(static_out, expected_g)


@_trellis_w8a8
@pytest.mark.parametrize("moe_kind", ["convrot_int8", "convrot_trellis"])
def test_unified_prepare_input_shared_across_linear_ffn_and_moe_gpu(moe_kind: str) -> None:
    from piper_kernels.ops import (  # noqa: PLC0415
        ffn,
        moe_ffn,
    )

    torch.manual_seed(106)
    device = torch.device("cuda")
    hidden, inter, slots = 256, 256, 4
    w_router, w_shared_gu, w_shared_down, moe_gu, moe_down = _make_shared_moe_block_weights(
        moe_kind, hidden=hidden, inter=inter, slots=slots, device=device
    )

    x = torch.randn(4, hidden, device=device, dtype=torch.bfloat16) * 0.25
    topk_ids = torch.randint(0, slots, (4, 2), device=device, dtype=torch.int64)
    topk_weights = torch.full((4, 2), 0.5, device=device, dtype=torch.bfloat16)

    # Warm up Triton compilation before measuring launch counts.
    prep = prepare_input(x, moe_gu)
    assert prep.format == "convrot_int8"
    _ = linear(prep, w_router)
    _ = ffn(x, w_shared_gu, w_shared_down)
    _ = ffn(prep, w_shared_gu, w_shared_down)
    _ = moe_ffn(x, moe_gu, moe_down, topk_ids, topk_weights)
    _ = moe_ffn(prep, moe_gu, moe_down, topk_ids, topk_weights)

    def _count_preps(fn: Callable[[], _T]) -> tuple[_T, int]:
        out, launches = _record_triton_launches(fn)
        return out, len([name for name in launches if _is_int8_prep_kernel(name)])

    p, prep_count = _count_preps(lambda: prepare_input(x, moe_gu))
    assert prep_count == 1
    router_out, router_preps = _count_preps(lambda: linear(p, w_router))
    assert router_preps == 0
    expected_shared, ffn_direct_preps = _count_preps(lambda: ffn(x, w_shared_gu, w_shared_down))
    shared_out, ffn_reused_preps = _count_preps(lambda: ffn(p, w_shared_gu, w_shared_down))
    assert ffn_reused_preps == ffn_direct_preps - 1
    expected_block, moe_direct_preps = _count_preps(
        lambda: moe_ffn(
            x,
            moe_gu,
            moe_down,
            topk_ids,
            topk_weights,
            out=expected_shared.clone(),
            accumulate=True,
        )
    )
    block_out, moe_reused_preps = _count_preps(
        lambda: moe_ffn(
            p,
            moe_gu,
            moe_down,
            topk_ids,
            topk_weights,
            out=shared_out.clone(),
            accumulate=True,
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
        moe_gu,
        moe_down,
        slots=slots,
    )


# ---------------------------------------------------------------------------
# Fused (residual_add +) rms_norm (+ gate) inside prepare_input & linear_projections
# ---------------------------------------------------------------------------


def _reference_norm_and_residual(
    x: torch.Tensor,
    *,
    residual: torch.Tensor | None,
    has_rms_norm: bool,
    norm_weight: torch.Tensor | None,
    norm_eps: float | None,
    norm_weight_offset: float | None,
    norm_gate: torch.Tensor | None,
    norm_gate_type: NormGateType,
    keep_fp32: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    res_ref = None if residual is None else residual.clone()
    if res_ref is not None:
        updated = (res_ref.to(torch.float32) + x.to(torch.float32)).to(res_ref.dtype)
        res_ref.copy_(updated)
        src = updated
    else:
        src = x
    if not has_rms_norm:
        return (src.to(torch.float32) if keep_fp32 else src), res_ref
    if keep_fp32:
        out = rms_norm_reference(
            src.to(torch.float32),
            None if norm_weight is None else norm_weight.to(torch.float32),
            gate=None if norm_gate is None else norm_gate.to(torch.float32),
            gate_type=norm_gate_type,
            eps=1e-6 if norm_eps is None else norm_eps,
            weight_offset=0.0 if norm_weight_offset is None else norm_weight_offset,
        )
        return out, res_ref
    out = rms_norm_reference(
        src,
        norm_weight,
        gate=norm_gate,
        gate_type=norm_gate_type,
        eps=1e-6 if norm_eps is None else norm_eps,
        weight_offset=0.0 if norm_weight_offset is None else norm_weight_offset,
    )
    return out, res_ref


def _reference_fused_int8_prepared(
    ref_fp32: torch.Tensor,
    *,
    logical_dtype: torch.dtype,
    group_size: int,
    input_scale_source: torch.Tensor | None = None,
) -> PreparedActivation:
    """Prepare the exact FP32-normed ConvRot INT8 snapshot matching the fused GPU kernel."""
    dummy_w = ConvRotInt8Tensor.from_quantized(
        torch.zeros((1, ref_fp32.shape[-1]), device=ref_fp32.device, dtype=torch.int8),
        torch.ones((1, 1), device=ref_fp32.device, dtype=torch.float32),
        group_size=group_size,
        logical_dtype=torch.float32,
        act_per_tensor_scale=input_scale_source,
    )
    ref_p = prepare_input(ref_fp32, dummy_w)
    return PreparedActivation(
        format=ref_p.format,
        data=ref_p.data,
        logical_dtype=logical_dtype,
        leading_shape=ref_p.leading_shape,
        in_features=ref_p.in_features,
        scale=ref_p.scale,
        group_size=ref_p.group_size,
        input_scale_source=ref_p.input_scale_source,
    )


def _assert_fused_int8_snapshot_close(
    actual: PreparedActivation, expected: PreparedActivation
) -> None:
    assert actual.format == "convrot_int8"
    assert expected.format == "convrot_int8"
    assert actual.scale is not None
    assert expected.scale is not None
    # Single/two-pass FP32 rounding can move a boundary value by at most 1 INT8 LSB.
    max_q_diff = (actual.data.to(torch.int16) - expected.data.to(torch.int16)).abs().max().item()
    assert max_q_diff <= 1
    torch.testing.assert_close(actual.scale, expected.scale, rtol=1e-4, atol=1e-5)


@pytest.mark.gpu
@_int8_gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize(
    ("with_residual", "with_weight", "weight_offset", "gate_mode", "with_eps_only"),
    [
        pytest.param(False, True, 0.0, None, False, id="norm-plain"),
        pytest.param(True, True, 1.0, None, False, id="res-norm-zero-centered"),
        pytest.param(True, True, 0.0, "silu", False, id="res-norm-gated-silu"),
        pytest.param(True, True, 0.0, "sigmoid", False, id="res-norm-gated-sigmoid"),
        pytest.param(True, False, 0.0, None, True, id="res-norm-weightless"),
        pytest.param(True, False, 0.0, None, False, id="res-only"),
    ],
)
def test_prepare_input_fused_norm_and_residual_contracts(
    dtype: torch.dtype,
    with_residual: bool,
    with_weight: bool,
    weight_offset: float,
    gate_mode: NormGateType | None,
    with_eps_only: bool,
) -> None:
    device = "cuda"
    torch.manual_seed(701)
    k = 256
    x = torch.randn(3, 4, k, device=device, dtype=dtype) * 0.5
    x_orig = x.clone()
    nw = torch.randn(k, device=device, dtype=dtype) if with_weight else None
    ng = torch.randn_like(x) if gate_mode is not None else None
    gate_type: NormGateType = gate_mode if gate_mode is not None else "silu"
    norm_eps: float | None = 1e-6 if with_eps_only else None
    norm_offset: float | None = weight_offset if with_weight else None
    has_rms_norm = with_weight or with_eps_only or (gate_mode is not None)

    w_dense = torch.randn(64, k, device=device, dtype=dtype) * 0.1
    w_i8_dyn = ConvRotInt8Tensor.from_hp(w_dense, group_size=256)
    static_scale = torch.tensor(0.08, device=device, dtype=torch.float32)
    w_i8_static = ConvRotInt8Tensor.from_hp(
        w_dense, group_size=256, act_per_tensor_scale=static_scale
    )
    w_trellis = _make_trellis_weight(
        64, k, block_size=256, group_size=256, dtype=dtype, device=device
    )

    rtol, atol = (1e-4, 1e-4) if dtype is torch.float32 else (2e-2, 2e-2)
    with torch.inference_mode():
        for weight in (w_dense, w_i8_dyn, w_i8_static, w_trellis):
            res = torch.randn_like(x) if with_residual else None
            res_init = None if res is None else res.clone()
            prep = prepare_input(
                x,
                weight,
                residual=res,
                norm_weight=nw,
                norm_eps=norm_eps,
                norm_weight_offset=norm_offset,
                norm_gate=ng,
                norm_gate_type=gate_type,
            )
            use_fp32_ref = device == "cuda" and prep.format == "convrot_int8"
            ref_in, ref_res = _reference_norm_and_residual(
                x,
                residual=res_init,
                has_rms_norm=has_rms_norm,
                norm_weight=nw,
                norm_eps=norm_eps,
                norm_weight_offset=norm_offset,
                norm_gate=ng,
                norm_gate_type=gate_type,
                keep_fp32=use_fp32_ref,
            )
            torch.testing.assert_close(x, x_orig, rtol=0.0, atol=0.0)
            if res is not None:
                assert ref_res is not None
                torch.testing.assert_close(res, ref_res, rtol=0.0, atol=0.0)
            actual = linear(prep, weight)
            if use_fp32_ref:
                ref_prep = _reference_fused_int8_prepared(
                    ref_in,
                    logical_dtype=dtype,
                    group_size=prep.group_size,
                    input_scale_source=prep.input_scale_source,
                )
                _assert_fused_int8_snapshot_close(prep, ref_prep)
                expected = linear(ref_prep, weight)
            else:
                expected = linear(prepare_input(ref_in, weight), weight)
            torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)


@_int8_gpu
@pytest.mark.parametrize("width", [256, 3072, 5120, 9216])
def test_prepare_input_fused_norm_wide_and_launch_counts_gpu(width: int) -> None:
    device = torch.device("cuda")
    torch.manual_seed(721 + width)

    # Exercises small single-pass (256), masked non-pow2 single-pass (3072),
    # wide single-pass (5120 -> block_k=8192, w=16), and two-pass streaming (9216 -> block_k=2048).
    w_hp = torch.randn(128, width, device=device, dtype=torch.bfloat16) * 0.05
    w_dyn = ConvRotInt8Tensor.from_hp(w_hp, group_size=256)
    w_static = ConvRotInt8Tensor.from_hp(
        w_hp,
        group_size=256,
        act_per_tensor_scale=torch.tensor(0.06, device=device, dtype=torch.float32),
    )
    nw = torch.randn(width, device=device, dtype=torch.bfloat16)
    x = torch.randn(4, width, device=device, dtype=torch.bfloat16) * 0.5
    ng = torch.randn_like(x)
    h_warm = torch.randn_like(x)

    with torch.inference_mode():
        _ = prepare_input(
            x,
            w_dyn,
            residual=h_warm.clone(),
            norm_weight=nw,
            norm_weight_offset=1.0,
            norm_gate=ng,
        )
        _ = prepare_input(
            x,
            w_static,
            residual=h_warm.clone(),
            norm_weight=nw,
            norm_weight_offset=1.0,
            norm_gate=ng,
            norm_gate_type="sigmoid",
        )

        for w_case, gtype in ((w_dyn, "silu"), (w_static, "sigmoid")):
            h = torch.randn_like(x)
            h_init = h.clone()
            prep, launches = _record_triton_launches(
                lambda x_=x, w_=w_case, h_=h, nw_=nw, ng_=ng, gt_=gtype: prepare_input(
                    x_,
                    w_,
                    residual=h_,
                    norm_weight=nw_,
                    norm_weight_offset=1.0,
                    norm_gate=ng_,
                    norm_gate_type=gt_,  # type: ignore[arg-type]
                )
            )
            assert len(launches) == 1
            assert "convrot_int8_rms_norm_rotate_quantize_rows_kernel" in launches[0]
            ref_fp32, h_ref = _reference_norm_and_residual(
                x,
                residual=h_init,
                has_rms_norm=True,
                norm_weight=nw,
                norm_eps=1e-6,
                norm_weight_offset=1.0,
                norm_gate=ng,
                norm_gate_type=gtype,  # type: ignore[arg-type]
                keep_fp32=True,
            )
            assert h_ref is not None
            torch.testing.assert_close(h, h_ref, rtol=0.0, atol=0.0)
            ref_prep = _reference_fused_int8_prepared(
                ref_fp32,
                logical_dtype=torch.bfloat16,
                group_size=256,
                input_scale_source=w_case.act_per_tensor_scale,
            )
            _assert_fused_int8_snapshot_close(prep, ref_prep)

        # Identical alias (residual is x) across single-pass and two-pass widths.
        alias = torch.randn(3, width, device=device, dtype=torch.bfloat16) * 0.5
        alias_init = alias.clone()
        p_alias, alias_launches = _record_triton_launches(
            lambda: prepare_input(
                alias, w_dyn, residual=alias, norm_weight=nw, norm_weight_offset=1.0
            )
        )
        assert len(alias_launches) == 1
        ref_alias_fp32, alias_ref = _reference_norm_and_residual(
            alias_init,
            residual=alias_init,
            has_rms_norm=True,
            norm_weight=nw,
            norm_eps=1e-6,
            norm_weight_offset=1.0,
            norm_gate=None,
            norm_gate_type="silu",
            keep_fp32=True,
        )
        assert alias_ref is not None
        torch.testing.assert_close(alias, alias_ref, rtol=0.0, atol=0.0)
        _assert_fused_int8_snapshot_close(
            p_alias,
            _reference_fused_int8_prepared(
                ref_alias_fp32, logical_dtype=torch.bfloat16, group_size=256
            ),
        )


@_int8_gpu
def test_prepare_input_fused_norm_1d_and_strided_views_gpu() -> None:
    device = torch.device("cuda")
    torch.manual_seed(725)
    w256 = ConvRotInt8Tensor.from_hp(
        torch.randn(64, 256, device=device, dtype=torch.bfloat16) * 0.05, group_size=256
    )
    nw256 = torch.randn(256, device=device, dtype=torch.bfloat16)
    with torch.inference_mode():
        x_1d = torch.randn(256, device=device, dtype=torch.bfloat16)
        h_1d = torch.randn_like(x_1d)
        h_1d_init = h_1d.clone()
        _ = prepare_input(x_1d, w256, residual=h_1d.clone(), norm_weight=nw256)
        p_1d, l_1d = _record_triton_launches(
            lambda: prepare_input(x_1d, w256, residual=h_1d, norm_weight=nw256)
        )
        assert len(l_1d) == 1
        assert p_1d.data.shape == (256,)
        assert p_1d.scale is not None
        assert p_1d.scale.shape == ()
        ref_1d_fp32, h_1d_ref = _reference_norm_and_residual(
            x_1d,
            residual=h_1d_init,
            has_rms_norm=True,
            norm_weight=nw256,
            norm_eps=1e-6,
            norm_weight_offset=0.0,
            norm_gate=None,
            norm_gate_type="silu",
            keep_fp32=True,
        )
        assert h_1d_ref is not None
        torch.testing.assert_close(h_1d, h_1d_ref, rtol=0.0, atol=0.0)
        _assert_fused_int8_snapshot_close(
            p_1d,
            _reference_fused_int8_prepared(
                ref_1d_fp32, logical_dtype=torch.bfloat16, group_size=256
            ),
        )

        # Packed 3-D slice [2, 3, 256] inside [2, 3, 512]: 2-D-viewable -> 1 fused kernel!
        buf_x = torch.randn(2, 3, 512, device=device, dtype=torch.bfloat16)
        buf_h = torch.randn(2, 3, 512, device=device, dtype=torch.bfloat16)
        x_view = buf_x[..., :256]
        h_view = buf_h[..., :256]
        h_view_init = h_view.clone()
        p_view, l_view = _record_triton_launches(
            lambda: prepare_input(x_view, w256, residual=h_view, norm_weight=nw256)
        )
        assert len(l_view) == 1
        ref_view_fp32, h_view_ref = _reference_norm_and_residual(
            x_view,
            residual=h_view_init,
            has_rms_norm=True,
            norm_weight=nw256,
            norm_eps=1e-6,
            norm_weight_offset=0.0,
            norm_gate=None,
            norm_gate_type="silu",
            keep_fp32=True,
        )
        assert h_view_ref is not None
        torch.testing.assert_close(h_view, h_view_ref, rtol=0.0, atol=0.0)
        _assert_fused_int8_snapshot_close(
            p_view,
            _reference_fused_int8_prepared(
                ref_view_fp32, logical_dtype=torch.bfloat16, group_size=256
            ),
        )

        # Non-2-D-viewable strided residual [2, 2, 256] from [2, 5, 256]: falls back cleanly.
        buf_nc = torch.randn(2, 5, 256, device=device, dtype=torch.bfloat16)
        x_nc = torch.randn(2, 2, 256, device=device, dtype=torch.bfloat16)
        h_nc = buf_nc[:, :2, :]
        h_nc_ref = h_nc.clone()
        p_nc = prepare_input(x_nc, w256, residual=h_nc, norm_weight=nw256)
        normed_nc = rms_norm(x_nc, nw256, residual=h_nc_ref)
        torch.testing.assert_close(h_nc, h_nc_ref, rtol=0.0, atol=0.0)
        torch.testing.assert_close(
            linear(p_nc, w256),
            linear(prepare_input(normed_nc, w256), w256),
            rtol=1e-2,
            atol=1e-2,
        )


@pytest.mark.gpu
@_int8_gpu
def test_linear_projections_fused_norm_and_residual() -> None:
    device = "cuda"
    torch.manual_seed(731)
    k = 256
    x = torch.randn(3, 4, k, device=device, dtype=torch.bfloat16) * 0.5
    nw = torch.randn(k, device=device, dtype=torch.bfloat16)
    w_q = ConvRotInt8Tensor.from_hp(
        torch.randn(64, k, device=device, dtype=torch.bfloat16) * 0.05, group_size=256
    )
    w_k = ConvRotInt8Tensor.from_hp(
        torch.randn(32, k, device=device, dtype=torch.bfloat16) * 0.05, group_size=256
    )
    b_k = torch.randn(32, device=device, dtype=torch.bfloat16) * 0.05
    w_v = ConvRotInt8Tensor.from_hp(
        torch.randn(32, k, device=device, dtype=torch.bfloat16) * 0.05, group_size=256
    )
    w_dense = torch.randn(48, k, device=device, dtype=torch.bfloat16) * 0.05
    w_static = ConvRotInt8Tensor.from_hp(
        torch.randn(48, k, device=device, dtype=torch.bfloat16) * 0.05,
        group_size=256,
        act_per_tensor_scale=torch.tensor(0.07, device=device, dtype=torch.float32),
    )

    with torch.inference_mode():
        # 1. Homogeneous Q/K/V siblings share 1 fused prep pass on GPU.
        h_hom = torch.randn_like(x)
        h_hom_init = h_hom.clone()
        _ = linear_projections(
            x,
            [w_q, (w_k, b_k), w_v],
            residual=h_hom.clone(),
            norm_weight=nw,
            norm_weight_offset=1.0,
        )
        if device == "cuda":
            outs_hom, launches = _record_triton_launches(
                lambda: linear_projections(
                    x,
                    [w_q, (w_k, b_k), w_v],
                    residual=h_hom,
                    norm_weight=nw,
                    norm_weight_offset=1.0,
                )
            )
            prep_launches = [n for n in launches if _is_int8_prep_kernel(n)]
            assert len(prep_launches) == 1
            assert "convrot_int8_rms_norm_rotate_quantize_rows_kernel" in prep_launches[0]
            assert not any("rms_norm_kernel" in n for n in launches)
            ref_fp32, h_hom_ref = _reference_norm_and_residual(
                x,
                residual=h_hom_init,
                has_rms_norm=True,
                norm_weight=nw,
                norm_eps=1e-6,
                norm_weight_offset=1.0,
                norm_gate=None,
                norm_gate_type="silu",
                keep_fp32=True,
            )
            assert h_hom_ref is not None
            ref_prep = _reference_fused_int8_prepared(
                ref_fp32, logical_dtype=torch.bfloat16, group_size=256
            )
            ref_hom = (
                linear(ref_prep, w_q),
                linear(ref_prep, w_k, b_k),
                linear(ref_prep, w_v),
            )
        else:
            outs_hom = linear_projections(
                x, [w_q, (w_k, b_k), w_v], residual=h_hom, norm_weight=nw, norm_weight_offset=1.0
            )
            h_hom_ref = h_hom_init.clone()
            normed_hom = rms_norm(x, nw, weight_offset=1.0, residual=h_hom_ref)
            ref_hom = linear_projections(normed_hom, [w_q, (w_k, b_k), w_v])
        torch.testing.assert_close(h_hom, h_hom_ref, rtol=0.0, atol=0.0)
        for actual, expected in zip(outs_hom, ref_hom, strict=True):
            torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)

        # 2. Heterogeneous siblings ([dense, dynamic_int8, static_int8]): residual added ONCE!
        h_het = torch.randn_like(x)
        h_het_ref = h_het.clone()
        outs_het = linear_projections(
            x,
            [w_dense, w_q, w_static],
            residual=h_het,
            norm_weight=nw,
            norm_weight_offset=1.0,
        )
        normed_het = rms_norm(x, nw, weight_offset=1.0, residual=h_het_ref)
        torch.testing.assert_close(h_het, h_het_ref, rtol=0.0, atol=0.0)
        ref_het = linear_projections(normed_het, [w_dense, w_q, w_static])
        for actual, expected in zip(outs_het, ref_het, strict=True):
            torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)

        # 3. Empty projections with residual still validates and updates residual once.
        h_empty = torch.randn_like(x)
        h_empty_expected = (h_empty.float() + x.float()).to(h_empty.dtype)
        assert (
            linear_projections(x, (), residual=h_empty, norm_weight=nw, norm_weight_offset=1.0)
            == ()
        )
        torch.testing.assert_close(h_empty, h_empty_expected, rtol=0.0, atol=0.0)


def _assert_fused_moe_block_cudagraph(
    delta: torch.Tensor,
    nw: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w_shared_gu: torch.Tensor,
    w_shared_down: torch.Tensor,
    moe_gu: torch.Tensor,
    moe_down: torch.Tensor,
) -> None:
    from piper_kernels.ops import (  # noqa: PLC0415
        ffn,
        moe_ffn,
    )

    static_delta = delta.clone()
    static_h = torch.randn_like(delta)
    static_ids = topk_ids.clone()
    static_wts = topk_weights.clone()
    static_out = torch.empty_like(static_delta)
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        p_g = prepare_input(
            static_delta,
            moe_gu,
            residual=static_h,
            norm_weight=nw,
            norm_weight_offset=1.0,
        )
        ffn(p_g, w_shared_gu, w_shared_down, out=static_out)
        moe_ffn(
            p_g,
            moe_gu,
            moe_down,
            static_ids,
            static_wts,
            out=static_out,
            accumulate=True,
        )
    new_delta = torch.randn_like(static_delta) * 0.25
    new_h = torch.randn_like(static_h)
    static_delta.copy_(new_delta)
    static_h.copy_(new_h)
    graph.replay()
    torch.cuda.synchronize()
    h_exp = new_h.clone()
    p_exp = prepare_input(new_delta, moe_gu, residual=h_exp, norm_weight=nw, norm_weight_offset=1.0)
    out_exp = ffn(p_exp, w_shared_gu, w_shared_down)
    out_exp = moe_ffn(
        p_exp,
        moe_gu,
        moe_down,
        static_ids,
        static_wts,
        out=out_exp,
        accumulate=True,
    )
    torch.testing.assert_close(static_h, h_exp, rtol=0.0, atol=0.0)
    assert torch.equal(static_out, out_exp)


@_trellis_w8a8
@pytest.mark.parametrize("moe_kind", ["convrot_int8", "convrot_trellis"])
def test_prepare_input_fused_norm_shared_moe_block_gpu(moe_kind: str) -> None:
    from piper_kernels.ops import (  # noqa: PLC0415
        ffn,
        moe_ffn,
    )

    torch.manual_seed(741)
    device = torch.device("cuda")
    hidden, inter, slots = 256, 256, 4
    w_router, w_shared_gu, w_shared_down, moe_gu, moe_down = _make_shared_moe_block_weights(
        moe_kind, hidden=hidden, inter=inter, slots=slots, device=device
    )

    delta = torch.randn(4, hidden, device=device, dtype=torch.bfloat16) * 0.25
    nw = torch.randn(hidden, device=device, dtype=torch.bfloat16)
    topk_ids = torch.randint(0, slots, (4, 2), device=device, dtype=torch.int64)
    topk_weights = torch.full((4, 2), 0.5, device=device, dtype=torch.bfloat16)

    with torch.inference_mode():
        p_warm = prepare_input(
            delta,
            moe_gu,
            residual=torch.randn_like(delta),
            norm_weight=nw,
            norm_weight_offset=1.0,
        )
        _ = linear(p_warm, w_router)
        _ = ffn(p_warm, w_shared_gu, w_shared_down)
        _ = moe_ffn(p_warm, moe_gu, moe_down, topk_ids, topk_weights)

        h = torch.randn_like(delta)
        h_init = h.clone()
        p_fused, launches = _record_triton_launches(
            lambda: prepare_input(delta, moe_gu, residual=h, norm_weight=nw, norm_weight_offset=1.0)
        )
        assert len(launches) == 1
        assert "convrot_int8_rms_norm_rotate_quantize_rows_kernel" in launches[0]

        ref_fp32, h_ref = _reference_norm_and_residual(
            delta,
            residual=h_init,
            has_rms_norm=True,
            norm_weight=nw,
            norm_eps=1e-6,
            norm_weight_offset=1.0,
            norm_gate=None,
            norm_gate_type="silu",
            keep_fp32=True,
        )
        assert h_ref is not None
        torch.testing.assert_close(h, h_ref, rtol=0.0, atol=0.0)
        p_ref = _reference_fused_int8_prepared(
            ref_fp32, logical_dtype=torch.bfloat16, group_size=256
        )
        _assert_fused_int8_snapshot_close(p_fused, p_ref)

        router_fused = linear(p_fused, w_router)
        shared_fused = ffn(p_fused, w_shared_gu, w_shared_down)
        block_fused = moe_ffn(
            p_fused,
            moe_gu,
            moe_down,
            topk_ids,
            topk_weights,
            out=shared_fused.clone(),
            accumulate=True,
        )
        router_ref = linear(p_ref, w_router)
        shared_ref = ffn(p_ref, w_shared_gu, w_shared_down)
        block_ref = moe_ffn(
            p_ref,
            moe_gu,
            moe_down,
            topk_ids,
            topk_weights,
            out=shared_ref.clone(),
            accumulate=True,
        )
        torch.testing.assert_close(router_fused, router_ref, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(block_fused, block_ref, rtol=2e-2, atol=2e-2)

        _assert_fused_moe_block_cudagraph(
            delta, nw, topk_ids, topk_weights, w_shared_gu, w_shared_down, moe_gu, moe_down
        )


def test_prepare_input_fused_norm_validation_and_autograd() -> None:
    torch.manual_seed(751)
    k = 64
    x = torch.randn(4, k, dtype=torch.bfloat16)
    h = torch.randn(4, k, dtype=torch.bfloat16)
    h_orig = h.clone()
    nw = torch.randn(k, dtype=torch.bfloat16)
    w_dense = torch.randn(32, k, dtype=torch.bfloat16)
    w_i8 = ConvRotInt8Tensor.from_hp(w_dense, group_size=64)

    with pytest.raises(ValueError, match="Cannot combine"):
        prepare_input(x, w_dense, activation="gelu_tanh", norm_weight=nw)
    with pytest.raises(ValueError, match="Cannot combine"):
        prepare_input(x, w_dense, up_first=True, residual=h)
    with pytest.raises(ValueError, match="norm_gate_type"):
        prepare_input(x, w_dense, norm_gate_type="relu")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Cannot combine"):
        linear_projections(x, [w_dense], activation="gelu_tanh", residual=h)

    with pytest.raises(TypeError, match=r"dense torch\.Tensor"):
        prepare_input(x, w_dense, residual=w_i8)
    with pytest.raises(TypeError, match=r"dense torch\.Tensor"):
        prepare_input(x, w_dense, norm_weight=w_i8)
    with pytest.raises(TypeError, match=r"dense torch\.Tensor"):
        prepare_input(x, w_dense, norm_gate=w_i8)

    with pytest.raises(ValueError, match="broadcast or negative strides"):
        prepare_input(x, w_dense, residual=h[:1].expand(4, k), norm_weight=nw)
    with pytest.raises(ValueError, match="broadcast or negative strides"):
        linear_projections(x, [w_dense], residual=h[:1].expand(4, k), norm_weight=nw)

    # Autograd rejected on quantized weights and residual without mutating residual.
    with pytest.raises(RuntimeError, match="autograd"):
        prepare_input(x, w_i8, norm_weight=nw.clone().requires_grad_(True))
    with pytest.raises(RuntimeError, match="autograd"):
        prepare_input(x.clone().requires_grad_(True), w_dense, residual=h, norm_weight=nw)
    with pytest.raises(RuntimeError, match="autograd"):
        linear_projections(x, [w_dense], residual=h, norm_weight=nw.clone().requires_grad_(True))
    torch.testing.assert_close(h, h_orig, rtol=0.0, atol=0.0)


@pytest.mark.gpu
@_gpu
def test_prepare_input_fused_norm_interleaved_and_dense_autograd_gpu() -> None:
    torch.manual_seed(752)
    device = torch.device("cuda")
    k = 64

    # Non-overlapping interleaved strided views succeed on prepare_input.
    inter_res = torch.as_strided(
        torch.randn(16, device=device, dtype=torch.bfloat16), (3, 2), (2, 3)
    )
    inter_res_ref = inter_res.clone()
    inter_x = torch.randn(3, 2, device=device, dtype=torch.bfloat16)
    inter_nw = torch.randn(2, device=device, dtype=torch.bfloat16)
    p_inter = prepare_input(
        inter_x,
        torch.randn(4, 2, device=device, dtype=torch.bfloat16),
        residual=inter_res,
        norm_weight=inter_nw,
    )
    exp_inter = rms_norm_reference(inter_x, inter_nw, residual=inter_res_ref)
    torch.testing.assert_close(inter_res, inter_res_ref, rtol=0.0, atol=0.0)
    torch.testing.assert_close(p_inter.data, exp_inter, rtol=1e-2, atol=1e-2)

    # Dense read-only RMSNorm preparation preserves autograd on GPU.
    x_grad = torch.randn(3, k, device=device, dtype=torch.float32, requires_grad=True)
    nw_grad = torch.randn(k, device=device, dtype=torch.float32, requires_grad=True)
    w_fp32 = torch.randn(16, k, device=device, dtype=torch.float32, requires_grad=True)
    p_grad = prepare_input(x_grad, w_fp32, norm_weight=nw_grad, norm_weight_offset=1.0)
    linear(p_grad, w_fp32).sum().backward()
    assert x_grad.grad is not None
    assert nw_grad.grad is not None
    assert w_fp32.grad is not None


def test_prepare_input_fused_norm_meta_empty_and_autocast() -> None:
    torch.manual_seed(753)
    k = 64
    nw = torch.randn(k, dtype=torch.bfloat16)
    w_dense = torch.randn(32, k, dtype=torch.bfloat16)
    w_i8 = ConvRotInt8Tensor.from_hp(w_dense, group_size=64)

    # Autocast dtype cast rejected when residual is provided (never drops in-place update).
    x_fp32 = torch.randn(4, k, dtype=torch.float32)
    h_fp32 = torch.randn(4, k, dtype=torch.float32)
    h_fp32_orig = h_fp32.clone()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        with pytest.raises(ValueError, match="autocast"):
            prepare_input(x_fp32, w_dense, residual=h_fp32, norm_weight=nw)
        with pytest.raises(ValueError, match="autocast"):
            linear_projections(x_fp32, [w_dense], residual=h_fp32, norm_weight=nw)
    torch.testing.assert_close(h_fp32, h_fp32_orig, rtol=0.0, atol=0.0)

    meta_x = torch.empty(2, 3, k, device="meta", dtype=torch.bfloat16)
    meta_h = torch.empty(2, 3, k, device="meta", dtype=torch.bfloat16)
    meta_nw = torch.empty(k, device="meta", dtype=torch.bfloat16)
    meta_w = ConvRotInt8Tensor.from_quantized(
        torch.empty(32, k, device="meta", dtype=torch.int8),
        torch.empty(32, 1, device="meta", dtype=torch.float32),
        group_size=64,
        logical_dtype=torch.bfloat16,
    )
    p_meta = prepare_input(meta_x, meta_w, residual=meta_h, norm_weight=meta_nw)
    assert p_meta.data.device.type == "meta"
    assert p_meta.data.shape == (2, 3, k)
    assert p_meta.scale is not None
    assert p_meta.scale.shape == (2, 3)

    p_meta_empty = prepare_input(
        torch.empty(0, k, device="meta", dtype=torch.bfloat16),
        meta_w,
        residual=torch.empty(0, k, device="meta", dtype=torch.bfloat16),
        norm_weight=meta_nw,
    )
    assert p_meta_empty.data.shape == (0, k)
    assert p_meta_empty.scale is not None
    assert p_meta_empty.scale.shape == (0,)

    with FakeTensorMode():
        fx = torch.empty(2, 3, k, device="cuda", dtype=torch.bfloat16)
        fh = torch.empty(2, 3, k, device="cuda", dtype=torch.bfloat16)
        fnw = torch.empty(k, device="cuda", dtype=torch.bfloat16)
        fw = ConvRotInt8Tensor.from_quantized(
            torch.empty(32, k, device="cuda", dtype=torch.int8),
            torch.empty(32, 1, device="cuda", dtype=torch.float32),
            group_size=64,
            logical_dtype=torch.bfloat16,
        )
        p_fake = prepare_input(fx, fw, residual=fh, norm_weight=fnw)
        assert p_fake.data.shape == (2, 3, k)

    empty_x = torch.empty(0, k, dtype=torch.bfloat16)
    empty_h = torch.empty(0, k, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
        prepare_input(empty_x, w_i8, residual=empty_h, norm_weight=nw)


@_int8_gpu
@pytest.mark.parametrize("width", [256, 5120, 9216])
def test_prepare_input_fused_norm_compile_fullgraph_dynamic_gpu(width: int) -> None:
    device = torch.device("cuda")
    torch.manual_seed(761 + width)
    torch.compiler.reset()
    w_i8 = ConvRotInt8Tensor.from_hp(
        torch.randn(128, width, device=device, dtype=torch.bfloat16) * 0.05, group_size=256
    )
    nw = torch.randn(width, device=device, dtype=torch.bfloat16)

    def run_with_res(inp: torch.Tensor, res: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        p = prepare_input(inp, w_i8, residual=res, norm_weight=nw, norm_weight_offset=1.0)
        assert p.scale is not None
        return p.data, p.scale

    counter = CompileCounterWithBackend("inductor")
    compiled = torch.compile(run_with_res, backend=counter, fullgraph=True, dynamic=True)
    with torch.no_grad():
        for shape in ((2, 3, width), (3, 5, width)):
            x = torch.randn(shape, device=device, dtype=torch.bfloat16) * 0.5
            x_orig = x.clone()
            h = torch.randn(shape, device=device, dtype=torch.bfloat16)
            h_ref = h.clone()
            q, s = compiled(x, h)
            p_ref = prepare_input(x, w_i8, residual=h_ref, norm_weight=nw, norm_weight_offset=1.0)
            assert p_ref.scale is not None
            torch.testing.assert_close(x, x_orig, rtol=0.0, atol=0.0)
            torch.testing.assert_close(h, h_ref, rtol=0.0, atol=0.0)
            torch.testing.assert_close(q, p_ref.data, rtol=0.0, atol=0.0)
            torch.testing.assert_close(s, p_ref.scale, rtol=1e-5, atol=1e-5)
    assert counter.frame_count == 1


@_int8_gpu
def test_linear_projections_fused_norm_compile_and_noncurrent_device_gpu() -> None:
    device = torch.device("cuda")
    torch.manual_seed(769)
    torch.compiler.reset()
    w1 = ConvRotInt8Tensor.from_hp(
        torch.randn(64, 256, device=device, dtype=torch.bfloat16) * 0.05, group_size=256
    )
    w2 = ConvRotInt8Tensor.from_hp(
        torch.randn(64, 256, device=device, dtype=torch.bfloat16) * 0.05, group_size=256
    )
    nw0 = torch.randn(256, device=device, dtype=torch.bfloat16)
    counter_proj = CompileCounterWithBackend("inductor")
    compiled_proj = torch.compile(
        lambda inp, res: linear_projections(
            inp, [w1, w2], residual=res, norm_weight=nw0, norm_weight_offset=1.0
        ),
        backend=counter_proj,
        fullgraph=True,
        dynamic=True,
    )
    compiled_ro = torch.compile(
        lambda inp: prepare_input(inp, w1, norm_weight=nw0, norm_weight_offset=1.0).data,
        fullgraph=True,
        dynamic=True,
    )
    with torch.no_grad():
        for shape in ((2, 3, 256), (3, 4, 256)):
            x = torch.randn(shape, device=device, dtype=torch.bfloat16) * 0.5
            x_orig = x.clone()
            h = torch.randn(shape, device=device, dtype=torch.bfloat16)
            h_ref = h.clone()
            o1, o2 = compiled_proj(x, h)
            r1, r2 = linear_projections(
                x, [w1, w2], residual=h_ref, norm_weight=nw0, norm_weight_offset=1.0
            )
            torch.testing.assert_close(h, h_ref, rtol=0.0, atol=0.0)
            torch.testing.assert_close(o1, r1, rtol=1e-2, atol=1e-2)
            torch.testing.assert_close(o2, r2, rtol=1e-2, atol=1e-2)

            q_ro = compiled_ro(x)
            torch.testing.assert_close(x, x_orig, rtol=0.0, atol=0.0)
            torch.testing.assert_close(
                q_ro, prepare_input(x, w1, norm_weight=nw0, norm_weight_offset=1.0).data
            )
    assert counter_proj.frame_count == 1

    if torch.cuda.device_count() >= 2:
        with torch.cuda.device(0):
            dev1 = torch.device("cuda", 1)
            w1_dev = ConvRotInt8Tensor.from_hp(
                torch.randn(64, 256, device=dev1, dtype=torch.bfloat16) * 0.05, group_size=256
            )
            x1 = torch.randn(3, 256, device=dev1, dtype=torch.bfloat16)
            h1 = torch.randn_like(x1)
            h1_ref = h1.clone()
            nw1 = torch.randn(256, device=dev1, dtype=torch.bfloat16)
            with torch.inference_mode():
                p1 = prepare_input(x1, w1_dev, residual=h1, norm_weight=nw1)
            assert torch.cuda.current_device() == 0
            assert p1.data.device == dev1
            expected_h1 = (h1_ref.float() + x1.float()).to(h1_ref.dtype)
            torch.testing.assert_close(h1, expected_h1, rtol=0.0, atol=0.0)


def _load_int8_triton():
    from piper_kernels.weights._convrot.int8 import triton as int8_triton  # noqa: PLC0415

    return int8_triton


@pytest.mark.parametrize(
    (
        "grouped_in_row",
        "single_pass",
        "is_grouped_weight",
        "block_g",
        "block_k",
        "num_warps",
        "has_rms_norm",
        "gate_is_sigmoid",
        "gate_broadcast_width",
    ),
    [
        pytest.param(False, True, False, 1, 4096, 8, True, False, 1, id="single-pass-4096-w8"),
        pytest.param(
            False, True, True, 1, 8192, 16, True, False, 1, id="single-pass-8192-grouped-w16"
        ),
        pytest.param(False, False, False, 1, 2048, 8, True, False, 1, id="two-pass-2048-w8"),
        pytest.param(True, True, True, 4, 2048, 16, True, False, 1, id="grouped-single-4x2048-w16"),
        pytest.param(True, True, True, 32, 128, 8, True, False, 1, id="grouped-subgs-32x128-w8"),
        pytest.param(True, True, True, 16, 64, 4, True, False, 1, id="grouped-subgs-16x64-w4"),
        pytest.param(
            False, True, False, 1, 4096, 8, False, True, 1, id="ungated-norm-sigmoid-elem-4096"
        ),
        pytest.param(
            False, True, False, 1, 4096, 8, False, True, 128, id="ungated-norm-sigmoid-scalar-4096"
        ),
        pytest.param(
            False,
            False,
            False,
            1,
            2048,
            8,
            False,
            True,
            128,
            id="ungated-norm-sigmoid-scalar-twopass",
        ),
    ],
)
@pytest.mark.parametrize(
    "target",
    [
        *[pytest.param(("cuda", arch, 32), id=f"cuda-{arch}") for arch in (80, 89, 120)],
        pytest.param(
            ("hip", "gfx1201", 32),
            id="hip-gfx1201",
            marks=pytest.mark.skipif(sys.platform != "linux", reason="HIP compiler is Linux-only"),
        ),
    ],
)
def test_fused_norm_rotate_quantize_kernel_compiles_zero_spills(
    target: tuple[str, int | str, int],
    grouped_in_row: bool,
    single_pass: bool,
    is_grouped_weight: bool,
    block_g: int,
    block_k: int,
    num_warps: int,
    has_rms_norm: bool,
    gate_is_sigmoid: bool,
    gate_broadcast_width: int,
) -> None:
    triton = pytest.importorskip("triton")
    from triton.backends.compiler import GPUTarget  # noqa: PLC0415
    from triton.compiler import ASTSource  # noqa: PLC0415

    int8_triton = _load_int8_triton()

    gpu_target = GPUTarget(*target)
    sig = {
        "x_ptr": "*bf16",
        "res_ptr": "*bf16",
        "w_ptr": "*bf16",
        "gate_ptr": "*bf16",
        "norm_out_ptr": "*bf16",
        "q_ptr": "*i8",
        "scale_ptr": "*fp32",
        "static_scale_ptr": "*fp32",
        "rows": "i64",
        "row_width": "i32",
        "num_groups": "i32",
        "group_dim": "i32",
        "sx_row": "i64",
        "sr_row": "i64",
        "sw_group": "i64",
        "sw": "i64",
        "sg_row": "i64",
        "sn_row": "i64",
        "eps": "fp32",
        "weight_offset": "fp32",
    }
    constexprs: dict[str, object] = {
        "group_size": 256 if has_rms_norm else 64,
        "has_residual": has_rms_norm,
        "has_rms_norm": has_rms_norm,
        "has_norm_weight": has_rms_norm,
        "is_grouped_weight": is_grouped_weight,
        "grouped_in_row": grouped_in_row,
        "has_norm_weight_offset": has_rms_norm,
        "has_norm_gate": True,
        "gate_is_sigmoid": gate_is_sigmoid,
        "has_norm_out": has_rms_norm,
        "has_static_scale": False,
        "single_pass": single_pass,
        "block_g": block_g,
        "block_k": block_k,
        "accelerator_backend": gpu_target.backend,
        "reciprocal_scale": gpu_target.backend == "hip",
        "all_row_contiguous": not has_rms_norm,
        "gate_broadcast_width": gate_broadcast_width,
        "use_warp32": False,
        "pdl_launch_dependents": gpu_target.backend == "cuda" and int(gpu_target.arch) >= 100,
    }
    source = ASTSource(
        int8_triton.convrot_int8_rms_norm_rotate_quantize_rows_kernel, sig, constexprs=constexprs
    )
    if gpu_target.backend == "hip":
        compiled = triton.compile(source, target=gpu_target, options={"num_warps": num_warps})
        assert compiled.asm["hsaco"]
        amdgcn = compiled.asm["amdgcn"]
        vgpr_spills = re.search(r"\.vgpr_spill_count:\s*(\d+)", amdgcn)
        priv_size = re.search(r"\.private_segment_fixed_size:\s*(\d+)", amdgcn)
        assert vgpr_spills is not None
        assert int(vgpr_spills.group(1)) == 0
        assert priv_size is not None
        assert int(priv_size.group(1)) == 0
        return
    compiled, spills = compile_with_spill_stores(
        source, target=gpu_target, options={"num_warps": num_warps}
    )
    assert compiled.asm["ptx"]
    assert ("griddepcontrol.launch_dependents" in compiled.asm["ptx"]) is (
        int(gpu_target.arch) >= 100
    )
    assert spills == 0


@pytest.mark.parametrize("single_pass", [True, False], ids=["single-pass", "two-pass"])
@pytest.mark.parametrize(
    "target",
    [
        *[pytest.param(("cuda", arch, 32), id=f"cuda-{arch}") for arch in (80, 89, 120, 121)],
        pytest.param(
            ("hip", "gfx1201", 32),
            id="hip-gfx1201",
            marks=pytest.mark.skipif(sys.platform != "linux", reason="HIP compiler is Linux-only"),
        ),
    ],
)
def test_fused_norm_rotate_quantize_dynamic_matches_eager_codegen(
    target: tuple[str, int | str, int],
    single_pass: bool,
) -> None:
    """Unspecialized dynamic ``row_width``/strides emit identical vectorized ISA to eager."""
    triton = pytest.importorskip("triton")
    from triton.backends.compiler import GPUTarget  # noqa: PLC0415
    from triton.compiler import ASTSource  # noqa: PLC0415

    int8_triton = _load_int8_triton()
    gpu_target = GPUTarget(*target)
    sig = {
        "x_ptr": "*bf16",
        "res_ptr": "*bf16",
        "w_ptr": "*bf16",
        "gate_ptr": "*bf16",
        "norm_out_ptr": "*bf16",
        "q_ptr": "*i8",
        "scale_ptr": "*fp32",
        "static_scale_ptr": "*fp32",
        "rows": "i32",
        "row_width": "i32",
        "group_dim": "i32",
        "sx_row": "i32",
        "sr_row": "i32",
        "sw_group": "i32",
        "sg_row": "i32",
        "sn_row": "i32",
        "eps": "fp32",
        "weight_offset": "fp32",
    }
    constexprs: dict[str, object] = {
        "num_groups": 1,
        "sw": 1,
        "group_size": 256,
        "has_residual": True,
        "has_rms_norm": True,
        "has_norm_weight": True,
        "is_grouped_weight": False,
        "grouped_in_row": False,
        "has_norm_weight_offset": True,
        "has_norm_gate": False,
        "gate_is_sigmoid": False,
        "has_norm_out": True,
        "has_static_scale": False,
        "single_pass": single_pass,
        "block_g": 1,
        "block_k": 4096,
        "accelerator_backend": gpu_target.backend,
        "reciprocal_scale": gpu_target.backend == "hip",
        "all_row_contiguous": True,
        "gate_broadcast_width": 1,
        "use_warp32": False,
        "pdl_launch_dependents": gpu_target.backend == "cuda" and int(gpu_target.arch) >= 100,
    }
    # Inductor dynamic=True marks pointer alignment only, omitting divisibility on SymInt widths.
    dynamic_attrs = {(i,): [["tt.divisibility", 16]] for i in (0, 1, 2, 3, 4, 5, 6, 7, 14)}
    eager_attrs = {
        (i,): [["tt.divisibility", 16]] for i in (0, 1, 2, 3, 4, 5, 6, 7, 9, 11, 12, 13, 14, 16, 17)
    }
    dynamic_source = ASTSource(
        int8_triton.convrot_int8_rms_norm_rotate_quantize_rows_kernel,
        sig,
        constexprs=constexprs,
        attrs=dynamic_attrs,
    )
    eager_source = ASTSource(
        int8_triton.convrot_int8_rms_norm_rotate_quantize_rows_kernel,
        sig,
        constexprs=constexprs,
        attrs=eager_attrs,
    )
    if gpu_target.backend == "hip":
        compiled_dyn = triton.compile(dynamic_source, target=gpu_target, options={"num_warps": 8})
        compiled_eag = triton.compile(eager_source, target=gpu_target, options={"num_warps": 8})
        assert compiled_dyn.asm["hsaco"]
        amdgcn = compiled_dyn.asm["amdgcn"]
        vgpr_spills = re.search(r"\.vgpr_spill_count:\s*(\d+)", amdgcn)
        priv_size = re.search(r"\.private_segment_fixed_size:\s*(\d+)", amdgcn)
        assert vgpr_spills is not None
        assert int(vgpr_spills.group(1)) == 0
        assert priv_size is not None
        assert int(priv_size.group(1)) == 0
        assert amdgcn == compiled_eag.asm["amdgcn"]
        return
    compiled_dyn, spills = compile_with_spill_stores(
        dynamic_source, target=gpu_target, options={"num_warps": 8}
    )
    compiled_eag, _ = compile_with_spill_stores(
        eager_source, target=gpu_target, options={"num_warps": 8}
    )
    assert spills == 0
    assert compiled_dyn.asm["ptx"] == compiled_eag.asm["ptx"]


@pytest.mark.parametrize(
    ("transport", "world_size", "block_k", "num_warps", "is_vec16"),
    [
        pytest.param("p2p_push", 2, 2048, 8, True, id="p2p-w2-k2048"),
        pytest.param("host_mapped", 4, 4096, 8, True, id="host-w4-k4096"),
        pytest.param("p2p_push", 2, 8192, 16, True, id="p2p-w2-k8192"),
        pytest.param("host_mapped", 2, 2048, 8, False, id="host-w2-k2048-unaligned"),
    ],
)
@pytest.mark.parametrize(
    "target",
    [
        *[pytest.param(("cuda", arch, 32), id=f"cuda-{arch}") for arch in (80, 120)],
        pytest.param(
            ("hip", "gfx1201", 32),
            id="hip-gfx1201",
            marks=pytest.mark.skipif(sys.platform != "linux", reason="HIP compiler is Linux-only"),
        ),
    ],
)
def test_all_reduce_rms_norm_rotate_quantize_kernel_compiles_zero_spills(
    target: tuple[str, int | str, int],
    transport: str,
    world_size: int,
    block_k: int,
    num_warps: int,
    is_vec16: bool,
) -> None:
    triton = pytest.importorskip("triton")
    from triton.backends.compiler import GPUTarget  # noqa: PLC0415
    from triton.compiler import ASTSource  # noqa: PLC0415

    int8_triton = _load_int8_triton()

    gpu_target = GPUTarget(*target)
    sig = {
        "x_ptr": "*bf16",
        "res_ptr": "*bf16",
        "w_ptr": "*bf16",
        "gate_ptr": "*bf16",
        "norm_out_ptr": "*bf16",
        "q_ptr": "*i8",
        "scale_ptr": "*fp32",
        "static_scale_ptr": "*fp32",
        "data_ptrs_ptr": "*i64",
        "flag_ptrs_ptr": "*i64",
        "state_ptr": "*i64",
        "rank": "i32",
        "rows": "i32",
        "row_units": "i32",
        "slot_units": "i64",
        "row_slot_units": "i32",
        "flag_row_stride": "i32",
        "sr_row": "i64",
        "sw": "i64",
        "sg_row": "i64",
        "sn_row": "i64",
        "eps": "fp32",
        "weight_offset": "fp32",
        "timeout_ns": "i64",
    }
    constexprs: dict[str, object] = {
        "group_size": 256,
        "world_size": world_size,
        "num_slots": 2,
        "block_k": block_k,
        "vec_elems": 8,
        "is_p2p_push": transport == "p2p_push",
        "is_vec16": is_vec16,
        "has_residual": True,
        "has_rms_norm": True,
        "has_norm_weight": True,
        "has_norm_weight_offset": True,
        "has_norm_gate": True,
        "gate_is_sigmoid": False,
        "has_norm_out": True,
        "has_static_scale": False,
        "accelerator_backend": gpu_target.backend,
        "reciprocal_scale": gpu_target.backend == "hip",
    }
    source = ASTSource(
        int8_triton.convrot_int8_all_reduce_rms_norm_rotate_quantize_rows_kernel,
        sig,
        constexprs=constexprs,
        attrs={},
    )
    if gpu_target.backend == "hip":
        compiled = triton.compile(source, target=gpu_target, options={"num_warps": num_warps})
        assert compiled.asm["hsaco"]
        amdgcn = compiled.asm["amdgcn"]
        vgpr_spills = re.search(r"\.vgpr_spill_count:\s*(\d+)", amdgcn)
        priv_size = re.search(r"\.private_segment_fixed_size:\s*(\d+)", amdgcn)
        assert vgpr_spills is not None
        assert int(vgpr_spills.group(1)) == 0
        assert priv_size is not None
        assert int(priv_size.group(1)) == 0
        assert not re.search(r"atomic_[^\n]*(SCOPE_SYS|sc0 sc1)", amdgcn)
        return
    compiled, spills = compile_with_spill_stores(
        source, target=gpu_target, options={"num_warps": num_warps}
    )
    ptx = compiled.asm["ptx"]
    assert ptx
    assert spills == 0
    assert not re.search(r"\batom\.[^\n]*\.sys\b", ptx)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/ROCm GPU")
@pytest.mark.parametrize("hidden_dim", [2304, 10240], ids=["single-pass", "two-pass"])
def test_prepare_input_norm_out_single_gpu_matches_unfused(hidden_dim: int) -> None:
    """``prepare_input(..., norm_out=...)`` matches standalone ``rms_norm`` + ``prepare_input``."""
    device = torch.device("cuda", 0)
    torch.manual_seed(41 + hidden_dim)
    x = torch.randn((2, hidden_dim), dtype=torch.bfloat16, device=device)
    res_fused = torch.randn_like(x)
    res_base = res_fused.clone()
    res_ref = res_fused.clone()
    nw = torch.randn((hidden_dim,), dtype=torch.bfloat16, device=device)
    w_hp = torch.randn((64, hidden_dim), dtype=torch.bfloat16, device=device)
    w_int8 = ConvRotInt8Tensor.from_hp(w_hp, group_size=256)
    norm_out = torch.empty_like(x)

    with torch.inference_mode():
        ref_norm = rms_norm(x, nw, eps=1e-5, weight_offset=1.0, residual=res_ref)
        base_prep = prepare_input(
            x,
            w_int8,
            residual=res_base,
            norm_weight=nw,
            norm_eps=1e-5,
            norm_weight_offset=1.0,
        )
        fused_prep = prepare_input(
            x,
            w_int8,
            residual=res_fused,
            norm_weight=nw,
            norm_eps=1e-5,
            norm_weight_offset=1.0,
            norm_out=norm_out,
        )

    assert torch.equal(res_fused, res_base)
    torch.testing.assert_close(res_fused, res_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(norm_out, ref_norm, rtol=1e-2, atol=1e-2)
    assert torch.equal(fused_prep.data, base_prep.data)
    assert fused_prep.scale is not None
    assert base_prep.scale is not None
    assert torch.equal(fused_prep.scale, base_prep.scale)
    assert torch.equal(linear(fused_prep, w_int8), linear(base_prep, w_int8))

    # Full-graph dynamic torch.compile must trace norm_out without touching data_ptr().
    torch.compiler.reset()
    counter = CompileCounterWithBackend("inductor")

    def _compiled_fn(
        inp: torch.Tensor, res: torch.Tensor, n_out: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        p = prepare_input(
            inp,
            w_int8,
            residual=res,
            norm_weight=nw,
            norm_eps=1e-5,
            norm_weight_offset=1.0,
            norm_out=n_out,
        )
        assert p.scale is not None
        return p.data, p.scale

    compiled = torch.compile(_compiled_fn, backend=counter, fullgraph=True, dynamic=True)
    with torch.inference_mode():
        for rows in (2, 5):
            xi = torch.randn((rows, hidden_dim), dtype=torch.bfloat16, device=device)
            ri_c = torch.randn_like(xi)
            ri_e = ri_c.clone()
            no_c = torch.empty_like(xi)
            no_e = torch.empty_like(xi)
            qc, sc = compiled(xi, ri_c, no_c)
            pe = prepare_input(
                xi,
                w_int8,
                residual=ri_e,
                norm_weight=nw,
                norm_eps=1e-5,
                norm_weight_offset=1.0,
                norm_out=no_e,
            )
            assert pe.scale is not None
            assert torch.equal(ri_c, ri_e)
            assert torch.equal(no_c, no_e)
            assert torch.equal(qc, pe.data)
            assert torch.equal(sc, pe.scale)
    assert counter.frame_count == 1


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/ROCm GPU")
@pytest.mark.parametrize("hidden_dim", [2304, 10240], ids=["single-pass", "two-pass"])
def test_prepare_input_norm_out_strided_compile_matches_eager(hidden_dim: int) -> None:
    """Non-contiguous row-strided slices keep ``all_row_contiguous=False`` and match eager."""
    device = torch.device("cuda", 0)
    torch.manual_seed(97 + hidden_dim)
    nw = torch.randn((hidden_dim,), dtype=torch.bfloat16, device=device)
    w_hp = torch.randn((64, hidden_dim), dtype=torch.bfloat16, device=device)
    w_int8 = ConvRotInt8Tensor.from_hp(w_hp, group_size=256)

    torch.compiler.reset()
    counter = CompileCounterWithBackend("inductor")

    def _compiled_fn(
        inp: torch.Tensor, res: torch.Tensor, n_out: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        p = prepare_input(
            inp,
            w_int8,
            residual=res,
            norm_weight=nw,
            norm_eps=1e-5,
            norm_weight_offset=1.0,
            norm_out=n_out,
        )
        assert p.scale is not None
        return p.data, p.scale

    compiled = torch.compile(_compiled_fn, backend=counter, fullgraph=True, dynamic=True)
    with torch.inference_mode():
        for rows in (2, 5):
            xi = torch.randn((rows, hidden_dim + 1), dtype=torch.bfloat16, device=device)[
                :, :hidden_dim
            ]
            ri_c = torch.randn((rows, hidden_dim + 1), dtype=torch.bfloat16, device=device)[
                :, :hidden_dim
            ]
            ri_e = ri_c.clone()
            no_c = torch.empty((rows, hidden_dim + 1), dtype=torch.bfloat16, device=device)[
                :, :hidden_dim
            ]
            no_e = torch.empty((rows, hidden_dim + 1), dtype=torch.bfloat16, device=device)[
                :, :hidden_dim
            ]
            qc, sc = compiled(xi, ri_c, no_c)
            pe = prepare_input(
                xi,
                w_int8,
                residual=ri_e,
                norm_weight=nw,
                norm_eps=1e-5,
                norm_weight_offset=1.0,
                norm_out=no_e,
            )
            assert pe.scale is not None
            assert torch.equal(ri_c, ri_e)
            assert torch.equal(no_c, no_e)
            assert torch.equal(qc, pe.data)
            assert torch.equal(sc, pe.scale)
    assert counter.frame_count == 1


def _assert_grouped_prepare_matches_ref(
    prep: PreparedActivation,
    out: torch.Tensor,
    w_q: ConvRotInt8Tensor,
    x_in: torch.Tensor,
    *,
    res_init: torch.Tensor | None,
    res_test: torch.Tensor | None,
    nw: torch.Tensor,
    norm_out: torch.Tensor,
    act_scale: torch.Tensor | None,
    shape_cfg: tuple[int, int, int, str],
) -> None:
    g, h, gs, layout_case = shape_cfg
    if res_init is not None:
        assert res_test is not None
        res_ref = (res_init.float() + x_in.float()).to(torch.bfloat16)
        torch.testing.assert_close(res_test, res_ref, rtol=1e-2, atol=1e-2)
        base_fp32 = (res_ref.unflatten(-1, (g, h)) if layout_case == "B" else res_ref).float()
    else:
        base_fp32 = (x_in.unflatten(-1, (g, h)) if layout_case == "B" else x_in).float()

    inv = torch.rsqrt((base_fp32 * base_fp32).mean(dim=-1, keepdim=True) + 1e-6)
    norm_fp32 = base_fp32 * inv * (1.0 + nw.float())
    no_ref = norm_fp32.to(torch.bfloat16)
    if layout_case == "B":
        no_ref = no_ref.flatten(-2)
    torch.testing.assert_close(norm_out, no_ref, rtol=1e-2, atol=1e-2)

    rot_in = norm_fp32.flatten(-2) if layout_case in ("A", "B") else norm_fp32
    p_ref = _reference_fused_int8_prepared(
        rot_in, logical_dtype=torch.bfloat16, group_size=gs, input_scale_source=act_scale
    )
    assert prep.format == "convrot_int8"
    assert prep.scale is not None
    assert p_ref.scale is not None
    assert prep.data.shape == p_ref.data.shape
    assert prep.scale.shape == p_ref.scale.shape
    max_q_diff = (prep.data.to(torch.int16) - p_ref.data.to(torch.int16)).abs().max().item()
    assert max_q_diff <= 2
    torch.testing.assert_close(prep.scale, p_ref.scale, rtol=1e-2, atol=1e-4)
    out_ref = linear(p_ref, w_q)
    torch.testing.assert_close(out, out_ref, rtol=2e-2, atol=5e-2)


@_int8_gpu
@pytest.mark.parametrize(
    ("m", "g", "h", "k_mult", "layout_case", "with_res", "static"),
    [
        pytest.param(4, 4, 2048, 4, "A", False, False, id="A-4x2048-plain"),
        pytest.param(4, 4, 2048, 4, "A", True, False, id="A-4x2048-res-dyn"),
        pytest.param(4, 4, 2048, 4, "A", True, True, id="A-4x2048-res-static"),
        pytest.param(4, 4, 2048, 4, "B", True, False, id="B-flat-4x2048-res"),
        pytest.param(4, 4, 2560, 4, "A", True, False, id="A-4x2560-res"),
        pytest.param(4, 4, 5120, 4, "A", True, False, id="A-4x5120-res-dyn"),
        pytest.param(4, 4, 5120, 4, "A", True, True, id="A-4x5120-res-static"),
        pytest.param(4, 4, 5120, 4, "B", True, False, id="B-flat-4x5120-res"),
        pytest.param(4, 4, 2048, 1, "C", True, False, id="C-pergroup-4x2048-res"),
        pytest.param(4, 4, 192, 4, "A", True, False, id="A-nondiv-4x192"),
    ],
)
def test_prepare_input_grouped_int8_gpu(
    m: int,
    g: int,
    h: int,
    k_mult: int,
    layout_case: str,
    with_res: bool,
    static: bool,
) -> None:
    device = torch.device("cuda", 0)
    torch.manual_seed(901 + m + h + k_mult)
    gs = 256
    k = h * k_mult
    w_hp = torch.randn(64, k, device=device, dtype=torch.bfloat16) * (k**-0.5)
    act_scale = torch.tensor(0.05, device=device, dtype=torch.float32) if static else None
    w_q = ConvRotInt8Tensor.from_hp(w_hp, group_size=gs, act_per_tensor_scale=act_scale)
    nw = torch.randn(g, h, device=device, dtype=torch.bfloat16)

    x_in = torch.randn(m, g, h, device=device, dtype=torch.bfloat16)
    if layout_case == "B":
        x_in = x_in.flatten(-2).contiguous()
    res_init = torch.randn_like(x_in) if with_res else None
    res_test = None if res_init is None else res_init.clone()
    norm_out = torch.empty_like(x_in)

    with torch.inference_mode():
        prep = prepare_input(
            x_in,
            w_q,
            residual=res_test,
            norm_weight=nw,
            norm_weight_offset=1.0,
            norm_out=norm_out,
        )
        out = linear(prep, w_q)

    assert out.shape == (*prep.leading_shape, 64)
    _assert_grouped_prepare_matches_ref(
        prep,
        out,
        w_q,
        x_in,
        res_init=res_init,
        res_test=res_test,
        nw=nw,
        norm_out=norm_out,
        act_scale=act_scale,
        shape_cfg=(g, h, gs, layout_case),
    )


@_int8_gpu
@pytest.mark.parametrize(
    ("k_mult", "flat_input"),
    [
        pytest.param(4, False, id="flattened-4x2048"),
        pytest.param(4, True, id="pre-flattened-4x2048"),
        pytest.param(1, False, id="per-group-4x2048"),
    ],
)
def test_prepare_input_grouped_single_launch_gpu(k_mult: int, flat_input: bool) -> None:
    device = torch.device("cuda", 0)
    torch.manual_seed(940 + k_mult)
    g, h = 4, 2048
    w_q = ConvRotInt8Tensor.from_hp(
        torch.randn(64, h * k_mult, device=device, dtype=torch.bfloat16) * 0.05, group_size=256
    )
    nw = torch.randn(g, h, device=device, dtype=torch.bfloat16)
    x = torch.randn(4, g, h, device=device, dtype=torch.bfloat16)
    if flat_input:
        x = x.flatten(-2).contiguous()
    res = torch.randn_like(x)
    norm_out = torch.empty_like(x)

    with torch.inference_mode():
        _ = prepare_input(
            x,
            w_q,
            residual=res.clone(),
            norm_weight=nw,
            norm_weight_offset=1.0,
            norm_out=norm_out,
        )
        _, launches = _record_triton_launches(
            lambda: prepare_input(
                x,
                w_q,
                residual=res,
                norm_weight=nw,
                norm_weight_offset=1.0,
                norm_out=norm_out,
            )
        )
    assert len(launches) == 1, launches


@_trellis_w8a8
def test_prepare_input_and_linear_projections_grouped_trellis_moe_dense_gpu() -> None:
    device = torch.device("cuda", 0)
    torch.manual_seed(950)
    g, h = 4, 2048
    k = g * h

    x_in = torch.randn(2, g, h, device=device, dtype=torch.bfloat16)
    res_init = torch.randn(2, g, h, device=device, dtype=torch.bfloat16)
    nw = torch.randn(g, h, device=device, dtype=torch.bfloat16)

    w_trellis = _make_trellis_weight(64, k, device=device, dtype=torch.bfloat16)
    w_int8 = ConvRotInt8Tensor.from_hp(
        torch.randn(64, k, device=device, dtype=torch.bfloat16) * 0.05, group_size=256
    )
    w_dense = torch.randn(64, k, device=device, dtype=torch.bfloat16) * 0.05

    with torch.inference_mode():
        # Mixed Trellis + INT8 sibling projections share a single fused preparation pass.
        res_q = res_init.clone()
        y_t, y_i = linear_projections(
            x_in,
            (w_trellis, w_int8),
            residual=res_q,
            norm_weight=nw,
            norm_weight_offset=1.0,
        )
        assert y_t.shape == (2, 64)
        assert y_i.shape == (2, 64)

        # Dense + INT8 heterogeneous projections apply residual add exactly once.
        res_m = res_init.clone()
        y_d, y_i2 = linear_projections(
            x_in,
            (w_dense, w_int8),
            residual=res_m,
            norm_weight=nw,
            norm_weight_offset=1.0,
        )
        res_ref = res_init.clone()
        norm_bf16 = rms_norm(x_in, nw, weight_offset=1.0, residual=res_ref).flatten(-2)
        assert y_d.shape == (2, 64)
        torch.testing.assert_close(res_m, res_q, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(y_d, F.linear(norm_bf16, w_dense), rtol=2e-2, atol=2e-2)
        assert torch.equal(y_i2, y_i)

        # Empty projections still apply residual add in place.
        res_empty = res_init.clone()
        empty_out = linear_projections(
            x_in,
            [],
            residual=res_empty,
            norm_weight=nw,
            norm_weight_offset=1.0,
        )
        assert empty_out == ()
        torch.testing.assert_close(res_empty, res_q, rtol=1e-2, atol=1e-2)

        # Grouped 3-D MoE weight preparation flattening [B, G, H] -> [B, G * H].
        _, _, _, moe_gu, _ = _make_shared_moe_block_weights(
            "convrot_int8", hidden=k, inter=256, slots=2, device=device
        )
        res_moe = res_init.clone()
        p_moe = prepare_input(
            x_in,
            moe_gu,
            residual=res_moe,
            norm_weight=nw,
            norm_weight_offset=1.0,
        )
        assert p_moe.data.shape == (2, k)
        assert p_moe.leading_shape == (2,)
        torch.testing.assert_close(res_moe, res_q, rtol=1e-2, atol=1e-2)

    # Dense read-only grouped preparation preserves autograd.
    xg = torch.randn(2, 2, 64, device=device, dtype=torch.float32, requires_grad=True)
    nwg = torch.randn(2, 64, device=device, dtype=torch.float32, requires_grad=True)
    wg = torch.randn(16, 128, device=device, dtype=torch.float32, requires_grad=True)
    pg = prepare_input(xg, wg, norm_weight=nwg, norm_weight_offset=1.0)
    linear(pg, wg).sum().backward()
    assert xg.grad is not None
    assert nwg.grad is not None
    assert wg.grad is not None


@_int8_gpu
@pytest.mark.parametrize("group_dim", [2048, 5120], ids=["4x2048", "4x5120"])
def test_prepare_input_grouped_compile_and_cudagraph_gpu(group_dim: int) -> None:
    device = torch.device("cuda", 0)
    torch.manual_seed(960 + group_dim)
    torch.compiler.reset()
    w_q = ConvRotInt8Tensor.from_hp(
        torch.randn(64, 4 * group_dim, device=device, dtype=torch.bfloat16) * 0.05, group_size=256
    )
    nw = torch.randn(4, group_dim, device=device, dtype=torch.bfloat16)

    def _run(
        inp: torch.Tensor, res: torch.Tensor, n_out: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        p = prepare_input(
            inp,
            w_q,
            residual=res,
            norm_weight=nw,
            norm_weight_offset=1.0,
            norm_out=n_out,
        )
        assert p.scale is not None
        return p.data, p.scale

    counter = CompileCounterWithBackend("inductor")
    compiled = torch.compile(_run, backend=counter, fullgraph=True, dynamic=True)
    with torch.inference_mode():
        for m in (2, 5):
            xi = torch.randn(m, 4, group_dim, device=device, dtype=torch.bfloat16)
            ri_c = torch.randn(m, 4, group_dim, device=device, dtype=torch.bfloat16)
            ri_e = ri_c.clone()
            no_c = torch.empty_like(ri_c)
            no_e = torch.empty_like(ri_c)
            qc, sc = compiled(xi, ri_c, no_c)
            qe, se = _run(xi, ri_e, no_e)
            torch.testing.assert_close(ri_c, ri_e, rtol=1e-2, atol=1e-2)
            torch.testing.assert_close(no_c, no_e, rtol=1e-2, atol=1e-2)
            assert int((qc.int() - qe.int()).abs().max().item()) <= 1
            torch.testing.assert_close(sc, se, rtol=1e-4, atol=1e-4)
    assert counter.frame_count == 1

    # CUDA/HIP Graph capture and replay.
    with torch.inference_mode():
        gx = torch.randn(4, 4, group_dim, device=device, dtype=torch.bfloat16)
        gr = torch.randn(4, 4, group_dim, device=device, dtype=torch.bfloat16)
        gno = torch.empty_like(gr)
        _ = _run(gx, gr.clone(), gno)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            gq, gs = _run(gx, gr, gno)
        nx = torch.randn_like(gx)
        nr = torch.randn_like(gr)
        nr_ref = nr.clone()
        nno_ref = torch.empty_like(nr)
        gx.copy_(nx)
        gr.copy_(nr)
        graph.replay()
        torch.cuda.synchronize()
        eq, es = _run(nx, nr_ref, nno_ref)
        torch.testing.assert_close(gr, nr_ref, rtol=0.0, atol=0.0)
        torch.testing.assert_close(gno, nno_ref, rtol=0.0, atol=0.0)
        assert torch.equal(gq, eq)
        torch.testing.assert_close(gs, es, rtol=0.0, atol=0.0)


def test_prepare_input_grouped_validation_meta_and_fake() -> None:
    g, h = 4, 64
    k = g * h
    x = torch.randn(2, g, h, dtype=torch.bfloat16)
    res = torch.randn(2, g, h, dtype=torch.bfloat16)
    res_orig = res.clone()
    nw = torch.randn(g, h, dtype=torch.bfloat16)
    w_dense = torch.randn(32, k, dtype=torch.bfloat16)
    w_meta = ConvRotInt8Tensor.from_quantized(
        torch.empty(32, k, device="meta", dtype=torch.int8),
        torch.empty(32, 1, device="meta", dtype=torch.float32),
        group_size=64,
        logical_dtype=torch.bfloat16,
    )

    p_meta = prepare_input(
        torch.empty(2, g, h, device="meta", dtype=torch.bfloat16),
        w_meta,
        residual=torch.empty(2, g, h, device="meta", dtype=torch.bfloat16),
        norm_weight=torch.empty(g, h, device="meta", dtype=torch.bfloat16),
        norm_weight_offset=1.0,
    )
    assert p_meta.data.device.type == "meta"
    assert p_meta.data.shape == (2, k)
    assert p_meta.scale is not None
    assert p_meta.scale.shape == (2,)

    with FakeTensorMode():
        fw = ConvRotInt8Tensor.from_quantized(
            torch.empty(32, k, device="cuda", dtype=torch.int8),
            torch.empty(32, 1, device="cuda", dtype=torch.float32),
            group_size=64,
            logical_dtype=torch.bfloat16,
        )
        p_fake = prepare_input(
            torch.empty(2, g, h, device="cuda", dtype=torch.bfloat16),
            fw,
            residual=torch.empty(2, g, h, device="cuda", dtype=torch.bfloat16),
            norm_weight=torch.empty(g, h, device="cuda", dtype=torch.bfloat16),
        )
        assert p_fake.data.shape == (2, k)

    # Validation errors never mutate residual.
    with pytest.raises(ValueError, match="incompatible with in_features"):
        prepare_input(
            x,
            torch.randn(32, 128, dtype=torch.bfloat16),
            residual=res,
            norm_weight=nw,
        )
    with pytest.raises(ValueError, match="disjoint from residual"):
        prepare_input(x, w_dense, residual=res, norm_weight=nw, norm_out=res)
    with pytest.raises(RuntimeError, match="autograd"):
        prepare_input(
            x,
            w_dense,
            residual=res,
            norm_weight=nw.clone().requires_grad_(True),
        )
    torch.testing.assert_close(res, res_orig, rtol=0.0, atol=0.0)


@pytest.mark.gpu
@_int8_gpu
def test_prepare_input_resolves_lazy_neg_view_2d_and_3d_gpu() -> None:
    from piper_kernels.ops import moe_ffn  # noqa: PLC0415

    torch.manual_seed(911)
    x = torch.randn(2, 64, device="cuda", dtype=torch.bfloat16)
    neg_view = torch._neg_view(x)
    assert neg_view.is_contiguous()
    assert neg_view.is_neg()

    w_2d = ConvRotInt8Tensor.from_hp(
        torch.randn(32, 64, device="cuda", dtype=torch.bfloat16), group_size=64
    )
    gu_dense = torch.randn(2, 128, 64, device="cuda", dtype=torch.bfloat16)
    dn_dense = torch.randn(2, 64, 64, device="cuda", dtype=torch.bfloat16)
    gu_int8 = ConvRotInt8Tensor.from_hp(gu_dense, group_size=64)
    dn_int8 = ConvRotInt8Tensor.from_hp(dn_dense, group_size=64)
    ids = torch.tensor([[0, 1], [1, 0]], device="cuda", dtype=torch.int64)
    wts = torch.tensor([[0.6, 0.4], [0.3, 0.7]], device="cuda", dtype=torch.bfloat16)

    with torch.inference_mode():
        for weight in (w_2d, gu_int8, gu_dense):
            p_view = prepare_input(neg_view, weight)
            p_ref = prepare_input(-x, weight)
            assert torch.equal(p_view.data, p_ref.data)
            if p_ref.scale is not None:
                assert p_view.scale is not None
                assert torch.equal(p_view.scale, p_ref.scale)

        # Verify end-to-end moe_ffn reuse with lazy negative view matches eager -x.
        p_moe = prepare_input(neg_view, gu_int8)
        out_view = moe_ffn(p_moe, gu_int8, dn_int8, ids, wts)
        out_ref = moe_ffn(-x, gu_int8, dn_int8, ids, wts)
        assert torch.equal(out_view, out_ref)

        @torch.compile(fullgraph=True, dynamic=True)
        def compiled_moe(inp: torch.Tensor) -> torch.Tensor:
            neg = torch._neg_view(inp)
            p = prepare_input(neg, gu_int8)
            return moe_ffn(p, gu_int8, dn_int8, ids, wts)

        assert torch.equal(compiled_moe(x), out_ref)


def test_can_fuse_grouped_in_row_sub_group_size_contracts() -> None:
    int8_triton = _load_int8_triton()
    # Supported sub-group-size shapes: group_size % group_dim == 0, row aligned, <= 4096 tile.
    for g, h, gs in (
        (32, 128, 256),
        (24, 128, 256),
        (16, 128, 256),
        (16, 64, 256),
        (64, 64, 256),
        (64, 32, 64),
        (16, 16, 256),
        (4, 2048, 256),
    ):
        assert int8_triton.can_fuse_grouped_in_row(g, h, gs), (g, h, gs)
    # Rejected: exceeds 4096 sub-group spill bound, straddles Hadamard group, or non-divisor.
    for g, h, gs in (
        (48, 128, 256),
        (64, 128, 256),
        (3, 128, 256),
        (32, 96, 256),
        (0, 128, 256),
        (32, 0, 256),
        (32, 128, 0),
    ):
        assert not int8_triton.can_fuse_grouped_in_row(g, h, gs), (g, h, gs)


@pytest.mark.gpu
@_int8_gpu
@pytest.mark.parametrize(
    ("g", "h", "gs", "broadcast_w", "flat_in", "gate_type"),
    [
        pytest.param(32, 128, 256, True, False, "silu", id="32x128-bcast-3d-silu"),
        pytest.param(32, 128, 256, False, True, "sigmoid", id="32x128-uniq-flat-sigmoid"),
        pytest.param(24, 128, 256, True, False, "silu", id="24x128-nonpow2-silu"),
        pytest.param(16, 64, 256, True, False, "silu", id="16x64-4heads-per-gs"),
    ],
)
def test_prepare_input_grouped_sub_group_size_fused_gpu(
    g: int,
    h: int,
    gs: int,
    broadcast_w: bool,
    flat_in: bool,
    gate_type: str,
) -> None:
    from piper_kernels.ops import rms_norm  # noqa: PLC0415

    device = torch.device("cuda", 0)
    torch.manual_seed(977 + g + h)
    int8_triton = _load_int8_triton()

    with torch.inference_mode():
        k = g * h
        w_q = ConvRotInt8Tensor.from_hp(
            torch.randn(32, k, device=device, dtype=torch.bfloat16) * 0.05, group_size=gs
        )
        x3 = torch.randn(3, g, h, device=device, dtype=torch.bfloat16)
        gate3 = torch.randn(3, g, h, device=device, dtype=torch.bfloat16)
        res3 = torch.randn(3, g, h, device=device, dtype=torch.bfloat16)
        nw = (
            torch.randn(1, h, device=device, dtype=torch.bfloat16).expand(g, h)
            if broadcast_w
            else torch.randn(g, h, device=device, dtype=torch.bfloat16)
        )
        res_ref = res3.clone()
        norm_ref = rms_norm(
            x3,
            nw,
            gate=gate3,
            gate_type=gate_type,  # type: ignore[arg-type]
            eps=1e-6,
            weight_offset=0.25,
            residual=res_ref,
        )
        p_ref = prepare_input(norm_ref.flatten(-2), w_q)

        x_in = x3.flatten(-2) if flat_in else x3
        g_in = gate3.flatten(-2) if flat_in else gate3
        res_in = res3.flatten(-2).clone() if flat_in else res3.clone()
        norm_out = torch.empty_like(x_in)

        launched: list[str] = []
        orig_run = int8_triton.convrot_int8_rms_norm_rotate_quantize_rows_kernel.run
        orig_rot = int8_triton.convrot_int8_rotate_quantize_rows_kernel.run

        def _track_fused(*args, **kwargs):
            launched.append("fused")
            return orig_run(*args, **kwargs)

        def _track_rot(*args, **kwargs):
            launched.append("unfused_rot")
            return orig_rot(*args, **kwargs)

        int8_triton.convrot_int8_rms_norm_rotate_quantize_rows_kernel.run = _track_fused  # type: ignore[method-assign]
        int8_triton.convrot_int8_rotate_quantize_rows_kernel.run = _track_rot  # type: ignore[method-assign]
        try:
            p_fused = prepare_input(
                x_in,
                w_q,
                residual=res_in,
                norm_weight=nw,
                norm_eps=1e-6,
                norm_weight_offset=0.25,
                norm_gate=g_in,
                norm_gate_type=gate_type,  # type: ignore[arg-type]
                norm_out=norm_out,
            )
        finally:
            int8_triton.convrot_int8_rms_norm_rotate_quantize_rows_kernel.run = orig_run  # type: ignore[method-assign]
            int8_triton.convrot_int8_rotate_quantize_rows_kernel.run = orig_rot  # type: ignore[method-assign]

        assert launched == ["fused"]
        assert p_fused.scale is not None
        assert p_ref.scale is not None
        assert int((p_fused.data.int() - p_ref.data.int()).abs().max().item()) <= 1
        torch.testing.assert_close(p_fused.scale, p_ref.scale, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(res_in.view_as(res_ref), res_ref, rtol=0.0, atol=0.0)
        torch.testing.assert_close(norm_out.view_as(norm_ref), norm_ref, rtol=1e-2, atol=1e-2)


@pytest.mark.gpu
@_int8_gpu
def test_prepare_input_grouped_sub_group_size_compile_and_cudagraph_gpu() -> None:
    device = torch.device("cuda", 0)
    torch.manual_seed(978)
    torch.compiler.reset()
    w_32 = ConvRotInt8Tensor.from_hp(
        torch.randn(64, 4096, device=device, dtype=torch.bfloat16) * 0.05, group_size=256
    )
    nw_bcast = torch.randn(1, 128, device=device, dtype=torch.bfloat16).expand(32, 128)

    def _prep(inp: torch.Tensor, gate: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        p = prepare_input(inp, w_32, norm_weight=nw_bcast, norm_eps=1e-6, norm_gate=gate)
        assert p.scale is not None
        return p.data, p.scale

    counter = CompileCounterWithBackend("inductor")
    compiled = torch.compile(_prep, backend=counter, fullgraph=True, dynamic=True)
    with torch.inference_mode():
        for m in (2, 5):
            xi = torch.randn(m, 32, 128, device=device, dtype=torch.bfloat16)
            gi = torch.randn(m, 32, 128, device=device, dtype=torch.bfloat16)
            qc, sc = compiled(xi, gi)
            qe, se = _prep(xi, gi)
            assert int((qc.int() - qe.int()).abs().max().item()) <= 1
            torch.testing.assert_close(sc, se, rtol=1e-4, atol=1e-4)
        assert counter.frame_count == 1

        gx = torch.randn(1, 32, 128, device=device, dtype=torch.bfloat16)
        gg = torch.randn(1, 32, 128, device=device, dtype=torch.bfloat16)
        _ = _prep(gx, gg)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            gq, gs = _prep(gx, gg)
        nx = torch.randn_like(gx)
        ng = torch.randn_like(gg)
        gx.copy_(nx)
        gg.copy_(ng)
        graph.replay()
        torch.cuda.synchronize()
        eq, es = _prep(nx, ng)
        assert torch.equal(gq, eq)
        torch.testing.assert_close(gs, es, rtol=0.0, atol=0.0)


@pytest.mark.gpu
@pytest.mark.skipif(not sm80_plus_available(), reason="requires NVIDIA SM80+ GPU")
def test_linear_projections_grouped_sub_group_size_trellis_two_launches_gpu() -> None:
    from torch.profiler import ProfilerActivity, profile  # noqa: PLC0415

    device = torch.device("cuda", 0)
    torch.manual_seed(979)

    with torch.inference_mode():
        # GDN out_proj decode shape: [1, 32, 128] -> [1, 2048] with broadcast per-head weight.
        w_trellis = ConvRotTrellisTensor.from_hp(
            torch.randn(2048, 4096, device=device, dtype=torch.bfloat16) * 0.02,
            block_size=256,
            group_size=256,
            code_bits=4,
        )
        y = torch.randn(1, 32, 128, device=device, dtype=torch.bfloat16)
        gate = torch.randn(1, 32, 128, device=device, dtype=torch.bfloat16)
        nw = torch.randn(1, 128, device=device, dtype=torch.bfloat16).expand(32, 128)

        ref_norm = rms_norm(y, nw, gate=gate, eps=1e-6).flatten(-2)
        ref_out = linear_projections(ref_norm, [w_trellis])[0]

        # Warm up compilation before profiling exact CUDA kernel launches.
        _ = linear_projections(y, [w_trellis], norm_weight=nw, norm_eps=1e-6, norm_gate=gate)[0]
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            fused_out = linear_projections(
                y, [w_trellis], norm_weight=nw, norm_eps=1e-6, norm_gate=gate
            )[0]
            torch.cuda.synchronize()

        cuda_kernels = [e.name for e in prof.events() if e.device_type.name == "CUDA"]
        assert cuda_kernels[:2] == [
            "convrot_int8_rms_norm_rotate_quantize_rows_kernel",
            "trellis_dp4a_w8a8_gemv_nvidia_kernel",
        ]
        assert cuda_kernels[2:] in ([], ["int8_splitk_reduce_kernel"])
        torch.testing.assert_close(fused_out, ref_out, rtol=5e-2, atol=5e-2)


@pytest.mark.gpu
@_int8_gpu
def test_rdna4_wave32_prepare_input_parity_and_cliff_dodge_gpu() -> None:
    """Verify RDNA4 wave32 ConvRot parity across group sizes, dtypes, M=256, and HIP Graph."""
    target = AcceleratorTarget.from_device(torch.device("cuda", 0))
    if not (target.is_amd_hip and target.is_supported):
        pytest.skip("requires AMD RDNA4 (gfx1200/gfx1201) GPU")

    device = torch.device("cuda", 0)
    torch.manual_seed(2026)

    with torch.inference_mode():
        for width, gs, dtype, rows in (
            (512, 16, torch.bfloat16, 9),
            (768, 64, torch.float16, 4),
            (2048, 256, torch.bfloat16, 256),
            (4096, 256, torch.float32, 2),
        ):
            w = ConvRotInt8Tensor.from_hp(
                torch.randn(64, width, device=device, dtype=dtype) * 0.05, group_size=gs
            )
            x = torch.randn(rows, width, device=device, dtype=dtype) * 0.5
            x[0].zero_()
            prep, launches = _record_triton_launches(lambda x=x, w=w: prepare_input(x, w))
            assert launches == ["convrot_int8_rotate_quantize_rows_kernel"], (width, launches)
            ref = _reference_fused_int8_prepared(x.float(), logical_dtype=dtype, group_size=gs)
            assert int((prep.data.int() - ref.data.int()).abs().max().item()) <= 1
            assert prep.scale is not None
            assert ref.scale is not None
            torch.testing.assert_close(prep.scale, ref.scale, rtol=1e-4, atol=1e-5)

        w2k = ConvRotInt8Tensor.from_hp(
            torch.randn(64, 2048, device=device, dtype=torch.bfloat16) * 0.05, group_size=256
        )
        nw = torch.randn(2048, device=device, dtype=torch.bfloat16)
        gx = torch.randn(1, 2048, device=device, dtype=torch.bfloat16) * 0.5
        gr_res = torch.randn_like(gx)
        _, fused_launches = _record_triton_launches(
            lambda: prepare_input(gx, w2k, residual=gr_res.clone(), norm_weight=nw)
        )
        assert fused_launches == ["convrot_int8_rms_norm_rotate_quantize_rows_kernel"], (
            fused_launches
        )
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            gp = prepare_input(gx, w2k, residual=gr_res, norm_weight=nw)
        nx = torch.randn_like(gx)
        nr = torch.randn_like(gr_res)
        nr_ref = nr.clone()
        gx.copy_(nx)
        gr_res.copy_(nr)
        graph.replay()
        torch.cuda.synchronize()
        ep = prepare_input(nx, w2k, residual=nr_ref, norm_weight=nw)
        assert torch.equal(gr_res, nr_ref)
        assert torch.equal(gp.data, ep.data)
        assert gp.scale is not None
        assert ep.scale is not None
        torch.testing.assert_close(gp.scale, ep.scale, rtol=0.0, atol=0.0)


@pytest.mark.gpu
@_int8_gpu
def test_nvidia_warp32_prepare_input_parity_gpu() -> None:
    """Verify NVIDIA warp32 ConvRot parity across plain, 3-chunk, and grouped-norm decode."""
    target = AcceleratorTarget.from_device(torch.device("cuda", 0))
    if not (target.is_nvidia_cuda and target.is_supported):
        pytest.skip("requires supported NVIDIA GPU")

    device = torch.device("cuda", 0)
    torch.manual_seed(2027)

    with torch.inference_mode():
        # Plain preparation across group sizes, dtypes, non-pow2 widths, and 3-chunk 5376.
        for width, gs, dtype, rows in (
            (512, 16, torch.bfloat16, 9),
            (768, 64, torch.float16, 4),
            (2048, 256, torch.bfloat16, 1),
            (4096, 256, torch.float32, 2),
            (5376, 256, torch.bfloat16, 3),
        ):
            w = ConvRotInt8Tensor.from_hp(
                torch.randn(64, width, device=device, dtype=dtype) * 0.05, group_size=gs
            )
            x = torch.randn(rows, width, device=device, dtype=dtype) * 0.5
            x[0].zero_()
            prep, launches = _record_triton_launches(lambda x=x, w=w: prepare_input(x, w))
            assert launches == ["convrot_int8_rotate_quantize_rows_kernel"], (width, launches)
            ref = _reference_fused_int8_prepared(x.float(), logical_dtype=dtype, group_size=gs)
            assert int((prep.data.int() - ref.data.int()).abs().max().item()) <= 1
            assert prep.scale is not None
            assert ref.scale is not None
            torch.testing.assert_close(prep.scale, ref.scale, rtol=1e-4, atol=1e-5)

        # Grouped GDN 32x128 norm+silu.
        w4k = ConvRotInt8Tensor.from_hp(
            torch.randn(64, 4096, device=device, dtype=torch.bfloat16) * 0.05, group_size=256
        )
        xg = torch.randn(1, 32, 128, device=device, dtype=torch.bfloat16) * 0.5
        nwg = torch.randn(32, 128, device=device, dtype=torch.bfloat16)
        gg = torch.randn_like(xg)
        prep_g, launches_g = _record_triton_launches(
            lambda: prepare_input(xg, w4k, norm_weight=nwg, norm_gate=gg, norm_gate_type="silu")
        )
        assert launches_g == ["convrot_int8_rms_norm_rotate_quantize_rows_kernel"], launches_g
        xg_f = xg.float()
        normed_g = (
            xg_f
            * torch.rsqrt(xg_f.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            * nwg.float()
            * torch.nn.functional.silu(gg.float())
        ).reshape(1, 4096)
        ref_g = _reference_fused_int8_prepared(
            normed_g, logical_dtype=torch.bfloat16, group_size=256
        )
        assert int((prep_g.data.int() - ref_g.data.int()).abs().max().item()) <= 1
        assert prep_g.scale is not None
        assert ref_g.scale is not None
        torch.testing.assert_close(prep_g.scale, ref_g.scale, rtol=1e-4, atol=1e-5)


@pytest.mark.gpu
@_int8_gpu
def test_nvidia_warp32_prepare_input_compile_and_graph_gpu() -> None:
    """Verify NVIDIA warp32 ConvRot under torch.compile(dynamic=True) and CUDA Graph replay."""
    target = AcceleratorTarget.from_device(torch.device("cuda", 0))
    if not (target.is_nvidia_cuda and target.is_supported):
        pytest.skip("requires supported NVIDIA GPU")

    device = torch.device("cuda", 0)
    torch.manual_seed(2028)

    with torch.inference_mode():
        w2k = ConvRotInt8Tensor.from_hp(
            torch.randn(64, 2048, device=device, dtype=torch.bfloat16) * 0.05, group_size=256
        )
        nw = torch.randn(2048, device=device, dtype=torch.bfloat16)

        def compiled_fused(
            inp: torch.Tensor, res: torch.Tensor, weight: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            out = prepare_input(inp, w2k, residual=res, norm_weight=weight)
            assert out.scale is not None
            return out.data, out.scale

        compiled_fn = torch.compile(compiled_fused, fullgraph=True, dynamic=True)
        for rows in (1, 9, 32):
            cx = torch.randn(rows, 2048, device=device, dtype=torch.bfloat16) * 0.5
            cr_c = torch.randn_like(cx)
            cr_e = cr_c.clone()
            cq, cs = compiled_fn(cx, cr_c, nw)
            ep = prepare_input(cx, w2k, residual=cr_e, norm_weight=nw)
            assert torch.equal(cr_c, cr_e)
            assert torch.equal(cq, ep.data)
            assert ep.scale is not None
            torch.testing.assert_close(cs, ep.scale, rtol=0.0, atol=0.0)

        gx = torch.randn(1, 2048, device=device, dtype=torch.bfloat16) * 0.5
        gr_res = torch.randn_like(gx)
        nout = torch.empty_like(gx)
        _, fused_launches = _record_triton_launches(
            lambda: prepare_input(
                gx, w2k, residual=gr_res.clone(), norm_weight=nw, norm_out=torch.empty_like(gx)
            )
        )
        assert fused_launches == ["convrot_int8_rms_norm_rotate_quantize_rows_kernel"], (
            fused_launches
        )
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            gp = prepare_input(gx, w2k, residual=gr_res, norm_weight=nw, norm_out=nout)
        nx = torch.randn_like(gx)
        nr = torch.randn_like(gr_res)
        nr_ref = nr.clone()
        nout_ref = torch.empty_like(gx)
        gx.copy_(nx)
        gr_res.copy_(nr)
        graph.replay()
        torch.cuda.synchronize()
        ep = prepare_input(nx, w2k, residual=nr_ref, norm_weight=nw, norm_out=nout_ref)
        assert torch.equal(gr_res, nr_ref)
        assert torch.equal(nout, nout_ref)
        assert torch.equal(gp.data, ep.data)
        assert gp.scale is not None
        assert ep.scale is not None
        torch.testing.assert_close(gp.scale, ep.scale, rtol=0.0, atol=0.0)
