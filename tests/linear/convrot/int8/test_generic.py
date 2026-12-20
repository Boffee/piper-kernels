"""Shared INT8 preparation, static-input scaling, and weight-update contracts."""

import pytest
import torch
from _accelerators import (
    convrot_int8_w8a8_available,
    ensure_convrot_int8_linear_ops,
    forbid_device_probes,
    forbid_triton_driver,
    mock_cuda_target,
    mock_rocm_target,
)
from _oracles import apply_activation, dynamic_quantize_rows, rotate_groups
from _triton_inspection import capture_triton_launches
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils._python_dispatch import TorchDispatchMode

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops import Activation
from piper_kernels.ops._linear.convrot.int8 import (
    dispatch,
    ops,
    reference,
)
from piper_kernels.weights import ConvRotInt8Tensor

_DEVICES = [
    pytest.param(
        "cuda",
        marks=[
            pytest.mark.gpu,
            pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU"),
        ],
    ),
]
_STORAGE_DEVICES = ["cpu", *_DEVICES]
_LINEAR_DEVICES = [
    pytest.param(
        "cuda",
        marks=[
            pytest.mark.gpu,
            pytest.mark.skipif(
                not convrot_int8_w8a8_available(), reason="requires INT8 linear backend"
            ),
        ],
    ),
]


@pytest.mark.parametrize("device", ["cuda", "cpu", "xpu", "mps"])
def test_generic_update_selection_does_not_query_architecture(monkeypatch, device):
    forbid_device_probes(monkeypatch, "architecture queried")
    add_op = torch.ops.piper_kernels.convrot_int8_add_.default
    addmm_op = torch.ops.piper_kernels.convrot_int8_addmm_.default

    class RecordUpdateOps(TorchDispatchMode):
        def __init__(self) -> None:
            self.dispatched: list[object] = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func in (add_op, addmm_op):
                self.dispatched.append(func)
            return func(*args, **(kwargs or {}))

    with FakeTensorMode():
        for width in (256, 16640) if device == "cuda" else (256,):
            weight = ConvRotInt8Tensor.from_quantized(
                torch.empty(2, width, dtype=torch.int8, device=device),
                torch.ones(2, 1, dtype=torch.float32, device=device),
                group_size=64,
                logical_dtype=torch.bfloat16,
            )
            update = torch.empty(2, width, dtype=torch.bfloat16, device=device)
            mat1 = torch.empty(2, 4, dtype=torch.bfloat16, device=device)
            mat2 = torch.empty(4, width, dtype=torch.bfloat16, device=device)
            if device == "cuda":
                with RecordUpdateOps() as recorder:
                    weight.add_(update)
                    weight.addmm_(mat1, mat2)
                expected = [add_op, addmm_op] if width <= 16384 else []
                assert recorder.dispatched == expected
            else:
                with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
                    weight.add_(update)
                with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
                    weight.addmm_(mat1, mat2)


@pytest.mark.gpu
@pytest.mark.skipif(
    torch.version.hip is None or not torch.cuda.is_available(), reason="requires ROCm GPU"
)
def test_rocm_unvalidated_arch_rejects_preparation_and_keeps_weight_updates(
    monkeypatch: pytest.MonkeyPatch,
):
    ensure_convrot_int8_linear_ops()
    mock_rocm_target(monkeypatch, "gfx1036")

    value = torch.randn(3, 256, device="cuda", dtype=torch.bfloat16)
    with (
        capture_triton_launches() as launched,
        pytest.raises(ValueError, match="optimized linear is unavailable"),
    ):
        torch.ops.piper_kernels.convrot_int8_prepare_input(value, 256)
    assert launched == []

    weight = ConvRotInt8Tensor.from_hp(value, group_size=256)
    with capture_triton_launches() as launched:
        weight.add_(value)
    assert "convrot_int8_requantize_update_rows_kernel" in launched

    with capture_triton_launches() as launched:
        weight.addmm_(torch.eye(3, device="cuda", dtype=value.dtype), value)
    assert any(
        name
        in ("convrot_int8_merge_lora_tiles_kernel", "convrot_int8_requantize_update_rows_kernel")
        for name in launched
    )


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    ("dtype", "group_size", "activation", "static"),
    [
        (torch.float16, 16, None, False),
        (torch.bfloat16, 64, None, True),
        (torch.float32, 256, None, False),
        (torch.float16, 64, "gelu_tanh", False),
        (torch.bfloat16, 256, "gelu_tanh", True),
        (torch.float32, 16, "gelu_tanh", False),
        (torch.float16, 256, "swiglu", True),
        (torch.bfloat16, 16, "swiglu", False),
        (torch.float32, 64, "swiglu", True),
        (torch.bfloat16, 256, None, False),
    ],
)
def test_preparation_matches_math_and_preserves_output_storage(
    device: str,
    dtype: torch.dtype,
    group_size: int,
    activation: str | None,
    static: bool,
):
    torch.manual_seed(975)
    width = 3 * group_size
    raw_width = width * (2 if activation == "swiglu" else 1)
    value = torch.randn(2, 3, raw_width * 2, device=device, dtype=dtype)[..., ::2]
    q_storage = torch.full((6 * width + 7,), 99, device=device, dtype=torch.int8)
    s_storage = torch.full((6 + 7,), -99.0, device=device)
    output = (q_storage[3:-4].reshape(2, 3, width), s_storage[3:-4].reshape(2, 3))
    input_scale = torch.tensor(0.025, device=device) if static else None
    backend = dispatch.require_linear_backend(value)
    act = (
        None
        if activation is None
        else (Activation.swiglu() if activation == "swiglu" else Activation.gelu_tanh())
    )
    actual = backend.prepare_input(
        value, group_size, activation=act, input_scale=input_scale, out=output
    )
    expected = reference.prepare_input(apply_activation(value, activation), group_size, input_scale)
    assert actual is output
    assert (actual[0].short() - expected[0].short()).abs().max().item() <= 1
    torch.testing.assert_close(
        actual[1], expected[1], rtol=max(2 * torch.finfo(dtype).eps, 1e-6), atol=1e-7
    )
    assert (q_storage[:3] == 99).all()
    assert (q_storage[-4:] == 99).all()
    assert (s_storage[:3] == -99).all()
    assert (s_storage[-4:] == -99).all()


@pytest.mark.parametrize("device", _STORAGE_DEVICES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("group_size", [16, 64, 256])
def test_generic_quantize_dequantize_roundtrip(device, dtype, group_size):
    torch.manual_seed(678)
    value = torch.randn(13, 3 * group_size, device=device, dtype=dtype)
    quantized = ConvRotInt8Tensor.from_hp(value, group_size=group_size)
    actual = quantized.dequantize(torch.float32)
    relative_rms = (
        actual - value.float()
    ).square().mean().sqrt() / value.float().square().mean().sqrt()
    assert relative_rms.item() < 0.03
    assert actual.isfinite().all()


@pytest.mark.parametrize("device", _DEVICES)
def test_preparation_custom_op_rejects_unvalidated_target_and_compiles_on_supported_gpu(
    monkeypatch, device
):
    value = torch.randn(3, 768, device=device)
    expected = ops.prepare_input(value, 256)
    actual = torch.compile(ops.prepare_input, fullgraph=True)(value, 256)
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)

    if torch.version.hip is not None:
        mock_rocm_target(monkeypatch, "gfx1036")
    else:
        mock_cuda_target(monkeypatch, (7, 0))
    with pytest.raises(ValueError, match="optimized linear is unavailable"):
        ops.prepare_input(value, 256)


@pytest.mark.gpu
@pytest.mark.skipif(
    torch.version.hip is not None or not torch.cuda.is_available(),
    reason="requires NVIDIA CUDA GPU",
)
def test_wide_nvidia_preparation_uses_split_triton_fallback():
    ensure_convrot_int8_linear_ops()
    value = torch.randn(2, 65536, device="cuda", dtype=torch.bfloat16)
    with capture_triton_launches() as launched:
        actual = torch.ops.piper_kernels.convrot_int8_prepare_input(value, 256)
    expected = reference.prepare_input(value, 256)
    assert "convrot_int8_rotate_quantize_rows_kernel" not in launched
    assert "convrot_int8_rotate_quantize_split_k_kernel" in launched
    assert "convrot_int8_quantize_split_k_rows_kernel" in launched
    assert (actual[0].short() - expected[0].short()).abs().max().item() <= 1
    torch.testing.assert_close(actual[1], expected[1], rtol=1e-5, atol=1e-7)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
@pytest.mark.parametrize("shape", [(0, 256), (2, 0)])
@pytest.mark.parametrize("static", [False, True])
def test_empty_preparation_does_not_launch(shape, static):
    input_scale = torch.tensor(0.02, device="cuda") if static else None
    empty = torch.empty(shape, device="cuda")
    with capture_triton_launches() as launched:
        qdata, scale = dispatch.require_linear_backend(empty).prepare_input(
            empty, 256, input_scale=input_scale
        )
    assert launched == []
    assert qdata.shape == shape
    assert scale.shape == shape[:-1]
    assert (scale == (0.02 if static else 1e-30)).all()


def test_empty_preparation_does_not_probe_device(monkeypatch):
    out = (torch.empty(0, 64, dtype=torch.int8), torch.empty(0))
    backend = dispatch._get_nvidia_backend()
    target = AcceleratorTarget("cuda", "sm120")
    forbid_device_probes(monkeypatch, "empty GPU preparation queried hardware")
    with forbid_triton_driver("empty GPU preparation touched Triton"):
        assert backend.prepare_input(torch.empty(0, 64), 16, out=out, target=target) is out
        zero_w_out = (torch.empty(2, 0, dtype=torch.int8), torch.empty(2))
        assert (
            backend.prepare_input(torch.empty(2, 0), 16, out=zero_w_out, target=target)
            is zero_w_out
        )
        assert (zero_w_out[1] == 1e-30).all()


def test_preparation_rejects_cpu():
    ensure_convrot_int8_linear_ops()
    with pytest.raises(ValueError, match="optimized linear is unavailable"):
        torch.ops.piper_kernels.convrot_int8_prepare_input(torch.ones(2, 32), 16)


def test_preparation_rejects_incompatible_outputs():
    backend = dispatch._get_nvidia_backend()
    target = AcceleratorTarget("cuda", "sm120")
    value = torch.ones(2, 32)
    output = (torch.empty(2, 64, dtype=torch.int8)[:, ::2], torch.empty(2))
    with pytest.raises(ValueError, match="must be contiguous"):
        backend.prepare_input(value, 16, out=output, target=target)


def test_preparation_rejects_invalid_group_size():
    ensure_convrot_int8_linear_ops()
    with pytest.raises(ValueError, match="divisible"):
        torch.ops.piper_kernels.convrot_int8_prepare_input(torch.ones(2, 24), 16)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("magnitude", [0.0, 1e-6, 1e-31])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_preparation_zero_and_tiny_scales(device, magnitude, dtype):
    ensure_convrot_int8_linear_ops()
    value = torch.zeros(2, 256, device=device, dtype=dtype)
    value[:, 0] = magnitude
    qdata, scale = torch.ops.piper_kernels.convrot_int8_prepare_input(value, 256)
    rotated = rotate_groups(value.float(), 256)
    expected_qdata, expected_scale = dynamic_quantize_rows(rotated)
    expected_scale = expected_scale.squeeze(-1)
    assert torch.equal(qdata, expected_qdata)
    torch.testing.assert_close(scale, expected_scale, rtol=1e-6, atol=0)
    assert scale.isfinite().all()


def _static_reference(value, weight, bias=None):
    # FP64 rotation is independent of the fused preparation's accumulation order.
    rotated = rotate_groups(value.double(), weight.group_size)
    qdata = (rotated / weight.act_per_tensor_scale.double()).round().clamp(-128, 127)
    accumulated = qdata @ weight.qdata.double().T
    result = accumulated * weight.act_per_tensor_scale.double() * weight.scale.double().T
    if bias is not None:
        result = result + bias.double()
    return result.to(value.dtype)


@pytest.mark.parametrize("device", _LINEAR_DEVICES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("width", [512, 5376, 65536])
def test_static_linear_uses_calibrated_scale_and_observes_mutation(device, dtype, width):
    torch.manual_seed(1027)
    input_scale = torch.tensor(0.00390625, device=device)
    weight = ConvRotInt8Tensor.from_quantized(
        torch.randint(-8, 9, (11, width), device=device, dtype=torch.int8),
        torch.full((11, 1), 0.0625, device=device),
        group_size=64,
        logical_dtype=dtype,
        act_per_tensor_scale=input_scale,
    )
    # These inputs rotate exactly even in the split path's BF16 workspace, isolating
    # clipping and static-scale propagation from intermediate rounding differences.
    value = torch.randint(-4, 5, (2, 3, width), device=device).to(dtype) / 8
    value[0, 0].zero_()
    bias = torch.arange(11, device=device, dtype=torch.float32) / 4
    original = None
    for scale in (0.00390625, 0.03125):
        input_scale.fill_(scale)
        expected = _static_reference(value, weight, bias)
        actual = torch.nn.functional.linear(value, weight, bias)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(actual[0, 0], bias.to(dtype), rtol=0, atol=0)
        if original is None:
            original = actual
        else:
            assert not torch.equal(actual, original)


@pytest.mark.parametrize("device", _LINEAR_DEVICES)
def test_compiled_weight_observes_static_scale_mutation(device):
    torch.manual_seed(1028)
    input_scale = torch.tensor(0.03125, device=device)
    weight = ConvRotInt8Tensor.from_hp(
        torch.randn(96, 512, device=device, dtype=torch.bfloat16),
        group_size=64,
        act_per_tensor_scale=input_scale,
    )
    value = torch.randn(7, 512, device=device, dtype=weight.dtype) * 4
    compiled = torch.compile(torch.nn.functional.linear, fullgraph=True)
    with torch.inference_mode():
        first = compiled(value, weight)
        torch.testing.assert_close(first, torch.nn.functional.linear(value, weight), rtol=0, atol=0)
        input_scale.fill_(0.125)
        second = compiled(value, weight)
        torch.testing.assert_close(
            second, torch.nn.functional.linear(value, weight), rtol=0, atol=0
        )
        assert not torch.equal(first, second)


@pytest.mark.parametrize("scale", [torch.ones(1), torch.ones((), dtype=torch.float16)])
def test_linear_validates_replaced_scale_storage(scale):
    weight = ConvRotInt8Tensor.from_hp(torch.ones(2, 64), group_size=64)
    weight.act_per_tensor_scale = scale
    with pytest.raises(ValueError, match="FP32 scalar"):
        torch.nn.functional.linear(torch.ones(1, 64), weight)


@pytest.mark.parametrize("device", _LINEAR_DEVICES)
def test_static_preparation_does_not_alias_checkpoint_scale(device):
    ensure_convrot_int8_linear_ops()
    input_scale = torch.tensor(0.03125, device=device)
    _, row_scales = torch.ops.piper_kernels.convrot_int8_prepare_input(
        torch.zeros(2, 64, device=device), 64, None, input_scale
    )
    assert row_scales.untyped_storage().data_ptr() != input_scale.untyped_storage().data_ptr()
    torch.testing.assert_close(row_scales, input_scale.expand(2), rtol=0, atol=0)
    row_scales.zero_()
    assert input_scale.item() == 0.03125
