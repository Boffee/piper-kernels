"""Generic INT8 math works without tuned accelerator policies or exact cross-device rounding."""

from types import SimpleNamespace

import pytest
import torch
import triton
from _accelerators import (
    ensure_convrot_int8_linear_ops,
    forbid_device_probes,
    forbid_triton_driver,
    mock_cuda_target,
    mock_rocm_target,
)
from _oracles import apply_activation, rotate_groups

from piper_kernels.ops._linear.convrot.int8 import (
    _backend,
    _generic,
    _ops,
    reference,
)
from piper_kernels.ops._linear.convrot.int8._generic import triton as generic_triton
from piper_kernels.weights import ConvRotInt8Tensor
from piper_kernels.weights._convrot.int8 import _quantization as int8_quantization
from piper_kernels.weights._convrot.int8 import _update as int8_updates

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


@pytest.mark.parametrize("device", ["cuda", "xpu", "mps", "privateuseone"])
def test_generic_update_selection_does_not_query_architecture(monkeypatch, device):
    value = SimpleNamespace(device=torch.device(device), shape=(2, 256), numel=lambda: 512)
    forbid_device_probes(monkeypatch, "architecture queried")
    assert int8_updates._use_triton(value)
    if device != "cuda":
        assert _backend.select_preparation_backend(value) is _generic


def test_generic_package_exports_preparation():
    assert _generic.__all__ == ["prepare_input"]


@pytest.mark.gpu
@pytest.mark.skipif(
    torch.version.hip is None or not torch.cuda.is_available(), reason="requires ROCm GPU"
)
def test_rocm_uses_shared_triton_without_a_tuned_backend(monkeypatch: pytest.MonkeyPatch):
    ensure_convrot_int8_linear_ops()
    mock_rocm_target(monkeypatch, "gfx1036")
    launched: list[str] = []
    monkeypatch.setattr(
        triton.knobs.runtime,
        "launch_enter_hook",
        lambda metadata: launched.append(metadata.get()["name"]),
    )

    value = torch.randn(3, 256, device="cuda", dtype=torch.bfloat16)
    torch.ops.piper_kernels.convrot_int8_prepare_input(value, 256)
    assert "rotate_groups_kernel" in launched
    assert "quantize_rows_kernel" in launched

    launched.clear()
    weight = ConvRotInt8Tensor.from_hp(value, group_size=256)
    launched.clear()
    weight.add_(value)
    assert "requantize_update_rows_kernel" in launched

    launched.clear()
    weight.addmm_(torch.eye(3, device="cuda", dtype=value.dtype), value)
    assert any(
        name in ("merge_lora_tiles_kernel", "requantize_update_rows_kernel") for name in launched
    )


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("group_size", [16, 64, 256])
@pytest.mark.parametrize("activation", [None, "gelu_tanh", "swiglu"])
@pytest.mark.parametrize("static", [False, True])
def test_generic_preparation_matches_math_and_preserves_output_storage(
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
    actual = _generic.prepare_input(value, group_size, activation, input_scale, out=output)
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
def test_generic_preparation_custom_op_compiles_without_tuned_backend(monkeypatch, device):
    if torch.version.hip is not None:
        mock_rocm_target(monkeypatch, "gfx1036")
    else:
        mock_cuda_target(monkeypatch, (7, 0))
    launched: list[str] = []
    monkeypatch.setattr(
        triton.knobs.runtime,
        "launch_enter_hook",
        lambda metadata: launched.append(metadata.get()["name"]),
    )
    value = torch.randn(3, 768, device=device)
    expected = _ops.prepare_input(value, 256)
    assert "rotate_quantize_rows_kernel" not in launched
    assert "rotate_groups_kernel" in launched
    assert "quantize_rows_kernel" in launched
    actual = torch.compile(_ops.prepare_input, fullgraph=True)(value, 256)
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.parametrize("device", _DEVICES)
def test_wide_generic_preparation_uses_bounded_fallback(monkeypatch, device):
    launched: list[str] = []
    monkeypatch.setattr(
        triton.knobs.runtime,
        "launch_enter_hook",
        lambda metadata: launched.append(metadata.get()["name"]),
    )
    value = torch.randn(2, 32768, device=device, dtype=torch.bfloat16)
    actual = _generic.prepare_input(value, 256)
    assert "quantize_rows_kernel" not in launched
    expected = reference.prepare_input(value, 256)
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.gpu
@pytest.mark.skipif(
    torch.version.hip is not None or not torch.cuda.is_available(),
    reason="requires NVIDIA CUDA GPU",
)
def test_wide_nvidia_preparation_uses_split_triton_fallback(monkeypatch):
    ensure_convrot_int8_linear_ops()
    launched: list[str] = []
    monkeypatch.setattr(
        triton.knobs.runtime,
        "launch_enter_hook",
        lambda metadata: launched.append(metadata.get()["name"]),
    )
    value = torch.randn(2, 65536, device="cuda", dtype=torch.bfloat16)
    actual = torch.ops.piper_kernels.convrot_int8_prepare_input(value, 256)
    expected = reference.prepare_input(value, 256)
    assert "rotate_quantize_rows_kernel" not in launched
    assert "rotate_quantize_split_k_kernel" in launched
    assert "quantize_split_k_rows_kernel" in launched
    assert (actual[0].short() - expected[0].short()).abs().max().item() <= 1
    torch.testing.assert_close(actual[1], expected[1], rtol=1e-5, atol=1e-7)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
@pytest.mark.parametrize("shape", [(0, 256), (2, 0)])
@pytest.mark.parametrize("static", [False, True])
def test_empty_preparation_does_not_launch(monkeypatch, shape, static):
    input_scale = torch.tensor(0.02, device="cuda") if static else None
    qdata, scale = _generic.prepare_input(
        torch.empty(shape, device="cuda"), 256, input_scale=input_scale
    )
    assert qdata.shape == shape
    assert scale.shape == shape[:-1]
    assert (scale == (0.02 if static else 1e-30)).all()


def test_empty_triton_preparation_does_not_probe_device(monkeypatch):
    out = (torch.empty(0, 64, dtype=torch.int8), torch.empty(0))
    forbid_device_probes(monkeypatch, "empty GPU preparation queried hardware")
    with forbid_triton_driver("empty GPU preparation touched Triton"):
        assert generic_triton.prepare_input(torch.empty(0, 64), 16, out=out) is out


def test_generic_preparation_rejects_cpu():
    with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
        _generic.prepare_input(torch.ones(2, 32), 16)


def test_generic_preparation_rejects_incompatible_outputs():
    value = torch.ones(2, 32)
    output = (torch.empty(2, 64, dtype=torch.int8)[:, ::2], torch.empty(2))
    with pytest.raises(ValueError, match="output storage is incompatible"):
        _generic.prepare_input(value, 16, out=output)


def test_generic_preparation_rejects_invalid_group_size():
    ensure_convrot_int8_linear_ops()
    with pytest.raises(ValueError, match="divisible"):
        torch.ops.piper_kernels.convrot_int8_prepare_input(torch.ones(2, 24), 16)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("magnitude", [0.0, 1e-6, 1e-31])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_generic_preparation_zero_and_tiny_scales(device, magnitude, dtype):
    value = torch.zeros(2, 256, device=device, dtype=dtype)
    value[:, 0] = magnitude
    qdata, scale = _generic.prepare_input(value, 256)
    rotated = rotate_groups(value.float(), 256)
    expected_qdata, expected_scale = int8_quantization.dynamic_quantize_rows(rotated)
    expected_scale = expected_scale.squeeze(-1)
    assert torch.equal(qdata, expected_qdata)
    torch.testing.assert_close(scale, expected_scale, rtol=1e-6, atol=0)
    assert scale.isfinite().all()
