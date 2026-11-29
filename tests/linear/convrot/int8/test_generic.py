"""Generic INT8 math works without tuned accelerator policies or exact cross-device rounding."""

import pytest
import torch
import triton
from _accelerators import (
    ensure_convrot_int8_linear_ops,
    forbid_device_probes,
    forbid_triton_driver,
    mock_cuda_target,
    mock_rocm_target,
    mock_triton_driver,
)
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx
from torch.nn import functional as F  # noqa: N812

from piper_kernels.linear.convrot.int8 import reference
from piper_kernels.weights.convrot import triton as rotation_triton
from piper_kernels.weights.convrot.int8 import ConvRotInt8Tensor
from piper_kernels.weights.convrot.int8 import triton as int8_weight_triton

_DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=[
            pytest.mark.gpu,
            pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU"),
        ],
    ),
]


def _rotate_groups(tensor: torch.Tensor, group_size: int) -> torch.Tensor:
    compute = tensor.float() if tensor.dtype in (torch.float16, torch.bfloat16) else tensor
    rotated = compute.reshape(-1, tensor.shape[-1] // group_size, group_size)
    stride = 1
    while stride < group_size:
        stage = rotated.reshape(*rotated.shape[:-1], group_size // (4 * stride), 4, stride)
        first, second, third, fourth = (stage * 0.5).unbind(-2)
        p = first + second
        q = first - second
        r = third + fourth
        s = third - fourth
        rotated = torch.stack((p + s, p - s, q + r, r - q), dim=-2).reshape(rotated.shape)
        stride *= 4
    return rotated.to(dtype=tensor.dtype).reshape(tensor.shape)


def _apply_activation(value: torch.Tensor, activation: str | None) -> torch.Tensor:
    if activation is None:
        return value
    if activation == "gelu_tanh":
        return F.gelu(value.float(), approximate="tanh").to(value.dtype)
    if activation == "swiglu":
        first, gate = value.float().chunk(2, dim=-1)
        return (first * F.silu(gate)).to(value.dtype)
    raise AssertionError(f"unexpected activation {activation}")


def test_generic_update_selection_does_not_query_architecture(monkeypatch: pytest.MonkeyPatch):
    ensure_convrot_int8_linear_ops()
    forbid_device_probes(monkeypatch, "architecture queried")

    cpu_qdata, cpu_scale = torch.ops.piper_kernels.convrot_int8_prepare_input(
        torch.randn(2, 256), 256
    )
    assert cpu_qdata.shape == (2, 256)
    assert cpu_scale.shape == (2,)

    cpu_weight = ConvRotInt8Tensor.from_hp(torch.randn(2, 256), group_size=256)
    cpu_weight.add_(torch.ones(2, 256))

    with forbid_triton_driver("fake/generic selection touched Triton"), FakeTensorMode():
        fake_qdata, fake_scale = torch.ops.piper_kernels.convrot_int8_prepare_input(
            torch.empty(2, 256, device="cuda:0", dtype=torch.bfloat16), 256
        )
        assert fake_qdata.shape == (2, 256)
        assert fake_scale.shape == (2,)

        qdata = torch.empty(2, 256, device="cuda:0", dtype=torch.int8)
        scale = torch.empty(2, 1, device="cuda:0")
        weight = ConvRotInt8Tensor.from_quantized(
            qdata,
            scale,
            group_size=256,
            logical_dtype=torch.bfloat16,
        )
        weight.add_(torch.empty(2, 256, device="cuda:0", dtype=torch.bfloat16))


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
    weight = ConvRotInt8Tensor.from_hp(value, group_size=256)
    weight.add_(value)
    weight.addmm_(torch.eye(3, device="cuda", dtype=value.dtype), value)

    assert "rotate_groups_kernel" in launched
    assert "quantize_rows_kernel" in launched
    assert "requantize_update_rows_kernel" in launched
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
    ensure_convrot_int8_linear_ops()
    torch.manual_seed(975)
    width = 3 * group_size
    raw_width = width * (2 if activation == "swiglu" else 1)
    value = torch.randn(2, 3, raw_width * 2, device=device, dtype=dtype)[..., ::2]
    input_scale = torch.tensor(0.025, device=device) if static else None

    actual = torch.ops.piper_kernels.convrot_int8_prepare_input(
        value, group_size, activation, input_scale
    )
    expected = reference.prepare_input(
        _apply_activation(value, activation), group_size, input_scale
    )
    assert (actual[0].short() - expected[0].short()).abs().max().item() <= 1
    torch.testing.assert_close(
        actual[1], expected[1], rtol=max(2 * torch.finfo(dtype).eps, 1e-6), atol=1e-7
    )

    if device == "cuda":
        activated = _apply_activation(value, activation).reshape(-1, width).contiguous()
        rotated = torch.empty_like(activated)
        rotation_triton.rotate_input(activated, rotated, group_size, num_warps=4)
        q_storage = torch.full((6 * width + 7,), 99, device=device, dtype=torch.int8)
        s_storage = torch.full((6 + 7,), -99.0, device=device)
        q_view = q_storage[3:-4].reshape(6, width)
        s_view = s_storage[3:-4]
        int8_weight_triton.quantize_input(
            rotated,
            q_view,
            s_view,
            input_scale=input_scale,
            num_warps=4,
        )
        assert (q_storage[:3] == 99).all()
        assert (q_storage[-4:] == 99).all()
        assert (s_storage[:3] == -99).all()
        assert (s_storage[-4:] == -99).all()


@pytest.mark.parametrize("device", _DEVICES)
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


def test_generic_preparation_custom_op_compiles_without_tuned_backend(monkeypatch):
    ensure_convrot_int8_linear_ops()
    cpu_value = torch.randn(3, 768)
    expected = torch.ops.piper_kernels.convrot_int8_prepare_input(cpu_value, 256)
    actual = torch.compile(torch.ops.piper_kernels.convrot_int8_prepare_input, fullgraph=True)(
        cpu_value, 256
    )
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)

    for backend, arch in (("cuda", 70), ("hip", "gfx1036")):
        torch._dynamo.reset()
        if backend == "cuda":
            mock_cuda_target(monkeypatch, (7, 0))
        else:
            mock_rocm_target(monkeypatch, arch)
        mock_triton_driver(monkeypatch, backend=backend, arch=arch)
        with FakeTensorMode():
            fake_value = torch.empty(3, 768, device="cuda:0")
            traced = make_fx(lambda x: torch.ops.piper_kernels.convrot_int8_prepare_input(x, 256))(
                fake_value
            )
            assert torch.ops.piper_kernels.convrot_int8_prepare_input.default in {
                node.target for node in traced.graph.nodes
            }
            compiled_qdata, compiled_scale = torch.compile(
                lambda x: torch.ops.piper_kernels.convrot_int8_prepare_input(x, 256),
                backend="aot_eager",
                fullgraph=True,
            )(fake_value)
            assert compiled_qdata.shape == (3, 768)
            assert compiled_qdata.dtype is torch.int8
            assert compiled_scale.shape == (3,)
            assert compiled_scale.dtype is torch.float32


@pytest.mark.parametrize("device", _DEVICES)
def test_wide_generic_preparation_uses_bounded_fallback(monkeypatch, device):
    ensure_convrot_int8_linear_ops()
    value = torch.randn(2, 32768, device=device, dtype=torch.bfloat16)
    if device == "cuda":
        if torch.version.hip is not None:
            mock_rocm_target(monkeypatch, "gfx1036")
        else:
            mock_cuda_target(monkeypatch, (7, 0))
    with forbid_triton_driver("wide generic preparation touched Triton"):
        actual = torch.ops.piper_kernels.convrot_int8_prepare_input(value, 256)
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
    assert "rotate_groups_kernel" in launched
    assert "quantize_rows_kernel" in launched
    assert (actual[0].short() - expected[0].short()).abs().max().item() <= 1
    torch.testing.assert_close(actual[1], expected[1], rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("shape", [(0, 256), (2, 0)])
@pytest.mark.parametrize("static", [False, True])
def test_empty_preparation_does_not_launch(monkeypatch, shape, static):
    ensure_convrot_int8_linear_ops()
    input_scale = torch.tensor(0.02) if static else None
    qdata, scale = torch.ops.piper_kernels.convrot_int8_prepare_input(
        torch.empty(shape), 256, None, input_scale
    )
    assert qdata.shape == shape
    assert scale.shape == shape[:-1]
    assert (scale == (0.02 if static else 1e-30)).all()

    forbid_device_probes(monkeypatch, "empty GPU preparation queried hardware")
    with forbid_triton_driver("empty GPU preparation touched Triton"), FakeTensorMode():
        cuda_scale = torch.empty((), device="cuda:0") if static else None
        cuda_qdata, cuda_row_scale = torch.ops.piper_kernels.convrot_int8_prepare_input(
            torch.empty(shape, device="cuda:0"), 256, None, cuda_scale
        )
        assert cuda_qdata.shape == shape
        assert cuda_row_scale.shape == shape[:-1]


def test_generic_preparation_rejects_invalid_group_size():
    ensure_convrot_int8_linear_ops()
    with pytest.raises(ValueError, match="divisible"):
        torch.ops.piper_kernels.convrot_int8_prepare_input(torch.ones(2, 24), 16)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("magnitude", [0.0, 1e-6, 1e-31])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_generic_preparation_zero_and_tiny_scales(device, magnitude, dtype):
    ensure_convrot_int8_linear_ops()
    value = torch.zeros(2, 256, device=device, dtype=dtype)
    value[:, 0] = magnitude
    qdata, scale = torch.ops.piper_kernels.convrot_int8_prepare_input(value, 256)
    rotated = _rotate_groups(value.float(), 256)
    expected_scale = (rotated.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-30)
    expected_qdata = (rotated / expected_scale).round().clamp(-128, 127).to(torch.int8)
    expected_scale = expected_scale.squeeze(-1)
    assert torch.equal(qdata, expected_qdata)
    torch.testing.assert_close(scale, expected_scale, rtol=1e-6, atol=0)
    assert scale.isfinite().all()
