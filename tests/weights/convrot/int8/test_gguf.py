"""Tests for direct GgufTensor-to-ConvRotInt8Tensor transcoding."""

from unittest.mock import Mock

import pytest
import torch
import triton
from _accelerators import mock_triton_driver
from gguf_format._fixtures import finite_packed, reference_case
from torch._subclasses.fake_tensor import FakeTensorMode

from piper_kernels.weights import ConvRotInt8Tensor, GgufTensor
from piper_kernels.weights._convrot.int8 import triton as int8_weight_triton
from piper_kernels.weights.gguf import GGUFQuantizationType

_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm")


def _as_gguf(
    packed: torch.Tensor,
    *,
    quant_type: GGUFQuantizationType,
    logical_dtype: torch.dtype = torch.bfloat16,
) -> GgufTensor:
    raw = packed.contiguous().view(torch.uint8) if packed.dtype is not torch.uint8 else packed
    return GgufTensor.from_quantized(raw, quant_type=quant_type, logical_dtype=logical_dtype)


def _transcode_gguf(
    packed: torch.Tensor,
    *,
    quant_type: GGUFQuantizationType,
    group_size: int | None = None,
    logical_dtype: torch.dtype = torch.bfloat16,
) -> ConvRotInt8Tensor:
    gguf = _as_gguf(packed, quant_type=quant_type, logical_dtype=logical_dtype)
    if group_size is None:
        target = gguf.empty_active(ConvRotInt8Tensor, device=gguf.device)
        assert isinstance(target, ConvRotInt8Tensor)
    else:
        target = ConvRotInt8Tensor(
            torch.empty(gguf.shape, dtype=torch.int8, device=gguf.device),
            torch.empty((gguf.shape[0], 1), dtype=torch.float32, device=gguf.device),
            group_size,
            logical_dtype,
        )
    gguf.transcode_into(target)
    return target


@pytest.mark.gpu
@pytest.mark.skipif(
    torch.version.hip is not None or not torch.cuda.is_available(), reason="requires NVIDIA CUDA"
)
@pytest.mark.parametrize("quant_type", list(GGUFQuantizationType))
def test_nvidia_conversion_matches_fp32_decoding(quant_type):
    packed, dense = reference_case(quant_type, seed=820 + int(quant_type))
    expected = ConvRotInt8Tensor.from_hp(dense.cuda(), group_size=64)
    actual = _transcode_gguf(packed.cuda(), quant_type=quant_type, group_size=64)
    assert torch.equal(actual.qdata, expected.qdata)
    # The FP32 butterfly and matrix-multiply oracle can differ in their last bits.
    torch.testing.assert_close(actual.scale, expected.scale, rtol=5e-7, atol=0)


@pytest.mark.gpu
@_gpu
@pytest.mark.parametrize("quant_type", list(GGUFQuantizationType))
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("group_size", [16, 64, 256])
@pytest.mark.parametrize("tiled", [False, True])
def test_gguf_transcode_matches_materialized_reference(
    monkeypatch, quant_type, dtype, group_size, tiled
):
    if tiled:
        monkeypatch.setattr(
            int8_weight_triton, "select_conversion_chunks", lambda target, width: None
        )
    packed, dense = reference_case(quant_type, seed=820 + int(quant_type), rows=3, features=1280)
    expected = ConvRotInt8Tensor.from_hp(dense.cuda(), group_size=group_size)
    actual = _transcode_gguf(
        packed.cuda(),
        quant_type=quant_type,
        group_size=group_size,
        logical_dtype=dtype,
    )

    assert (actual.qdata.short() - expected.qdata.short()).abs().max().item() <= 1
    torch.testing.assert_close(actual.scale, expected.scale, rtol=2e-6, atol=1e-30)
    torch.testing.assert_close(
        actual.dequantize(torch.float32),
        expected.dequantize(torch.float32),
        rtol=0,
        atol=float(expected.scale.max()) * group_size**0.5 * 1.01,
    )


@pytest.mark.gpu
@_gpu
def test_gguf_transcode_into_refills_existing_storage() -> None:
    first = _as_gguf(
        finite_packed(GGUFQuantizationType.Q4_K).cuda(), quant_type=GGUFQuantizationType.Q4_K
    )
    second = _as_gguf(
        finite_packed(GGUFQuantizationType.Q4_K).cuda(), quant_type=GGUFQuantizationType.Q4_K
    )
    weight = ConvRotInt8Tensor(
        torch.empty(first.shape, dtype=torch.int8, device="cuda"),
        torch.empty((first.shape[0], 1), dtype=torch.float32, device="cuda"),
        64,
        first.dtype,
    )
    first.transcode_into(weight)
    expected = ConvRotInt8Tensor(
        torch.empty(second.shape, dtype=torch.int8, device="cuda"),
        torch.empty((second.shape[0], 1), dtype=torch.float32, device="cuda"),
        64,
        second.dtype,
    )
    second.transcode_into(expected)
    qdata = weight.qdata
    scale = weight.scale

    second.transcode_into(weight)

    assert weight.qdata is qdata
    assert weight.scale is scale
    assert torch.equal(weight.qdata, expected.qdata)
    assert torch.equal(weight.scale, expected.scale)


def test_gguf_transcode_rejects_cpu_storage() -> None:
    gguf = _as_gguf(finite_packed(GGUFQuantizationType.Q5_1), quant_type=GGUFQuantizationType.Q5_1)
    target = gguf.empty_active(ConvRotInt8Tensor, device="cpu")

    with pytest.raises(ValueError, match="requires a supported Triton accelerator"):
        gguf.transcode_into(target)


@pytest.mark.parametrize("architecture", ["gfx1036", "gfx942", "gfx1201", "gfx9999"])
def test_generic_conversion_does_not_require_a_tuned_amd_target(monkeypatch, architecture):
    mock_triton_driver(monkeypatch, backend="hip", arch=architecture)
    converted = Mock()
    monkeypatch.setattr(int8_weight_triton, "convert_gguf_out", converted)
    reference = finite_packed(GGUFQuantizationType.Q4_K)
    with FakeTensorMode():
        packed = torch.empty(reference.shape, device="cuda:0", dtype=reference.dtype)
        _transcode_gguf(packed, quant_type=GGUFQuantizationType.Q4_K, group_size=64)
    converted.assert_called_once()


def test_conversion_requires_a_matching_triton_driver(monkeypatch):
    reference = finite_packed(GGUFQuantizationType.Q4_K)
    with pytest.raises(ValueError, match="requires a supported Triton accelerator"):
        _transcode_gguf(reference, quant_type=GGUFQuantizationType.Q4_K, group_size=64)
    mock_triton_driver(monkeypatch, backend="cuda", arch=60)
    with (
        FakeTensorMode(),
        pytest.raises(ValueError, match="requires a supported Triton accelerator"),
    ):
        _transcode_gguf(
            torch.empty(reference.shape, device="cuda:0", dtype=reference.dtype),
            quant_type=GGUFQuantizationType.Q4_K,
            group_size=64,
        )
    mock_triton_driver(monkeypatch, backend="hip", arch="gfx1201", device_type="xpu")
    with (
        FakeTensorMode(),
        pytest.raises(ValueError, match="requires a supported Triton accelerator"),
    ):
        _transcode_gguf(
            torch.empty(reference.shape, device="cuda:0", dtype=reference.dtype),
            quant_type=GGUFQuantizationType.Q4_K,
            group_size=64,
        )


@pytest.mark.gpu
@_gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    ("quant_type", "width"),
    [
        (GGUFQuantizationType.F32, 16),
        (GGUFQuantizationType.Q4_0, 32),
        (GGUFQuantizationType.Q4_K, 768),
        (GGUFQuantizationType.Q5_K, 5376),
        (GGUFQuantizationType.Q6_K, 32768),
        (GGUFQuantizationType.IQ4_XS, 65792),
    ],
)
def test_generic_conversion_widths_and_bounded_batches(monkeypatch, quant_type, width, dtype):
    monkeypatch.setattr(int8_weight_triton, "select_conversion_chunks", lambda target, width: None)
    # Force repeated batches, including a one-row tail and maxima larger than the budget.
    monkeypatch.setattr(int8_weight_triton, "_GGUF_MAXIMA_BYTES", 48)
    packed, dense = reference_case(quant_type, seed=75, rows=5, features=width)
    expected = ConvRotInt8Tensor.from_hp(dense.cuda(), group_size=16)
    device_packed = packed.cuda()
    # Packed inputs may be noncontiguous; output views must keep their surrounding canaries.
    strided = torch.zeros(5, device_packed.shape[1] * 2, device="cuda", dtype=torch.uint8)
    strided[:, ::2] = device_packed
    gguf = GgufTensor.from_quantized(strided[:, ::2], quant_type=quant_type, logical_dtype=dtype)
    q_storage = torch.full((5 * width + 8,), 99, device="cuda", dtype=torch.int8)
    s_storage = torch.full((13,), -99.0, device="cuda")
    q_view = q_storage[4:-4].reshape(5, width)
    s_view = s_storage[4:-4].reshape(5, 1)
    target = ConvRotInt8Tensor(q_view, s_view, 16, dtype)
    gguf.transcode_into(target)
    assert target.qdata is q_view
    assert target.scale is s_view
    assert (target.qdata.short() - expected.qdata.short()).abs().max().item() <= 1
    torch.testing.assert_close(target.scale, expected.scale, rtol=2e-6, atol=1e-30)
    assert (q_storage[:4] == 99).all()
    assert (q_storage[-4:] == 99).all()
    assert (s_storage[:4] == -99).all()
    assert (s_storage[-4:] == -99).all()


@pytest.mark.gpu
@_gpu
def test_tiled_conversion_bounds_maxima_batches(monkeypatch):
    launched: list[str] = []
    monkeypatch.setattr(
        triton.knobs.runtime,
        "launch_enter_hook",
        lambda metadata: launched.append(metadata.get()["name"]),
    )
    head = finite_packed(GGUFQuantizationType.IQ4_XS, rows=2, features=65792)
    packed = head.repeat(2050, 1).cuda()
    actual = _transcode_gguf(packed, quant_type=GGUFQuantizationType.IQ4_XS, group_size=256)
    assert launched.count("reduce_row_scales_kernel") == 2
    expected_tail = _transcode_gguf(
        packed[4098:], quant_type=GGUFQuantizationType.IQ4_XS, group_size=256
    )
    assert torch.equal(actual.qdata[4098:], expected_tail.qdata)
    assert torch.equal(actual.scale[4098:], expected_tail.scale)


@pytest.mark.gpu
@_gpu
@pytest.mark.parametrize("shape", [(0, 256), (3, 0)])
def test_empty_conversion_does_not_launch(monkeypatch, shape):
    launched: list[str] = []
    monkeypatch.setattr(
        triton.knobs.runtime,
        "launch_enter_hook",
        lambda metadata: launched.append(metadata.get()["name"]),
    )
    packed = torch.empty((shape[0], shape[1] * 4), device="cuda", dtype=torch.uint8)
    gguf = GgufTensor.from_quantized(packed, quant_type=GGUFQuantizationType.F32)
    weight = ConvRotInt8Tensor(
        torch.empty(shape, device="cuda", dtype=torch.int8),
        torch.empty((shape[0], 1), device="cuda", dtype=torch.float32),
        16,
        gguf.dtype,
    )
    gguf.transcode_into(weight)
    assert launched == []
    assert weight.qdata.shape == shape
    assert (weight.scale == 1e-30).all()


@pytest.mark.gpu
@_gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("magnitude", [0.0, 1e-6, 1e-31])
@pytest.mark.parametrize("tiled", [False, True])
def test_generic_conversion_zero_and_tiny_scales(monkeypatch, dtype, magnitude, tiled):
    launched: list[str] = []
    monkeypatch.setattr(
        triton.knobs.runtime,
        "launch_enter_hook",
        lambda metadata: launched.append(metadata.get()["name"]),
    )
    # 49408 exceeds both NVIDIA (49152) and AMD (8192) fused row limits naturally.
    width = 49408 if tiled else 1280
    dense = torch.zeros(3, width, device="cuda", dtype=dtype)
    dense[:, 0] = magnitude
    expected = ConvRotInt8Tensor.from_hp(dense, group_size=256)
    launched.clear()
    actual = _transcode_gguf(
        dense.float(), quant_type=GGUFQuantizationType.F32, group_size=256, logical_dtype=dtype
    )
    if tiled:
        assert "convert_gguf_tiles_kernel" in launched
        assert "rotate_quantize_rows_kernel" not in launched
    else:
        assert launched == ["rotate_quantize_rows_kernel"]
    assert torch.equal(actual.qdata, expected.qdata)
    torch.testing.assert_close(actual.scale, expected.scale, rtol=1e-6, atol=0)
    assert actual.scale.isfinite().all()


@pytest.mark.gpu
@_gpu
@pytest.mark.parametrize("tiled", [False, True])
def test_generic_conversion_does_not_materialize_dense_weights(monkeypatch, tiled):
    launched: list[str] = []
    monkeypatch.setattr(
        triton.knobs.runtime,
        "launch_enter_hook",
        lambda metadata: launched.append(metadata.get()["name"]),
    )
    rows, width = (256, 49408) if tiled else (1024, 8192)
    packed = finite_packed(GGUFQuantizationType.Q4_K, rows=1, features=width)
    packed = packed.expand(rows, -1).contiguous().cuda()
    gguf = GgufTensor.from_quantized(packed, quant_type=GGUFQuantizationType.Q4_K)
    weight = ConvRotInt8Tensor(
        torch.empty(gguf.shape, device="cuda", dtype=torch.int8),
        torch.empty((gguf.shape[0], 1), device="cuda", dtype=torch.float32),
        64,
        gguf.dtype,
    )
    gguf.transcode_into(weight)
    torch.cuda.synchronize()
    launched.clear()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    gguf.transcode_into(weight)
    torch.cuda.synchronize()
    if tiled:
        assert "convert_gguf_tiles_kernel" in launched
        assert "rotate_quantize_rows_kernel" not in launched
    else:
        assert launched == ["rotate_quantize_rows_kernel"]
    # Dense BF16 weights are 16-24 MiB. Only the tiled fallback retains a maxima buffer.
    assert torch.cuda.max_memory_allocated() - baseline < 2 * 1024 * 1024


@pytest.mark.gpu
@_gpu
@pytest.mark.parametrize("width", [5376, 6144, 8192])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("quant_type", list(GGUFQuantizationType))
def test_shared_fused_conversion_matches_tiled_multichunk_rows(
    monkeypatch, width, dtype, quant_type
):
    torch.manual_seed(740)
    packed = finite_packed(quant_type, rows=3, features=width).cuda()
    launched: list[str] = []
    monkeypatch.setattr(
        triton.knobs.runtime,
        "launch_enter_hook",
        lambda metadata: launched.append(metadata.get()["name"]),
    )
    actual = _transcode_gguf(packed, quant_type=quant_type, group_size=256, logical_dtype=dtype)
    assert launched == ["rotate_quantize_rows_kernel"]
    monkeypatch.setattr(int8_weight_triton, "select_conversion_chunks", lambda target, width: None)
    expected = _transcode_gguf(packed, quant_type=quant_type, group_size=256, logical_dtype=dtype)
    assert (actual.qdata.short() - expected.qdata.short()).abs().max().item() <= 1
    torch.testing.assert_close(actual.scale, expected.scale, rtol=2e-6, atol=1e-30)


@pytest.mark.gpu
@_gpu
def test_shared_conversion_keeps_wide_row_fallback(monkeypatch):
    launched: list[str] = []
    monkeypatch.setattr(
        triton.knobs.runtime,
        "launch_enter_hook",
        lambda metadata: launched.append(metadata.get()["name"]),
    )
    width = 65792 if torch.version.hip is None else 16384
    packed = finite_packed(GGUFQuantizationType.Q4_K, features=width).cuda()
    weight = _transcode_gguf(packed, quant_type=GGUFQuantizationType.Q4_K, group_size=256)
    assert "rotate_quantize_rows_kernel" not in launched
    assert weight.qdata.shape == (2, width)
    assert weight.scale.isfinite().all()


@pytest.mark.parametrize("invalid", ["shape", "dtype", "transposed", "act_scale"])
def test_conversion_validates_target_before_execution(monkeypatch, invalid):
    def unexpected(*args):
        raise AssertionError("invalid output reached the converter")

    mock_triton_driver(monkeypatch, backend="cuda", arch=120)
    monkeypatch.setattr(int8_weight_triton, "convert_gguf_out", unexpected)
    reference = finite_packed(GGUFQuantizationType.Q4_K)
    with FakeTensorMode():
        gguf = GgufTensor.from_quantized(
            torch.empty(reference.shape, device="cuda:0", dtype=reference.dtype),
            quant_type=GGUFQuantizationType.Q4_K,
            logical_dtype=torch.bfloat16,
        )
        if invalid == "shape":
            target = ConvRotInt8Tensor(
                torch.empty(1, 256, device="cuda:0", dtype=torch.int8),
                torch.empty(1, 1, device="cuda:0"),
                64,
                torch.bfloat16,
            )
            exc: type[Exception] = ValueError
        elif invalid == "dtype":
            target = ConvRotInt8Tensor(
                torch.empty(2, 256, device="cuda:0", dtype=torch.int8),
                torch.empty(2, 1, device="cuda:0"),
                64,
                torch.float16,
            )
            exc = ValueError
        elif invalid == "transposed":
            target = ConvRotInt8Tensor(
                torch.empty(2, 256, device="cuda:0", dtype=torch.int8),
                torch.empty(2, 1, device="cuda:0"),
                64,
                torch.bfloat16,
            ).t()
            exc = NotImplementedError
        else:
            target = ConvRotInt8Tensor(
                torch.empty(2, 256, device="cuda:0", dtype=torch.int8),
                torch.empty(2, 1, device="cuda:0"),
                64,
                torch.bfloat16,
                act_per_tensor_scale=torch.empty((), device="cuda:0", dtype=torch.float32),
            )
            exc = ValueError
        with pytest.raises(exc):
            gguf.transcode_into(target)
