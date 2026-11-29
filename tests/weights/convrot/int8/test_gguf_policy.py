"""GGUF policy owns hardware choices; shared execution follows its schedule."""

from unittest.mock import MagicMock, Mock

import pytest
import torch
from _accelerators import forbid_device_probes, mock_rocm_target
from torch._subclasses.fake_tensor import FakeTensorMode

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.gguf import GGUFQuantizationType
from piper_kernels.linear.convrot.int8._nvidia import policy as nvidia_policy
from piper_kernels.weights.convrot.int8 import triton as int8_weight_triton


def _expected_fused_chunks(in_features: int) -> tuple[int, int] | None:
    block_size = max(128, 1 << (in_features - 1).bit_length())
    if block_size <= 4096:
        return 1, block_size
    candidates = [
        (chunk_count, chunk_size)
        for chunk_count in (1, 2, 3)
        for chunk_width in [(in_features + chunk_count - 1) // chunk_count]
        for chunk_size in [max(128, 1 << (chunk_width - 1).bit_length())]
        if chunk_size <= 16384
        and not (chunk_count == 1 and chunk_size > 8192)
        and chunk_size * (chunk_count - 1) < in_features
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda candidate: (candidate[0] * candidate[1], candidate[0]))


@pytest.mark.parametrize(
    "target",
    [
        AcceleratorTarget("cuda", "sm70"),
        AcceleratorTarget("cuda", "sm120"),
        AcceleratorTarget("cuda"),
        AcceleratorTarget("hip", "gfx1036"),
        AcceleratorTarget("hip", "gfx942"),
        AcceleratorTarget("hip", "gfx1201"),
        AcceleratorTarget("hip", "gfx9999"),
        AcceleratorTarget("other", "unvalidated"),
    ],
)
def test_policy_preserves_previous_schedules_across_group_aligned_widths(target):
    for width in range(16, 100001, 16):
        previous = _expected_fused_chunks(width)
        if not target.is_nvidia_cuda and width > 8192:
            previous = None
        assert int8_weight_triton.select_conversion_chunks(target, width) == previous


@pytest.mark.parametrize("width", [16, 4096, 6144, 8192, 8208, 16384, 32768, 49152, 49168])
def test_schedule_boundaries(width):
    nvidia = int8_weight_triton.select_conversion_chunks(AcceleratorTarget("cuda", "sm70"), width)
    hip = int8_weight_triton.select_conversion_chunks(AcceleratorTarget("hip", "gfx1201"), width)
    for chunks, limit in ((nvidia, 49152), (hip, 8192)):
        if width > limit:
            assert chunks is None
        else:
            assert chunks is not None
            count, size = chunks
            assert count in (1, 2, 3)
            assert size >= 128
            assert (size & (size - 1)) == 0
            assert count * size >= width
            assert (count - 1) * size < width


def test_nvidia_conversion_does_not_require_a_matrix_backend():
    target = AcceleratorTarget("cuda", "sm70")
    assert not nvidia_policy.supports_target(target)
    assert int8_weight_triton.select_conversion_chunks(target, 16384) is not None


@pytest.mark.parametrize("chunks", [(2, 8192), None])
def test_shared_converter_executes_selected_schedule_without_vendor_rules(monkeypatch, chunks):
    target = AcceleratorTarget("hip", "gfx1201")
    mock_rocm_target(monkeypatch, "gfx1201")
    select = Mock(return_value=chunks)
    fused = MagicMock()
    tiled = MagicMock()
    reduce_scales = MagicMock()
    quantize_rows = MagicMock()
    monkeypatch.setattr(int8_weight_triton, "select_conversion_chunks", select)
    monkeypatch.setattr(int8_weight_triton, "rotate_quantize_rows_kernel", fused)
    monkeypatch.setattr(int8_weight_triton, "convert_gguf_tiles_kernel", tiled)
    monkeypatch.setattr(int8_weight_triton, "reduce_row_scales_kernel", reduce_scales)
    monkeypatch.setattr(int8_weight_triton, "quantize_rows_kernel", quantize_rows)
    # Force fusion above the former inline HIP cutoff, or tiles below it.
    width = 16384 if chunks is not None else 4096
    with FakeTensorMode():
        data = torch.empty(2, 16, device="cuda:0", dtype=torch.uint8)
        qdata = torch.empty(2, width, device="cuda:0", dtype=torch.int8)
        scale = torch.empty(2, 1, device="cuda:0")
        arguments = (data, int(GGUFQuantizationType.Q4_K), 256, qdata, scale)
        int8_weight_triton.convert_gguf_out(*arguments)
    select.assert_called_once_with(target, width)
    if chunks is None:
        fused.__getitem__.assert_not_called()
        assert tiled.__getitem__.call_count == 2
        reduce_scales.__getitem__.assert_called_once_with((2,))
    else:
        tiled.__getitem__.assert_not_called()
        reduce_scales.__getitem__.assert_not_called()
        quantize_rows.__getitem__.assert_not_called()
        fused.__getitem__.assert_called_once_with((2,))
        fused.__getitem__.return_value.assert_called_once_with(
            data,
            qdata,
            scale,
            width,
            block0=8192,
            block1=8192,
            block2=0,
            group_size=256,
            inverse_sqrt_group=256**-0.5,
            activation_fn=None,
            accelerator_backend="hip",
            gguf_quant_type=int(GGUFQuantizationType.Q4_K),
            num_warps=4,
        )


@pytest.mark.parametrize("shape", [(0, 256), (3, 0)])
def test_empty_shared_conversion_does_not_select_a_schedule(monkeypatch, shape):
    unexpected = Mock(side_effect=AssertionError("empty conversion queried hardware or policy"))
    forbid_device_probes(monkeypatch)
    monkeypatch.setattr(int8_weight_triton, "select_conversion_chunks", unexpected)
    qdata, scale = torch.empty(shape, dtype=torch.int8), torch.empty(shape[0], 1)
    int8_weight_triton.convert_gguf_out(
        torch.empty(shape), int(GGUFQuantizationType.F32), 16, qdata, scale
    )
    assert (scale == 1e-30).all()
    with FakeTensorMode():
        cuda_qdata = torch.empty(shape, device="cuda:0", dtype=torch.int8)
        cuda_scale = torch.empty(shape[0], 1, device="cuda:0")
        int8_weight_triton.convert_gguf_out(
            torch.empty(shape, device="cuda:0"),
            int(GGUFQuantizationType.F32),
            16,
            cuda_qdata,
            cuda_scale,
        )
    unexpected.assert_not_called()
