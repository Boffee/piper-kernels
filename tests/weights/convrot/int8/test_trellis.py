"""Tests for transcoding ConvRotTrellisTensor storage into ConvRotInt8Tensor weights."""

import pytest
import torch
from _accelerators import forbid_device_probes, forbid_triton_driver
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.nn import functional as F  # noqa: N812

from piper_kernels.weights import ConvRotInt8Tensor, ConvRotTrellisTensor
from piper_kernels.weights.trellis import TrellisLayout
from piper_kernels.weights.trellis._reference import decode_reference

_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm")
_nvidia = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="trellis encoding requires an NVIDIA GPU",
)
_LAYOUT = TrellisLayout(256, 1152)


def _row_offsets_from_widths(widths: tuple[int, ...] | list[int]) -> torch.Tensor:
    offsets = [0]
    for width in widths:
        offsets.append(offsets[-1] + width)
    return torch.tensor(offsets, dtype=torch.int32)


def _storage(
    rows: int = 3, blocks_per_row: int = 2, seed: int = 0, layout: TrellisLayout = _LAYOUT
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    row_offsets = torch.arange(rows + 1, dtype=torch.int32) * layout.bytes_per_block
    bitstreams = torch.randint(
        0,
        256,
        (rows * blocks_per_row * layout.bytes_per_block,),
        dtype=torch.uint8,
        generator=generator,
    )
    block_scales = torch.randint(
        0x70, 0x90, (rows, blocks_per_row), dtype=torch.uint8, generator=generator
    )
    scale = torch.rand(rows, generator=generator) * 1e-3 + 1e-4
    return bitstreams, block_scales, scale, row_offsets


def _cuda(storage: tuple[torch.Tensor, ...]) -> list[torch.Tensor]:
    return [tensor.cuda() for tensor in storage]


def _transcode_trellis(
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


@pytest.mark.gpu
@_gpu
@pytest.mark.parametrize(
    "layout", [TrellisLayout(256, 512), _LAYOUT, TrellisLayout(128, 448)], ids=str
)
def test_trellis_transcode_decodes_rotated_int8_storage(layout: TrellisLayout) -> None:
    bitstreams, block_scales, scale, row_offsets = _storage(layout=layout)
    expected = decode_reference(
        bitstreams.view(3, 2, layout.bytes_per_block), block_scales, layout
    ).reshape(3, -1)
    scale = scale.cuda()

    weight = _transcode_trellis(
        bitstreams.cuda(),
        block_scales.cuda(),
        scale,
        row_offsets.cuda(),
        block_size=layout.block_size,
        group_size=16,
        logical_dtype=torch.float16,
    )

    assert weight.shape == (3, 2 * layout.block_size)
    assert weight.dtype is torch.float16
    assert weight.group_size == 16
    assert torch.equal(weight.qdata.cpu(), expected)
    assert weight.scale.shape == (3, 1)
    assert torch.equal(weight.scale, scale.view(-1, 1))


@pytest.mark.gpu
@_gpu
def test_trellis_transcode_into_refills_existing_storage_at_another_rate() -> None:
    first = _cuda(_storage(seed=1))
    second_layout = TrellisLayout(256, 896)
    second = _cuda(_storage(seed=2, layout=second_layout))
    weight = _transcode_trellis(*first, block_size=256, group_size=256)
    second_trellis = ConvRotTrellisTensor.from_quantized(*second, block_size=256, group_size=256)
    expected = _transcode_trellis(*second, block_size=256, group_size=256)
    qdata, scale = weight.qdata, weight.scale

    second_trellis.transcode_into(weight)

    assert weight.qdata is qdata
    assert weight.scale is scale
    assert torch.equal(weight.qdata, expected.qdata)
    assert torch.equal(weight.scale, expected.scale)


@pytest.mark.gpu
@_gpu
def test_trellis_transcode_into_rejects_another_shape() -> None:
    weight = _transcode_trellis(*_cuda(_storage()), block_size=256, group_size=256)
    wrong_rows = ConvRotTrellisTensor.from_quantized(
        *_cuda(_storage(rows=2)), block_size=256, group_size=256
    )
    wrong_blocks = ConvRotTrellisTensor.from_quantized(
        *_cuda(_storage(blocks_per_row=3)), block_size=256, group_size=256
    )

    with pytest.raises(ValueError, match="shape mismatch"):
        wrong_rows.transcode_into(weight)
    with pytest.raises(ValueError, match="shape mismatch"):
        wrong_blocks.transcode_into(weight)


def test_trellis_transcode_rejects_cpu_storage() -> None:
    with pytest.raises(ValueError, match="requires a supported Triton accelerator"):
        _transcode_trellis(*_storage(), block_size=256, group_size=256)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda b, s, r, o: (b.view(3, 2, -1), s, r, o), "must be a 1-D uint8 tensor"),
        (lambda b, s, r, o: (b.to(torch.int8), s, r, o), "must be a 1-D uint8 tensor"),
        (lambda b, s, r, o: (b[:-1], s, r, o), "byte length must be a multiple of 4"),
        (
            lambda b, s, r, o: (
                torch.cat(
                    (torch.zeros(1, dtype=torch.uint8), b, torch.zeros(3, dtype=torch.uint8))
                )[1 : 1 + b.numel()],
                s,
                r,
                o,
            ),
            "storage offset must be 4-byte aligned",
        ),
        (lambda b, s, r, o: (b, s.float(), r, o), "must be a 2-D uint8 tensor"),
        (lambda b, s, r, o: (b, s.reshape(-1), r, o), "must be a 2-D uint8 tensor"),
        (
            lambda b, s, r, o: (b, s[:, :1], r, o[:2]),
            r"row_offsets must be int32 with shape \(4,\)",
        ),
        (lambda b, s, r, o: (b, s, r.double(), o), "scale must be float32"),
        (lambda b, s, r, o: (b, s, r[:2], o), r"scale must have shape \(3, 1\)"),
        (lambda b, s, r, o: (b, s, r, o.to(torch.uint8)), "row_offsets must be int32"),
        (lambda b, s, r, o: (b, s, r, o[:3]), r"row_offsets must be int32 with shape \(4,\)"),
    ],
)
def test_trellis_from_quantized_validates_storage_metadata(change, message) -> None:
    bitstreams, block_scales, scale, row_offsets = change(*_storage())

    with pytest.raises(ValueError, match=message):
        _transcode_trellis(
            bitstreams, block_scales, scale, row_offsets, block_size=256, group_size=256
        )


def test_trellis_from_quantized_rejects_unsupported_block_sizes() -> None:
    with pytest.raises(ValueError, match="power of two in"):
        _transcode_trellis(*_storage(), block_size=512, group_size=256)
    with pytest.raises(ValueError, match="power of two in"):
        _transcode_trellis(*_storage(), block_size=192, group_size=64)


def _variable_storage(
    block_size: int = 256,
    widths: tuple[int, ...] = (96, 128, 176),
    blocks_per_row: int = 2,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    rows = len(widths)
    row_offsets = _row_offsets_from_widths(widths)
    bitstreams = torch.randint(
        0,
        256,
        (blocks_per_row * int(row_offsets[-1].item()),),
        dtype=torch.uint8,
        generator=generator,
    )
    block_scales = torch.randint(
        0x70, 0x90, (rows, blocks_per_row), dtype=torch.uint8, generator=generator
    )
    scale = torch.rand(rows, generator=generator) * 1e-3 + 1e-4
    return bitstreams, block_scales, scale, row_offsets


@pytest.mark.gpu
@_gpu
@pytest.mark.parametrize(
    ("block_size", "widths", "blocks_per_row", "noncontiguous"),
    [
        (256, (64, 80, 96, 128, 144, 176), 2, False),
        (128, (32, 40, 48, 64, 72, 96), 2, False),
        (64, (16, 20, 24, 32, 40, 48), 2, False),
        (256, (144,), 3, False),
        (256, (), 2, False),
        (256, (64, 144, 192), 2, True),
    ],
)
def test_trellis_variable_rows_matches_rectangular_and_reference(
    block_size: int, widths: tuple[int, ...], blocks_per_row: int, noncontiguous: bool
) -> None:
    bitstreams, block_scales, scale, row_offsets = _variable_storage(
        block_size=block_size, widths=widths, blocks_per_row=blocks_per_row, seed=block_size
    )

    gpu_bitstreams = bitstreams.cuda()
    gpu_block_scales = block_scales.cuda()
    gpu_scale = scale.cuda()
    gpu_row_offsets = row_offsets.cuda()
    if noncontiguous:
        gpu_bitstreams = torch.stack((gpu_bitstreams, gpu_bitstreams), dim=1)[:, 0]
        gpu_block_scales = gpu_block_scales.t().contiguous().t()
        gpu_row_offsets = torch.stack((gpu_row_offsets, gpu_row_offsets), dim=1)[:, 0]
        gpu_scale = torch.stack((gpu_scale, gpu_scale), dim=1)[:, 0]

    weight = _transcode_trellis(
        gpu_bitstreams,
        gpu_block_scales,
        gpu_scale,
        gpu_row_offsets,
        block_size=block_size,
        group_size=16,
        logical_dtype=torch.float16,
    )

    assert weight.shape == (len(widths), blocks_per_row * block_size)
    assert weight.dtype is torch.float16
    assert weight.group_size == 16
    assert weight.scale.shape == (len(widths), 1)
    assert torch.equal(weight.scale, gpu_scale.contiguous().view(-1, 1))

    offset = 0
    for row, width in enumerate(widths):
        row_bytes = blocks_per_row * width
        row_streams = bitstreams[offset : offset + row_bytes].view(1, blocks_per_row, width)
        row_layout = TrellisLayout.from_storage(block_size, width)
        row_expected = decode_reference(
            row_streams, block_scales[row : row + 1], row_layout
        ).reshape(1, -1)
        assert torch.equal(weight.qdata[row : row + 1].cpu(), row_expected)
        row_weight = _transcode_trellis(
            row_streams.reshape(-1).cuda(),
            block_scales[row : row + 1].cuda(),
            scale[row : row + 1].cuda(),
            torch.tensor([0, width], dtype=torch.int32, device="cuda"),
            block_size=block_size,
            group_size=16,
            logical_dtype=torch.float16,
        )
        assert torch.equal(weight.qdata[row : row + 1], row_weight.qdata)
        offset += row_bytes


@pytest.mark.gpu
@_gpu
def test_trellis_transcode_into_refills_across_uniform_and_variable_row_widths() -> None:
    uniform_first = _cuda(_storage(seed=1))
    var_a = _cuda(_variable_storage(widths=(96, 144, 192), seed=2))
    var_b = _cuda(_variable_storage(widths=(176, 112, 128), seed=3))
    uniform_last = _cuda(_storage(seed=4, layout=TrellisLayout(256, 896)))

    weight = _transcode_trellis(*uniform_first, block_size=256, group_size=256)
    qdata, scale = weight.qdata, weight.scale

    for tensors in (var_a, var_b, uniform_last):
        src = ConvRotTrellisTensor.from_quantized(*tensors, block_size=256, group_size=256)
        expected = _transcode_trellis(*tensors, block_size=256, group_size=256)
        src.transcode_into(weight)
        assert weight.qdata is qdata
        assert weight.scale is scale
        assert torch.equal(weight.qdata, expected.qdata)
        assert torch.equal(weight.scale, expected.scale)


@pytest.mark.gpu
@_gpu
def test_trellis_variable_rows_rejects_incompatible_shape_without_mutating() -> None:
    weight = _transcode_trellis(*_cuda(_storage()), block_size=256, group_size=256)
    expected_qdata = weight.qdata.clone()
    expected_scale = weight.scale.clone()

    wrong_rows = _cuda(_variable_storage(widths=(96, 144), seed=5))
    wrong_rows_t = ConvRotTrellisTensor.from_quantized(*wrong_rows, block_size=256, group_size=256)
    with pytest.raises(ValueError, match="shape mismatch"):
        wrong_rows_t.transcode_into(weight)

    wrong_blocks = _cuda(_variable_storage(widths=(96, 144, 192), blocks_per_row=3, seed=6))
    wrong_blocks_t = ConvRotTrellisTensor.from_quantized(
        *wrong_blocks, block_size=256, group_size=256
    )
    with pytest.raises(ValueError, match="shape mismatch"):
        wrong_blocks_t.transcode_into(weight)

    assert torch.equal(weight.qdata, expected_qdata)
    assert torch.equal(weight.scale, expected_scale)


@pytest.mark.gpu
@_nvidia
def test_from_hp_code_bits_round_trips_through_variable_row_trellis() -> None:
    weight = (torch.randn(8, 512, generator=torch.Generator().manual_seed(7)) * 0.02).cuda()
    weight = weight.to(torch.bfloat16)
    rates = [1.0, 1.5, 2.0, 3.0, 4.0, 4.5, 5.5, 6.0]
    widths = [TrellisLayout.from_code_bits(256, r).bytes_per_block for r in rates]
    widths_t = torch.tensor(widths, dtype=torch.int32, device="cuda")
    row_offsets = _row_offsets_from_widths(widths).cuda()

    ref_qdata = torch.empty(8, 512, dtype=torch.int8, device="cuda")
    ref_scale = torch.empty(8, 1, dtype=torch.float32, device="cuda")

    for rate, width in sorted(set(zip(rates, widths, strict=True))):
        ids = (widths_t == width).nonzero().flatten()
        encoded = ConvRotTrellisTensor.from_hp(weight[ids], group_size=64, code_bits=rate)
        rect = encoded.empty_active(ConvRotInt8Tensor, device=encoded.device)
        assert isinstance(rect, ConvRotInt8Tensor)
        encoded.transcode_into(rect)
        ref_qdata[ids] = rect.qdata
        ref_scale[ids] = rect.scale

    var_trellis = ConvRotTrellisTensor.from_hp(
        weight, group_size=64, code_bits=torch.tensor(rates, dtype=torch.float32)
    )
    assert torch.equal(var_trellis.row_offsets, row_offsets)
    decoded = var_trellis.empty_active(ConvRotInt8Tensor, device=var_trellis.device)
    assert isinstance(decoded, ConvRotInt8Tensor)
    var_trellis.transcode_into(decoded)
    assert torch.equal(decoded.qdata, ref_qdata)
    assert torch.equal(decoded.scale, ref_scale)


def test_trellis_variable_rows_rejects_bad_block_size_and_cpu() -> None:
    bitstreams, block_scales, scale, row_offsets = _variable_storage()
    with pytest.raises(ValueError, match="power of two in"):
        _transcode_trellis(
            bitstreams,
            block_scales,
            scale,
            row_offsets,
            block_size=512,
            group_size=256,
        )
    with pytest.raises(ValueError, match="requires a supported Triton accelerator"):
        _transcode_trellis(
            bitstreams,
            block_scales,
            scale,
            row_offsets,
            block_size=256,
            group_size=256,
        )


@pytest.mark.gpu
@_gpu
def test_trellis_variable_rows_rejects_mismatched_device() -> None:
    bitstreams, block_scales, scale, row_offsets = _variable_storage()
    with pytest.raises(ValueError, match="must share a device"):
        _transcode_trellis(
            bitstreams.cuda(),
            block_scales.cuda(),
            scale.cuda(),
            row_offsets,
            block_size=256,
            group_size=256,
        )


def test_trellis_validates_group_size_dtype_divisibility_and_layout_before_alloc() -> None:
    bitstreams, block_scales, scale, row_offsets = _storage(blocks_per_row=1)
    with pytest.raises(ValueError, match="group size"):
        _transcode_trellis(
            bitstreams, block_scales, scale, row_offsets, block_size=256, group_size=3
        )
    with pytest.raises(ValueError, match="logical dtype"):
        _transcode_trellis(
            bitstreams,
            block_scales,
            scale,
            row_offsets,
            block_size=256,
            group_size=256,
            logical_dtype=torch.int32,
        )
    with pytest.raises(ValueError, match="divisible by group size"):
        _transcode_trellis(
            bitstreams[: 3 * 64],
            block_scales[:, :1],
            scale,
            torch.arange(4, dtype=torch.int32) * 64,
            block_size=128,
            group_size=256,
        )
    with pytest.raises(ValueError, match="strided layout"):
        _transcode_trellis(
            bitstreams.to_sparse(),
            block_scales,
            scale,
            row_offsets,
            block_size=256,
            group_size=256,
        )


def test_trellis_embedding_fake_tensor_mode_avoids_device_probes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_mode = FakeTensorMode()
    probe = forbid_device_probes(monkeypatch)
    with forbid_triton_driver() as triton_guard, fake_mode:
        block_scales = torch.empty((3, 2), dtype=torch.uint8, device="cuda")
        scale = torch.empty((3,), dtype=torch.float32, device="cuda")
        var_weight = ConvRotTrellisTensor.from_quantized(
            torch.empty((3 * 2 * _LAYOUT.bytes_per_block,), dtype=torch.uint8, device="cuda"),
            block_scales,
            scale,
            torch.empty((4,), dtype=torch.int32, device="cuda"),
            block_size=_LAYOUT.block_size,
            group_size=64,
            logical_dtype=torch.bfloat16,
        )
        uni_weight = ConvRotTrellisTensor.from_quantized(
            torch.empty((3, 2 * _LAYOUT.bytes_per_block), dtype=torch.uint8, device="cuda"),
            block_scales,
            scale,
            block_size=_LAYOUT.block_size,
            group_size=64,
            logical_dtype=torch.bfloat16,
        )
        idx = torch.empty((2, 3), dtype=torch.int64, device="cuda")
        for weight in (var_weight, uni_weight):
            out = F.embedding(idx, weight)
            assert (out.shape, out.dtype, out.device.type) == (
                (2, 3, 2 * _LAYOUT.block_size),
                torch.bfloat16,
                "cuda",
            )
    probe.assert_not_called()
    triton_guard.assert_not_called()
