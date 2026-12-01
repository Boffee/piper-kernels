"""Tests for transcoding ConvRotTrellisTensor storage into ConvRotInt8Tensor weights."""

import pytest
import torch

from piper_kernels.trellis import TrellisLayout, TrellisStorage
from piper_kernels.trellis._reference import decode_reference
from piper_kernels.weights.convrot.int8 import ConvRotInt8Tensor
from piper_kernels.weights.convrot.trellis import ConvRotTrellisTensor

_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm")
_nvidia = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="trellis encoding requires an NVIDIA GPU",
)
_LAYOUT = TrellisLayout(256, 1120)


def _storage(
    rows: int = 3, blocks_per_row: int = 2, seed: int = 0, layout: TrellisLayout = _LAYOUT
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    shape = (rows, blocks_per_row, layout.bytes_per_block)
    bitstreams = torch.randint(0, 256, shape, dtype=torch.uint8, generator=generator)
    block_scales = torch.randint(
        0x70, 0x90, (rows, blocks_per_row), dtype=torch.uint8, generator=generator
    )
    scale = torch.rand(rows, generator=generator) * 1e-3 + 1e-4
    return bitstreams, block_scales, scale


def _cuda(storage: tuple[torch.Tensor, ...]) -> list[torch.Tensor]:
    return [tensor.cuda() for tensor in storage]


def _transcode_trellis(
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


@pytest.mark.gpu
@_gpu
@pytest.mark.parametrize(
    "layout", [TrellisLayout(256, 512), _LAYOUT, TrellisLayout(224, 768)], ids=str
)
def test_trellis_transcode_decodes_rotated_int8_storage(layout: TrellisLayout) -> None:
    bitstreams, block_scales, scale = _storage(layout=layout)
    expected = decode_reference(bitstreams, block_scales, layout).reshape(3, -1)
    scale = scale.cuda()

    weight = _transcode_trellis(
        bitstreams.cuda(),
        block_scales.cuda(),
        scale,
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
        (lambda b, s, r: (b[..., :64], s, r), "take 64 to 192 code bytes in multiples of 4"),
        (lambda b, s, r: (b[..., :143], s, r), "take 64 to 192 code bytes in multiples of 4"),
        (lambda b, s, r: (b.view(3, -1), s, r), "must be a 3-D uint8 tensor"),
        (lambda b, s, r: (b, s.float(), r), "block_scales must be uint8"),
        (lambda b, s, r: (b, s[:, :1], r), r"block_scales must be .* with shape \(3, 2\)"),
        (lambda b, s, r: (b, s, r.double()), "scale must be float32"),
        (lambda b, s, r: (b, s, r[:2]), r"scale must have shape \(3, 1\)"),
    ],
)
def test_trellis_from_quantized_validates_storage_metadata(change, message) -> None:
    bitstreams, block_scales, scale = change(*_storage())

    with pytest.raises(ValueError, match=message):
        _transcode_trellis(bitstreams, block_scales, scale, block_size=256, group_size=256)


def test_trellis_from_quantized_rejects_unsupported_block_sizes() -> None:
    with pytest.raises(ValueError, match="hold 16 to 256 weights, got 512"):
        _transcode_trellis(*_storage(), block_size=512, group_size=256)


def _row_offsets_from_widths(widths: tuple[int, ...] | list[int]) -> torch.Tensor:
    offsets = [0]
    for width in widths:
        offsets.append(offsets[-1] + width)
    return torch.tensor(offsets, dtype=torch.int32)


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
        (256, (68, 84, 100, 132, 144, 180), 2, False),
        (224, (60, 72, 88, 116, 144, 172), 2, False),
        (256, (144,), 3, False),
        (256, (), 2, False),
        (256, (68, 144, 196), 2, True),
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
        block_size=block_size,
        group_size=16,
        logical_dtype=torch.float16,
        row_offsets=gpu_row_offsets,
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
            row_streams.cuda(),
            block_scales[row : row + 1].cuda(),
            scale[row : row + 1].cuda(),
            block_size=block_size,
            group_size=16,
            logical_dtype=torch.float16,
        )
        assert torch.equal(weight.qdata[row : row + 1], row_weight.qdata)
        offset += row_bytes


@pytest.mark.gpu
@_gpu
def test_trellis_transcode_into_refills_between_rectangular_and_variable_rows() -> None:
    rect_first = _cuda(_storage(seed=1))
    var_a = _cuda(_variable_storage(widths=(96, 144, 192), seed=2))
    var_b = _cuda(_variable_storage(widths=(176, 112, 128), seed=3))
    rect_last = _cuda(_storage(seed=4, layout=TrellisLayout(256, 896)))

    weight = _transcode_trellis(*rect_first, block_size=256, group_size=256)
    qdata, scale = weight.qdata, weight.scale

    for args, row_offsets in (
        (var_a[:3], var_a[3]),
        (var_b[:3], var_b[3]),
        (rect_last, None),
    ):
        src = ConvRotTrellisTensor.from_quantized(
            *args, block_size=256, group_size=256, row_offsets=row_offsets
        )
        expected = _transcode_trellis(
            *args, block_size=256, group_size=256, row_offsets=row_offsets
        )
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
    wrong_rows_t = ConvRotTrellisTensor.from_quantized(
        *wrong_rows[:3], block_size=256, group_size=256, row_offsets=wrong_rows[3]
    )
    with pytest.raises(ValueError, match="shape mismatch"):
        wrong_rows_t.transcode_into(weight)

    wrong_blocks = _cuda(_variable_storage(widths=(96, 144, 192), blocks_per_row=3, seed=6))
    wrong_blocks_t = ConvRotTrellisTensor.from_quantized(
        *wrong_blocks[:3], block_size=256, group_size=256, row_offsets=wrong_blocks[3]
    )
    with pytest.raises(ValueError, match="shape mismatch"):
        wrong_blocks_t.transcode_into(weight)

    assert torch.equal(weight.qdata, expected_qdata)
    assert torch.equal(weight.scale, expected_scale)


@pytest.mark.gpu
@_nvidia
def test_from_hp_bytes_per_block_round_trips_through_variable_row_trellis() -> None:
    weight = (torch.randn(8, 512, generator=torch.Generator().manual_seed(7)) * 0.02).cuda()
    weight = weight.to(torch.bfloat16)
    widths = [68, 84, 100, 132, 144, 180, 68, 196]
    widths_t = torch.tensor(widths, dtype=torch.int32, device="cuda")
    row_offsets = _row_offsets_from_widths(widths).cuda()
    blocks_per_row = 2

    ref_qdata = torch.empty(8, 512, dtype=torch.int8, device="cuda")
    ref_scale = torch.empty(8, 1, dtype=torch.float32, device="cuda")
    block_scales = torch.empty(8, blocks_per_row, dtype=torch.uint8, device="cuda")
    bitstreams = torch.empty(blocks_per_row * sum(widths), dtype=torch.uint8, device="cuda")

    locations = row_offsets[:-1].to(torch.int64) * blocks_per_row
    for width in sorted(set(widths)):
        ids = (widths_t == width).nonzero().flatten()
        encoded = TrellisStorage.from_hp(weight[ids], group_size=64, bytes_per_block=width)
        rect = _transcode_trellis(
            encoded.bitstreams,
            encoded.block_scales,
            encoded.scale,
            block_size=256,
            group_size=64,
        )
        ref_qdata[ids] = rect.qdata
        ref_scale[ids] = rect.scale
        block_scales[ids] = encoded.block_scales
        for row_idx, stream in zip(ids.tolist(), encoded.bitstreams, strict=True):
            start = int(locations[row_idx].item())
            bitstreams[start : start + blocks_per_row * width] = stream.reshape(-1)

    decoded = _transcode_trellis(
        bitstreams,
        block_scales,
        ref_scale.clone(),
        block_size=256,
        group_size=64,
        row_offsets=row_offsets,
    )
    assert torch.equal(decoded.qdata, ref_qdata)
    assert torch.equal(decoded.scale, ref_scale)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda b, s, r, o: (b[None], s, r, o), "must be a 1-D uint8 tensor"),
        (lambda b, s, r, o: (b.to(torch.int8), s, r, o), "must be a 1-D uint8 tensor"),
        (lambda b, s, r, o: (b, s.float(), r, o), "must be a 2-D uint8 tensor"),
        (lambda b, s, r, o: (b, s.reshape(-1), r, o), "must be a 2-D uint8 tensor"),
        (lambda b, s, r, o: (b, s, r, o.to(torch.uint8)), "row_offsets must be int32"),
        (lambda b, s, r, o: (b, s, r, o[:3]), r"row_offsets must be int32 with shape \(4,\)"),
        (lambda b, s, r, o: (b, s, r[:2], o), r"scale must have shape \(3, 1\)"),
    ],
)
def test_trellis_variable_rows_validates_metadata(change, message) -> None:
    bitstreams, block_scales, scale, row_offsets = change(*_variable_storage())

    with pytest.raises(ValueError, match=message):
        _transcode_trellis(
            bitstreams,
            block_scales,
            scale,
            block_size=256,
            group_size=256,
            row_offsets=row_offsets,
        )


def test_trellis_variable_rows_rejects_bad_block_size_and_cpu() -> None:
    bitstreams, block_scales, scale, row_offsets = _variable_storage()
    with pytest.raises(ValueError, match="hold 16 to 256 weights, got 512"):
        _transcode_trellis(
            bitstreams,
            block_scales,
            scale,
            block_size=512,
            group_size=256,
            row_offsets=row_offsets,
        )
    with pytest.raises(ValueError, match="requires a supported Triton accelerator"):
        _transcode_trellis(
            bitstreams,
            block_scales,
            scale,
            block_size=256,
            group_size=256,
            row_offsets=row_offsets,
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
            block_size=256,
            group_size=256,
            row_offsets=row_offsets,
        )


def test_trellis_validates_group_size_dtype_divisibility_and_layout_before_alloc() -> None:
    bitstreams, block_scales, scale = _storage(blocks_per_row=1)
    with pytest.raises(ValueError, match="group size"):
        _transcode_trellis(bitstreams, block_scales, scale, block_size=256, group_size=3)
    with pytest.raises(ValueError, match="logical dtype"):
        _transcode_trellis(
            bitstreams,
            block_scales,
            scale,
            block_size=256,
            group_size=256,
            logical_dtype=torch.int32,
        )
    with pytest.raises(ValueError, match="divisible by group size"):
        _transcode_trellis(
            bitstreams[:, :1, :64],
            block_scales[:, :1],
            scale,
            block_size=128,
            group_size=256,
        )
    with pytest.raises(ValueError, match="strided layout"):
        _transcode_trellis(
            bitstreams.to_sparse(),
            block_scales,
            scale,
            block_size=256,
            group_size=256,
        )
