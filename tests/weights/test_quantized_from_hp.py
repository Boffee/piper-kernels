"""Tests for streaming QuantizedWeight inputs directly into ConvRot INT8 and Trellis from_hp."""

from __future__ import annotations

import math
from functools import partial

import pytest
import torch
import triton
from _triton_inspection import record_triton_launches
from torch._dynamo.testing import CompileCounterWithBackend
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
from torch.nn import functional as F  # noqa: N812

from piper_kernels.weights import (
    ConvRotInt8Tensor,
    ConvRotTrellisTensor,
    Fp8Tensor,
    Mxfp4Tensor,
    Mxfp8Tensor,
    QuantizedWeight,
)
from piper_kernels.weights.trellis import TrellisHessian, TrellisLayout
from piper_kernels.weights.trellis._encoder.dispatch import max_encode_chunk_rows

_BF16, _FP16, _FP32 = torch.bfloat16, torch.float16, torch.float32
_E4M3, _E5M2 = torch.float8_e4m3fn, torch.float8_e5m2
_E8M0 = torch.float8_e8m0fnu

_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
_nvidia = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="trellis encoding requires an NVIDIA GPU",
)

_E2M1_TABLE = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=_FP32,
)


def _make_int8(
    shape: tuple[int, ...],
    *,
    group_size: int = 64,
    dtype: torch.dtype = _BF16,
    device: str = "cpu",
    seed: int = 1,
    act_per_tensor_scale: torch.Tensor | None = None,
) -> ConvRotInt8Tensor:
    gen = torch.Generator().manual_seed(seed)
    hp = (torch.randn(shape, generator=gen, dtype=_FP32) * 0.25).to(dtype)
    return ConvRotInt8Tensor.from_hp(
        hp.to(device),
        group_size=group_size,
        act_per_tensor_scale=act_per_tensor_scale,
    )


def _make_fp8_blockwise(
    shape: tuple[int, ...],
    block_shape: tuple[int, int],
    *,
    fp8_dtype: torch.dtype = _E4M3,
    scale_dtype: torch.dtype = _FP32,
    logical_dtype: torch.dtype = _BF16,
    device: str = "cpu",
    seed: int = 2,
    explicit_block_shape: bool = True,
) -> Fp8Tensor:
    gen = torch.Generator().manual_seed(seed)
    wf = torch.randn(shape, generator=gen, dtype=_FP32) * 0.5
    max_val = 448.0 if fp8_dtype is _E4M3 else 57344.0
    batch, (rows, cols), (bm, bk) = wf.shape[:-2], (wf.shape[-2], wf.shape[-1]), block_shape
    sm, sk = math.ceil(rows / bm), math.ceil(cols / bk)
    padded = F.pad(wf, (0, sk * bk - cols, 0, sm * bm - rows))
    tiles = padded.reshape(*batch, sm, bm, sk, bk)
    scales = (tiles.abs().amax(dim=(-3, -1)).clamp_min(1e-6) / max_val).to(scale_dtype).contiguous()
    q = (
        (tiles / scales.float().unsqueeze(-2).unsqueeze(-1))
        .clamp(-max_val, max_val)
        .to(fp8_dtype)
        .reshape(*batch, sm * bm, sk * bk)[..., :rows, :cols]
        .contiguous()
    )
    return Fp8Tensor(
        q.to(device),
        scales.to(device),
        logical_dtype,
        block_shape=block_shape if explicit_block_shape else None,
    )


def _make_fp8_variants(
    shape: tuple[int, ...], *, device: str = "cpu", seed: int = 10
) -> list[tuple[str, Fp8Tensor]]:
    gen = torch.Generator().manual_seed(seed)
    rows = shape[-2]
    is_3d = len(shape) == 3
    q = (torch.randn(shape, generator=gen, dtype=_FP32) * 0.5).to(_E4M3).to(device)
    variants: list[tuple[str, Fp8Tensor]] = [
        ("global_scalar", Fp8Tensor(q, torch.tensor(0.05, dtype=_FP32, device=device), _BF16)),
        (
            "per_row_squeezed",
            Fp8Tensor(
                q,
                (torch.rand(shape[:-1], generator=gen, dtype=_FP32) * 0.05 + 0.01).to(device),
                _FP16,
            ),
        ),
        (
            "per_row_col1",
            Fp8Tensor(
                q,
                (torch.rand((*shape[:-1], 1), generator=gen, dtype=_BF16) * 0.05 + 0.01).to(device),
                _BF16,
            ),
        ),
        (
            "col_block_inferred",
            _make_fp8_blockwise(
                shape, (rows, 32), explicit_block_shape=False, device=device, seed=seed + 1
            ),
        ),
        (
            "col_block_explicit",
            _make_fp8_blockwise(
                shape, (rows, 48), explicit_block_shape=True, device=device, seed=seed + 2
            ),
        ),
        (
            "tiled_2d_explicit",
            _make_fp8_blockwise(
                shape,
                (5, 32),
                fp8_dtype=_E5M2,
                scale_dtype=_BF16,
                explicit_block_shape=True,
                device=device,
                seed=seed + 3,
            ),
        ),
        (
            "tiled_2d_inferred",
            _make_fp8_blockwise(
                shape,
                (4, 32),
                fp8_dtype=_E4M3,
                scale_dtype=_FP32,
                explicit_block_shape=False,
                device=device,
                seed=seed + 4,
            ),
        ),
        (
            "row_block_only",
            _make_fp8_blockwise(
                shape, (4, shape[-1]), explicit_block_shape=True, device=device, seed=seed + 5
            ),
        ),
    ]
    if is_3d:
        variants.append(
            (
                "per_slot_1d",
                Fp8Tensor(
                    q,
                    (torch.rand((shape[0],), generator=gen, dtype=_FP32) * 0.05 + 0.01).to(device),
                    _BF16,
                ),
            )
        )
        variants.append(
            (
                "per_slot_2d",
                Fp8Tensor(
                    q,
                    (torch.rand((shape[0], 1), generator=gen, dtype=_FP16) * 0.05 + 0.01).to(
                        device
                    ),
                    _FP32,
                ),
            )
        )
    return variants


def _ue8m0_scales(
    blocks: torch.Tensor, max_val: float, scale_dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    needed = (blocks.abs().amax(dim=-1) / max_val).clamp_min(math.ldexp(1.0, -126))
    exponents = (torch.ceil(torch.log2(needed)).to(torch.int32) + 127).clamp(1, 250)
    scales = torch.ldexp(torch.ones_like(needed), exponents - 127)
    u8 = exponents.to(torch.uint8).contiguous()
    return scales, (u8.view(_E8M0) if scale_dtype is _E8M0 else u8)


def _make_mxfp4(
    shape: tuple[int, ...],
    *,
    dtype: torch.dtype = _BF16,
    scale_dtype: torch.dtype = torch.uint8,
    device: str = "cpu",
    seed: int = 11,
) -> Mxfp4Tensor:
    gen = torch.Generator().manual_seed(seed)
    hp = torch.randn(shape, generator=gen, dtype=_FP32) * 0.5
    blocks = hp.reshape(*shape[:-1], shape[-1] // 32, 32)
    scales, enc_s = _ue8m0_scales(blocks, 6.0, scale_dtype)
    codes = ((blocks / scales.unsqueeze(-1)).unsqueeze(-1) - _E2M1_TABLE).abs().argmin(dim=-1)
    pairs = codes.reshape(*shape[:-1], shape[-1] // 2, 2).to(torch.uint8)
    packed = (pairs[..., 0] | (pairs[..., 1] << 4)).contiguous()
    return Mxfp4Tensor(packed.to(device), enc_s.to(device), dtype)


def _make_mxfp8(
    shape: tuple[int, ...],
    *,
    fp8_dtype: torch.dtype = _E4M3,
    dtype: torch.dtype = _BF16,
    scale_dtype: torch.dtype = _E8M0,
    device: str = "cpu",
    seed: int = 12,
) -> Mxfp8Tensor:
    gen = torch.Generator().manual_seed(seed)
    hp = torch.randn(shape, generator=gen, dtype=_FP32) * 0.5
    max_val = 448.0 if fp8_dtype is _E4M3 else 57344.0
    blocks = hp.reshape(*shape[:-1], shape[-1] // 32, 32)
    scales, enc_s = _ue8m0_scales(blocks, max_val, scale_dtype)
    q = (blocks / scales.unsqueeze(-1)).clamp(-max_val, max_val).to(fp8_dtype).reshape(shape)
    return Mxfp8Tensor(q.contiguous().to(device), enc_s.to(device), dtype)


def _make_trellis(
    shape: tuple[int, ...],
    *,
    block_size: int = 64,
    group_size: int = 64,
    variable: bool = False,
    dtype: torch.dtype = _BF16,
    device: str = "cpu",
    seed: int = 21,
) -> ConvRotTrellisTensor:
    gen = torch.Generator().manual_seed(seed)
    is_3d = len(shape) == 3
    num_slots = shape[0] if is_3d else 1
    rows, cols = shape[-2], shape[-1]
    blocks = cols // block_size
    block_scales = torch.randint(1, 64, (*shape[:-1], blocks), dtype=torch.uint8, generator=gen)
    scale = torch.rand((*shape[:-1], 1), dtype=_FP32, generator=gen) * 0.05 + 0.01
    if not variable:
        bpb = TrellisLayout.from_code_bits(block_size, 3.5).bytes_per_block
        bitstreams = torch.randint(
            0, 256, (*shape[:-1], blocks * bpb), dtype=torch.uint8, generator=gen
        )
        return ConvRotTrellisTensor(
            bitstreams.to(device),
            block_scales.to(device),
            scale.to(device),
            block_size,
            group_size,
            dtype,
        )
    rungs = (
        TrellisLayout.from_code_bits(block_size, 2.5).bytes_per_block,
        TrellisLayout.from_code_bits(block_size, 4.0).bytes_per_block,
        TrellisLayout.from_code_bits(block_size, 5.0).bytes_per_block,
    )
    widths = torch.tensor(
        [rungs[i % len(rungs)] for i in range(num_slots * rows)], dtype=torch.int32
    ).view(num_slots, rows)
    row_offsets = torch.zeros((num_slots, rows + 1), dtype=torch.int32)
    torch.cumsum(widths, dim=1, out=row_offsets[:, 1:])
    slot_bytes = row_offsets[:, -1].to(torch.int64) * blocks
    slot_offsets = torch.zeros((num_slots,), dtype=torch.int64)
    if num_slots > 1:
        torch.cumsum(slot_bytes[:-1], dim=0, out=slot_offsets[1:])
    total_bytes = int(slot_bytes.sum().item())
    bitstreams = torch.randint(0, 256, (total_bytes,), dtype=torch.uint8, generator=gen)
    return ConvRotTrellisTensor(
        bitstreams.to(device),
        block_scales.to(device),
        scale.to(device),
        block_size,
        group_size,
        dtype,
        row_offsets=(row_offsets if is_3d else row_offsets.squeeze(0)).to(device),
        slot_offsets=slot_offsets.to(device) if is_3d else None,
    )


def _wrap_outer_strided_slab(
    tensor: torch.Tensor, *, gap_elems: int, fill_value: float
) -> torch.Tensor:
    """Place each dim-0 slot inside a wider buffer whose trailing gap holds poisoned values."""
    slots = tensor.shape[0]
    inner = tensor[0].numel()
    stride0 = inner + gap_elems
    slab = torch.empty((slots, stride0), dtype=tensor.dtype, device=tensor.device)
    if tensor.is_floating_point():
        slab.fill_(fill_value)
    else:
        slab.fill_(int(fill_value))
    slab[:, :inner].copy_(tensor.reshape(slots, inner))
    return torch.as_strided(slab, tensor.shape, (stride0, *tensor.stride()[1:]))


def _assert_trellis_close(
    got: ConvRotTrellisTensor, ref: ConvRotTrellisTensor, *, check_dtype: bool = True
) -> None:
    assert got.shape == ref.shape
    if check_dtype:
        assert got.dtype is ref.dtype
    assert got.group_size == ref.group_size
    assert got.block_size == ref.block_size
    assert torch.equal(got.bitstreams, ref.bitstreams)
    assert torch.equal(got.block_scales, ref.block_scales)
    torch.testing.assert_close(got.scale, ref.scale, rtol=1e-6, atol=1e-9)
    if ref.row_offsets is None:
        assert got.row_offsets is None
        assert got.slot_offsets is None
    else:
        assert got.row_offsets is not None
        assert torch.equal(got.row_offsets, ref.row_offsets)
        if ref.slot_offsets is None:
            assert got.slot_offsets is None
        else:
            assert got.slot_offsets is not None
            assert torch.equal(got.slot_offsets, ref.slot_offsets)


def test_quantized_from_hp_validation_rejections_and_contracts() -> None:
    """Reject transposed, meta, invalid-rank, bad-act-scale, empty, and unknown sources."""
    i8_2d = _make_int8((8, 64), group_size=64, act_per_tensor_scale=torch.tensor(0.05))
    i8_3d = _make_int8((2, 8, 64), group_size=64)
    i8_5d = _make_int8((4, 64, 3, 3, 3), group_size=64)
    fp8_2d = _make_fp8_blockwise((8, 64), (4, 32))
    mx4_2d = _make_mxfp4((8, 64))
    mx8_2d = _make_mxfp8((8, 64))
    tr_2d = _make_trellis((8, 64), block_size=64, group_size=64, variable=True)

    for w in (i8_2d, fp8_2d, mx4_2d, mx8_2d, tr_2d):
        with pytest.raises(NotImplementedError, match="transposed"):
            ConvRotInt8Tensor.from_hp(w.t(), group_size=64)
        with pytest.raises(NotImplementedError, match="transposed"):
            ConvRotTrellisTensor.from_hp(w.t(), group_size=64, code_bits=3.5)
        meta_w = w.to("meta")
        with pytest.raises(ValueError, match="meta tensor"):
            ConvRotInt8Tensor.from_hp(meta_w, group_size=64)
        with pytest.raises(ValueError, match="meta tensor"):
            ConvRotTrellisTensor.from_hp(meta_w, group_size=64, code_bits=3.5)

    with pytest.raises(ValueError, match=r"ConvRot Trellis.*2-D or 3-D"):
        ConvRotTrellisTensor.from_hp(i8_5d, group_size=64, code_bits=3.5)
    with pytest.raises(ValueError, match=r"ConvRot Trellis.*meta tensor"):
        ConvRotTrellisTensor.from_hp(i8_2d.to("meta"), group_size=64, code_bits=3.5)
    with pytest.raises(ValueError, match="not divisible by group size"):
        ConvRotInt8Tensor.from_hp(_make_mxfp4((8, 32)), group_size=64)
    with pytest.raises(ValueError, match="3-D weights do not support act_per_tensor_scale"):
        ConvRotInt8Tensor.from_hp(i8_3d, group_size=64, act_per_tensor_scale=torch.tensor(0.1))
    with pytest.raises(ValueError, match="NVIDIA CUDA device"):
        ConvRotTrellisTensor.from_hp(i8_2d, group_size=64, code_bits=3.5)

    # 2-D act_per_tensor_scale is never silently inherited; explicit argument wins.
    re_i8 = ConvRotInt8Tensor.from_hp(i8_2d, group_size=64)
    assert re_i8.act_per_tensor_scale is None
    new_act = torch.tensor(0.12)
    re_i8_act = ConvRotInt8Tensor.from_hp(i8_2d, group_size=64, act_per_tensor_scale=new_act)
    assert re_i8_act.act_per_tensor_scale is new_act

    # Empty 2-D and 3-D (including num_slots == 0 varrow Trellis) sources produce empty outputs.
    empty_sources: tuple[QuantizedWeight, ...] = (
        _make_int8((0, 64), group_size=64),
        _make_int8((0, 8, 64), group_size=64),
        Fp8Tensor(
            torch.empty((0, 8, 64), dtype=_E4M3),
            torch.empty((0, 8, 1), dtype=_FP32),
            _BF16,
        ),
        Mxfp4Tensor(
            torch.empty((2, 0, 32), dtype=torch.uint8),
            torch.empty((2, 0, 2), dtype=torch.uint8),
            _BF16,
        ),
        Mxfp8Tensor(
            torch.empty((0, 8, 64), dtype=_E4M3),
            torch.empty((0, 8, 2), dtype=torch.uint8),
            _BF16,
        ),
        _make_trellis((0, 8, 64), block_size=64, group_size=64, variable=False),
        _make_trellis((0, 8, 64), block_size=64, group_size=64, variable=True),
    )
    for empty_w in empty_sources:
        assert ConvRotInt8Tensor.from_hp(empty_w, group_size=64).shape == empty_w.shape
        assert (
            ConvRotTrellisTensor.from_hp(empty_w, group_size=64, code_bits=3.5).shape
            == empty_w.shape
        )

    class _OtherWrapper(torch.Tensor):
        def __tensor_flatten__(self) -> tuple[list[str], dict[str, object]]:
            return [], {}

        @classmethod
        def __torch_dispatch__(cls, func, types, args=(), kwargs=None):  # type: ignore[no-untyped-def]
            if func is torch.ops.aten.detach.default:
                return args[0]
            return NotImplemented

    other = torch.Tensor._make_wrapper_subclass(_OtherWrapper, (4, 64), dtype=_BF16)
    with pytest.raises(TypeError, match=r"ConvRot INT8.*plain torch\.Tensor or QuantizedWeight"):
        ConvRotInt8Tensor.from_hp(other, group_size=64)
    with pytest.raises(TypeError, match=r"ConvRot Trellis.*plain torch\.Tensor or QuantizedWeight"):
        ConvRotTrellisTensor.from_hp(other, group_size=64, code_bits=3.5)


def test_quantized_from_hp_rejects_nonfinite_and_corrupt_cpu_slots() -> None:
    """Non-finite scales/payloads and corrupted CPU Trellis offsets fail closed."""
    i8_2d = _make_int8((8, 64), group_size=64)
    i8_5d = _make_int8((4, 64, 3, 3, 3), group_size=64)
    fp8_2d = _make_fp8_blockwise((8, 64), (4, 32))
    mx4_2d = _make_mxfp4((8, 64))
    mx8_2d = _make_mxfp8((8, 64))
    tr_2d = _make_trellis((8, 64), block_size=64, group_size=64, variable=True)

    for bad_val in (float("nan"), float("inf")):
        bad_i8 = ConvRotInt8Tensor(
            i8_2d.qdata.clone(), torch.full_like(i8_2d.scale, bad_val), 64, _BF16
        )
        for gs in (64, 16):
            with pytest.raises(ValueError, match="non-finite"):
                ConvRotInt8Tensor.from_hp(bad_i8, group_size=gs)
        bad_i8_5d = ConvRotInt8Tensor(
            i8_5d.qdata.clone(), torch.full_like(i8_5d.scale, bad_val), 64, _BF16
        )
        with pytest.raises(ValueError, match="non-finite"):
            ConvRotInt8Tensor.from_hp(bad_i8_5d, group_size=64)
        bad_fp8 = Fp8Tensor(
            fp8_2d.qdata.clone(), torch.full_like(fp8_2d.scale, bad_val), _BF16, (4, 32)
        )
        with pytest.raises(ValueError, match="non-finite"):
            ConvRotInt8Tensor.from_hp(bad_fp8, group_size=64)
        bad_tr = ConvRotTrellisTensor(
            tr_2d.bitstreams.clone(),
            tr_2d.block_scales.clone(),
            torch.full_like(tr_2d.scale, bad_val),
            64,
            64,
            _BF16,
            row_offsets=tr_2d.row_offsets.clone() if tr_2d.row_offsets is not None else None,
        )
        with pytest.raises(ValueError, match="non-finite"):
            ConvRotInt8Tensor.from_hp(bad_tr, group_size=64)

    bad_fp8_nan_q = fp8_2d.qdata.clone()
    bad_fp8_nan_q[0, 3] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        ConvRotInt8Tensor.from_hp(
            Fp8Tensor(bad_fp8_nan_q, torch.zeros_like(fp8_2d.scale), _BF16, (4, 32)),
            group_size=64,
        )
    bad_fp8_inf_q = torch.zeros((8, 64), dtype=_E5M2)
    bad_fp8_inf_q[2, 5] = float("inf")
    with pytest.raises(ValueError, match="non-finite"):
        ConvRotInt8Tensor.from_hp(
            Fp8Tensor(bad_fp8_inf_q, torch.tensor(0.0, dtype=_FP32), _BF16), group_size=64
        )

    bad_mx4_scale = mx4_2d.scale.clone()
    bad_mx4_scale[1, 0] = 0xFF
    with pytest.raises(ValueError, match="non-finite"):
        ConvRotInt8Tensor.from_hp(Mxfp4Tensor(mx4_2d.qdata, bad_mx4_scale, _BF16), group_size=64)
    bad_mx8_scale = mx8_2d.scale.view(torch.uint8).clone()
    bad_mx8_scale[0, 1] = 0xFF
    with pytest.raises(ValueError, match="non-finite"):
        ConvRotInt8Tensor.from_hp(
            Mxfp8Tensor(mx8_2d.qdata, bad_mx8_scale.view(_E8M0), _BF16), group_size=64
        )

    assert tr_2d.row_offsets is not None
    bad_ro = tr_2d.row_offsets.clone()
    bad_ro[-1] = bad_ro[-1] + 1000
    bad_tr_ro = ConvRotTrellisTensor(
        tr_2d.bitstreams, tr_2d.block_scales, tr_2d.scale, 64, 64, _BF16, row_offsets=bad_ro
    )
    with pytest.raises(ValueError, match="must be multiples of 4"):
        ConvRotInt8Tensor.from_hp(bad_tr_ro, group_size=64)
    short_tr = ConvRotTrellisTensor(
        tr_2d.bitstreams[:-4].contiguous(),
        tr_2d.block_scales,
        tr_2d.scale,
        64,
        64,
        _BF16,
        row_offsets=tr_2d.row_offsets,
    )
    with pytest.raises(ValueError, match="shorter than row_offsets"):
        ConvRotInt8Tensor.from_hp(short_tr, group_size=64)


def test_cpu_convrot_int8_from_hp_all_quantized_sources() -> None:
    """CPU ConvRotInt8Tensor.from_hp matches FP32 dequantize parity across ConvRot/FP8/MXFP."""
    for shape, dtype in (((12, 128), _BF16), ((3, 10, 128), _FP16), ((5, 64, 3, 3, 3), _FP32)):
        src_i8 = _make_int8(shape, group_size=64, dtype=dtype, seed=3)
        for target_gs in (64, 16):
            got = ConvRotInt8Tensor.from_hp(src_i8, group_size=target_gs)
            assert got.dtype is dtype
            assert got.group_size == target_gs
            if target_gs == 64:
                assert torch.equal(got.qdata, src_i8.qdata)
                torch.testing.assert_close(got.scale, src_i8.scale, rtol=1e-6, atol=1e-9)
            else:
                ref = ConvRotInt8Tensor.from_hp(src_i8.dequantize(_FP32), group_size=target_gs)
                assert torch.equal(got.qdata, ref.qdata)
                torch.testing.assert_close(got.scale, ref.scale, rtol=1e-6, atol=1e-9)

    for shape in ((12, 192), (3, 12, 192)):
        for name, src_fp8 in _make_fp8_variants(shape, device="cpu", seed=30):
            got = ConvRotInt8Tensor.from_hp(src_fp8, group_size=64)
            ref = ConvRotInt8Tensor.from_hp(src_fp8.dequantize(_FP32), group_size=64)
            assert got.dtype is src_fp8.dtype, name
            assert torch.equal(got.qdata, ref.qdata), name
            assert torch.equal(got.scale, ref.scale), name

    for shape in ((10, 128), (3, 8, 128)):
        for src_mx in (
            _make_mxfp4(shape, scale_dtype=torch.uint8, dtype=_BF16, seed=40),
            _make_mxfp4(shape, scale_dtype=_E8M0, dtype=_FP16, seed=41),
            _make_mxfp8(shape, fp8_dtype=_E4M3, scale_dtype=torch.uint8, dtype=_BF16, seed=42),
            _make_mxfp8(shape, fp8_dtype=_E5M2, scale_dtype=_E8M0, dtype=_FP32, seed=43),
        ):
            got = ConvRotInt8Tensor.from_hp(src_mx, group_size=64)
            ref = ConvRotInt8Tensor.from_hp(src_mx.dequantize(_FP32), group_size=64)
            assert got.dtype is src_mx.dtype
            assert torch.equal(got.qdata, ref.qdata)
            assert torch.equal(got.scale, ref.scale)


def test_cpu_convrot_int8_from_hp_trellis_sources() -> None:
    """CPU ConvRotInt8Tensor.from_hp handles 2-D/3-D uniform & variable-row Trellis sources."""
    for shape in ((8, 128), (2, 6, 128)):
        for variable in (False, True):
            src_tr = _make_trellis(shape, block_size=64, group_size=64, variable=variable, seed=50)
            for target_gs in (64, 16):
                got = ConvRotInt8Tensor.from_hp(src_tr, group_size=target_gs)
                ref = ConvRotInt8Tensor.from_hp(src_tr.dequantize(_FP32), group_size=target_gs)
                assert got.dtype is src_tr.dtype
                if target_gs == 64:
                    q_dec = src_tr.dequantize(_FP32)
                    got_dec = got.dequantize(_FP32)
                    assert (got_dec - q_dec).abs().max().item() < float(
                        got.scale.max().item()
                    ) * 1.5
                    torch.testing.assert_close(got.scale, ref.scale, rtol=1e-4, atol=1e-5)
                else:
                    assert torch.equal(got.qdata, ref.qdata)
                    assert torch.equal(got.scale, ref.scale)

    # 0-column uniform Trellis decodes/rotates cleanly without hitting bpb==0 layout error.
    empty_u = ConvRotTrellisTensor(
        torch.empty((8, 0), dtype=torch.uint8),
        torch.empty((8, 0), dtype=torch.uint8),
        torch.ones((8, 1), dtype=_FP32),
        64,
        64,
        _BF16,
    )
    rot_empty = empty_u._rotated_chunk_fp32(group_size=64, device=torch.device("cpu"))
    assert rot_empty.shape == (1, 8, 0)
    assert rot_empty.dtype is _FP32
    empty_i8 = ConvRotInt8Tensor.from_hp(empty_u, group_size=64)
    assert empty_i8.shape == (8, 0)
    assert torch.equal(empty_i8.scale, torch.full((8, 1), 1e-30))


@pytest.mark.gpu
@_gpu
def test_gpu_convrot_int8_from_hp_all_sources_devices_and_fast_paths() -> None:
    """GPU ConvRotInt8Tensor.from_hp streams all 5 formats, verifies fast paths, and skips gaps."""
    # Fast-path kernel inspection on CUDA -> CUDA.
    i8_cuda = _make_int8((16, 256), group_size=256, device="cuda", seed=60)
    got_same, same_launches = record_triton_launches(
        partial(ConvRotInt8Tensor.from_hp, i8_cuda, group_size=256)
    )
    assert not any("rotate" in name or "dequantize" in name for name in same_launches)
    assert torch.equal(got_same.qdata, i8_cuda.qdata)
    torch.testing.assert_close(got_same.scale, i8_cuda.scale, rtol=1e-6, atol=1e-9)

    got_diff, diff_launches = record_triton_launches(
        partial(ConvRotInt8Tensor.from_hp, i8_cuda, group_size=64)
    )
    assert any("convrot_int8_dequantize_groups" in name for name in diff_launches)
    assert any("convrot_rotate_groups" in name for name in diff_launches)
    ref_diff = ConvRotInt8Tensor.from_hp(i8_cuda.dequantize(_FP32), group_size=64)
    assert torch.equal(got_diff.qdata, ref_diff.qdata)
    assert torch.equal(got_diff.scale, ref_diff.scale)

    # Trellis -> INT8 same group_size skips rotate kernel and matches direct rotated re-quant.
    tr_cuda = _make_trellis((12, 256), block_size=64, group_size=256, variable=True, device="cuda")
    got_tr_same, tr_same_launches = record_triton_launches(
        partial(ConvRotInt8Tensor.from_hp, tr_cuda, group_size=256)
    )
    assert any("trellis_decode" in name for name in tr_same_launches)
    assert not any("convrot_rotate_groups" in name for name in tr_same_launches)
    transcoded_i8 = tr_cuda.transcode(ConvRotInt8Tensor)
    ref_tr_same = ConvRotInt8Tensor.from_hp(transcoded_i8, group_size=256)
    assert torch.equal(got_tr_same.qdata, ref_tr_same.qdata)
    assert torch.equal(got_tr_same.scale, ref_tr_same.scale)

    # CPU -> CUDA, CUDA -> CUDA, and CUDA -> CPU across all 5 formats (2-D & 3-D).
    sources_cpu: list[tuple[str, QuantizedWeight]] = [
        ("i8_2d", _make_int8((12, 192), group_size=64, seed=61)),
        ("i8_3d", _make_int8((3, 12, 192), group_size=64, seed=62)),
        ("i8_5d", _make_int8((4, 64, 3, 3, 3), group_size=64, seed=63)),
        ("fp8_2d_tiled", _make_fp8_blockwise((12, 192), (5, 32), seed=64)),
        ("fp8_3d_tiled", _make_fp8_blockwise((3, 12, 192), (5, 32), seed=65)),
        ("fp8_3d_scalar", _make_fp8_variants((3, 12, 192), seed=66)[0][1]),
        ("mx4_3d", _make_mxfp4((3, 10, 192), scale_dtype=_E8M0, seed=67)),
        ("mx8_3d", _make_mxfp8((3, 10, 192), fp8_dtype=_E5M2, seed=68)),
        ("tr_3d_u", _make_trellis((3, 10, 192), block_size=64, group_size=64, variable=False)),
        ("tr_3d_v", _make_trellis((3, 10, 192), block_size=64, group_size=64, variable=True)),
    ]
    for name, src_cpu in sources_cpu:
        src_gpu = src_cpu.to("cuda")
        for target_gs in (64, 16):
            ref_gpu = ConvRotInt8Tensor.from_hp(src_gpu.dequantize(_FP32), group_size=target_gs)
            ref_cpu = ConvRotInt8Tensor.from_hp(src_cpu, group_size=target_gs)
            got_c2g = ConvRotInt8Tensor.from_hp(src_cpu, group_size=target_gs, device="cuda")
            got_g2g = ConvRotInt8Tensor.from_hp(src_gpu, group_size=target_gs)
            got_g2c = ConvRotInt8Tensor.from_hp(src_gpu, group_size=target_gs, device="cpu")
            assert got_c2g.device.type == "cuda", name
            assert got_g2c.device.type == "cpu", name
            assert torch.equal(got_g2c.qdata, ref_cpu.qdata), (name, target_gs)
            assert torch.equal(got_g2c.scale, ref_cpu.scale), (name, target_gs)
            if not (name.startswith(("i8_", "tr_")) and target_gs == 64):
                assert torch.equal(got_c2g.qdata, ref_gpu.qdata), (name, target_gs)
                assert torch.equal(got_g2g.qdata, ref_gpu.qdata), (name, target_gs)
                torch.testing.assert_close(got_c2g.scale, ref_gpu.scale, rtol=1e-6, atol=1e-9)
            else:
                assert torch.equal(got_c2g.qdata, got_g2g.qdata), name
                torch.testing.assert_close(got_c2g.scale, got_g2g.scale, rtol=1e-6, atol=1e-9)


@pytest.mark.gpu
@_gpu
def test_gpu_convrot_int8_from_hp_outer_strided_slabs() -> None:
    """Outer-strided 3-D slabs with NaN/0xFF poisoned gaps stay isolated in INT8 from_hp."""
    i8_base = _make_int8((3, 8, 128), group_size=64, device="cuda", seed=70)
    i8_slab = ConvRotInt8Tensor(
        _wrap_outer_strided_slab(i8_base.qdata, gap_elems=128, fill_value=127),
        _wrap_outer_strided_slab(i8_base.scale, gap_elems=8, fill_value=float("nan")),
        64,
        _BF16,
    )
    for gs in (64, 16):
        got_s = ConvRotInt8Tensor.from_hp(i8_slab, group_size=gs)
        ref_s = ConvRotInt8Tensor.from_hp(i8_base, group_size=gs)
        assert torch.equal(got_s.qdata, ref_s.qdata)
        assert torch.equal(got_s.scale, ref_s.scale)

    mx4_base = _make_mxfp4((3, 8, 128), device="cuda", seed=71)
    mx4_slab = Mxfp4Tensor(
        _wrap_outer_strided_slab(mx4_base.qdata, gap_elems=64, fill_value=0xFF),
        _wrap_outer_strided_slab(mx4_base.scale, gap_elems=8, fill_value=0xFF),
        _BF16,
    )
    got_m = ConvRotInt8Tensor.from_hp(mx4_slab, group_size=64)
    ref_m = ConvRotInt8Tensor.from_hp(mx4_base, group_size=64)
    assert torch.equal(got_m.qdata, ref_m.qdata)
    assert torch.equal(got_m.scale, ref_m.scale)

    fp8_base = _make_fp8_blockwise((3, 10, 128), (5, 32), device="cuda", seed=72)
    fp8_slab = Fp8Tensor(
        _wrap_outer_strided_slab(fp8_base.qdata, gap_elems=128, fill_value=float("nan")),
        _wrap_outer_strided_slab(fp8_base.scale, gap_elems=8, fill_value=float("nan")),
        _BF16,
        block_shape=(5, 32),
    )
    got_f = ConvRotInt8Tensor.from_hp(fp8_slab, group_size=64)
    ref_f = ConvRotInt8Tensor.from_hp(fp8_base, group_size=64)
    assert torch.equal(got_f.qdata, ref_f.qdata)
    assert torch.equal(got_f.scale, ref_f.scale)

    mx8_base = _make_mxfp8((3, 8, 128), device="cuda", seed=73)
    mx8_slab = Mxfp8Tensor(
        _wrap_outer_strided_slab(mx8_base.qdata, gap_elems=128, fill_value=float("nan")),
        _wrap_outer_strided_slab(mx8_base.scale.view(torch.uint8), gap_elems=8, fill_value=0xFF),
        _BF16,
    )
    got_m8 = ConvRotInt8Tensor.from_hp(mx8_slab, group_size=64)
    ref_m8 = ConvRotInt8Tensor.from_hp(mx8_base, group_size=64)
    assert torch.equal(got_m8.qdata, ref_m8.qdata)
    assert torch.equal(got_m8.scale, ref_m8.scale)


@pytest.mark.gpu
@_gpu
def test_gpu_convrot_int8_from_hp_trellis_slabs_and_offset_edge_cases() -> None:
    """Uniform/varrow Trellis slabs, non-zero row_offsets[0], and reordered gapped slot_offsets."""
    tr_u_base = _make_trellis(
        (3, 8, 128), block_size=64, group_size=64, variable=False, device="cuda"
    )
    tr_u_slab = ConvRotTrellisTensor(
        _wrap_outer_strided_slab(tr_u_base.bitstreams, gap_elems=64, fill_value=0xAA),
        _wrap_outer_strided_slab(tr_u_base.block_scales, gap_elems=8, fill_value=63),
        _wrap_outer_strided_slab(tr_u_base.scale, gap_elems=8, fill_value=float("nan")),
        64,
        64,
        _BF16,
    )
    for gs in (64, 16):
        got_tu = ConvRotInt8Tensor.from_hp(tr_u_slab, group_size=gs)
        ref_tu = ConvRotInt8Tensor.from_hp(tr_u_base, group_size=gs)
        assert torch.equal(got_tu.qdata, ref_tu.qdata)
        assert torch.equal(got_tu.scale, ref_tu.scale)

    tr_v2 = _make_trellis((8, 128), block_size=64, group_size=64, variable=True, device="cpu")
    assert tr_v2.row_offsets is not None
    shifted_v2 = ConvRotTrellisTensor(
        tr_v2.bitstreams,
        tr_v2.block_scales,
        tr_v2.scale,
        64,
        64,
        _BF16,
        row_offsets=tr_v2.row_offsets + 16,
    )
    assert torch.equal(
        ConvRotInt8Tensor.from_hp(shifted_v2, group_size=64, device="cuda").qdata,
        ConvRotInt8Tensor.from_hp(tr_v2, group_size=64, device="cuda").qdata,
    )

    tr_v3 = _make_trellis((3, 8, 128), block_size=64, group_size=64, variable=True, device="cpu")
    assert tr_v3.row_offsets is not None
    assert tr_v3.slot_offsets is not None
    blocks = 128 // 64
    gap = torch.full((32,), 0xFF, dtype=torch.uint8)
    slot_lens = (tr_v3.row_offsets[:, -1].to(torch.int64) * blocks).tolist()
    # Reorder slots [2, 0, 1] with poisoned gaps between them.
    order = (2, 0, 1)
    chunks: list[torch.Tensor] = []
    new_so = [0, 0, 0]
    cursor = 0
    for s_idx in order:
        new_so[s_idx] = cursor
        old_off = int(tr_v3.slot_offsets[s_idx].item())
        chunks.append(tr_v3.bitstreams[old_off : old_off + slot_lens[s_idx]])
        cursor += slot_lens[s_idx]
        chunks.append(gap)
        cursor += gap.numel()
    gapped_v3 = ConvRotTrellisTensor(
        torch.cat(chunks),
        tr_v3.block_scales,
        tr_v3.scale,
        64,
        64,
        _BF16,
        row_offsets=tr_v3.row_offsets,
        slot_offsets=torch.tensor(new_so, dtype=torch.int64),
    )
    for src_dev, dst_dev in (("cpu", "cuda"), ("cuda", "cuda")):
        g_src = gapped_v3 if src_dev == "cpu" else gapped_v3.to("cuda")
        r_src = tr_v3 if src_dev == "cpu" else tr_v3.to("cuda")
        got_gv = ConvRotInt8Tensor.from_hp(g_src, group_size=64, device=dst_dev)
        ref_gv = ConvRotInt8Tensor.from_hp(r_src, group_size=64, device=dst_dev)
        assert torch.equal(got_gv.qdata, ref_gv.qdata)
        assert torch.equal(got_gv.scale, ref_gv.scale)


def test_convrot_int8_from_hp_fake_tensors_in_and_out_of_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FakeTensor-backed QuantizedWeights work inside/outside FakeTensorMode, even without CUDA."""
    with FakeTensorMode():
        fake_sources: tuple[QuantizedWeight, ...] = (
            ConvRotInt8Tensor(
                torch.empty((8, 128), dtype=torch.int8),
                torch.empty((8, 1), dtype=_FP32),
                64,
                _BF16,
            ),
            ConvRotInt8Tensor(
                torch.empty((4, 3, 3, 3, 64), dtype=torch.int8),
                torch.empty((4, 1), dtype=_FP32),
                64,
                _BF16,
            ),
            Fp8Tensor(
                torch.empty((8, 128), dtype=_E4M3),
                torch.empty((2, 4), dtype=_FP32),
                _BF16,
                block_shape=(4, 32),
            ),
            Mxfp4Tensor(
                torch.empty((8, 64), dtype=torch.uint8),
                torch.empty((8, 4), dtype=torch.uint8),
                _BF16,
            ),
            Mxfp8Tensor(
                torch.empty((8, 128), dtype=_E4M3),
                torch.empty((8, 4), dtype=_E8M0),
                _BF16,
            ),
            ConvRotTrellisTensor(
                torch.empty((8, 2 * 28), dtype=torch.uint8),
                torch.empty((8, 2), dtype=torch.uint8),
                torch.empty((8, 1), dtype=_FP32),
                64,
                64,
                _BF16,
            ),
            ConvRotTrellisTensor(
                torch.empty((2 * 8 * 2 * 28,), dtype=torch.uint8),
                torch.empty((2, 8, 2), dtype=torch.uint8),
                torch.empty((2, 8, 1), dtype=_FP32),
                64,
                64,
                _BF16,
                row_offsets=torch.empty((2, 9), dtype=torch.int32),
                slot_offsets=torch.empty((2,), dtype=torch.int64),
            ),
            Mxfp4Tensor(
                torch.empty((0, 64), dtype=torch.uint8),
                torch.empty((0, 4), dtype=torch.uint8),
                _BF16,
            ),
        )
        for src in fake_sources:
            out_in = ConvRotInt8Tensor.from_hp(src, group_size=64, device="cuda")
            assert isinstance(out_in.qdata, FakeTensor)
            assert isinstance(out_in.scale, FakeTensor)
            assert out_in.device.type == "cuda"
            assert out_in.qdata.shape == ((4, 3, 3, 3, 64) if src.ndim == 5 else src.shape)
            assert out_in.scale.shape == ((4, 1) if src.ndim == 5 else (*src.shape[:-1], 1))

    # Standalone FakeTensors (including empty) work outside FakeTensorMode even on CPU-only hosts.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    for src in fake_sources:
        out_ext = ConvRotInt8Tensor.from_hp(src, group_size=64, device="cuda")
        assert isinstance(out_ext.qdata, FakeTensor)
        assert isinstance(out_ext.scale, FakeTensor)
        assert out_ext.device.type == "cuda"
        assert out_ext.qdata.shape == ((4, 3, 3, 3, 64) if src.ndim == 5 else src.shape)
        assert out_ext.scale.shape == ((4, 1) if src.ndim == 5 else (*src.shape[:-1], 1))


@pytest.mark.gpu
@_gpu
def test_gpu_convrot_int8_from_hp_bounded_vram_and_compile() -> None:
    """Large CPU quantized weights stream within bounded VRAM, and compile stays single-frame."""
    # Warm up kernels.
    _ = ConvRotInt8Tensor.from_hp(_make_mxfp4((64, 256)), group_size=256, device="cuda")
    rows, cols = 16384, 2048  # 64 MiB BF16, 128 MiB FP32; output INT8 is 32 MiB.
    mx4_big = _make_mxfp4((rows, cols), device="cpu", seed=75)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    q_out = ConvRotInt8Tensor.from_hp(mx4_big, group_size=256, device="cuda")
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    # 32 MiB output + ~16 MiB FP32 chunk scratch (far below 64 MiB BF16 + 32 MiB output).
    assert peak < 68 * 1024 * 1024
    ref_tail = ConvRotInt8Tensor.from_hp(
        Mxfp4Tensor(mx4_big.qdata[-16:].cuda(), mx4_big.scale[-16:].cuda(), _BF16).dequantize(
            _FP32
        ),
        group_size=256,
    )
    assert torch.equal(q_out.qdata[-16:], ref_tail.qdata)
    assert torch.equal(q_out.scale[-16:], ref_tail.scale)
    del q_out, mx4_big

    # Multi-chunk unaligned FP8 (128x128 with cols=6144 -> chunk_rows=682, 682 % 128 != 0)
    # and multi-chunk variable-row Trellis -> ConvRotInt8Tensor parity.
    fp8_mc = _make_fp8_blockwise((900, 6144), (128, 128), device="cpu", seed=76)
    got_fp8_mc = ConvRotInt8Tensor.from_hp(fp8_mc, group_size=256, device="cuda")
    ref_fp8_mc = ConvRotInt8Tensor.from_hp(fp8_mc.to("cuda").dequantize(_FP32), group_size=256)
    assert torch.equal(got_fp8_mc.qdata, ref_fp8_mc.qdata)
    torch.testing.assert_close(got_fp8_mc.scale, ref_fp8_mc.scale, rtol=1e-6, atol=1e-9)
    del fp8_mc, got_fp8_mc, ref_fp8_mc

    tr_mc = _make_trellis((1200, 4096), block_size=256, group_size=256, variable=True, device="cpu")
    got_tr_mc = ConvRotInt8Tensor.from_hp(tr_mc, group_size=256, device="cuda")
    ref_tr_mc = ConvRotInt8Tensor.from_hp(tr_mc.to("cuda"), group_size=256)
    assert torch.equal(got_tr_mc.qdata, ref_tr_mc.qdata)
    assert torch.equal(got_tr_mc.scale, ref_tr_mc.scale)
    del tr_mc, got_tr_mc, ref_tr_mc

    # torch.compile(fullgraph=True, dynamic=True) across quantized sources.
    def _quant(w: torch.Tensor, gs: int) -> tuple[torch.Tensor, torch.Tensor]:
        out = ConvRotInt8Tensor.from_hp(w, group_size=gs, device="cuda")
        return out.qdata, out.scale

    for pair, gs in (
        (
            (
                _make_int8((16, 128), group_size=64, device="cuda", seed=80),
                _make_int8((24, 128), group_size=64, device="cuda", seed=81),
            ),
            64,
        ),
        (
            (
                _make_int8((16, 128), group_size=64, device="cuda", seed=80),
                _make_int8((24, 128), group_size=64, device="cuda", seed=81),
            ),
            16,
        ),
        (
            (
                _make_mxfp4((16, 128), device="cuda", seed=82),
                _make_mxfp4((24, 128), device="cuda", seed=83),
            ),
            64,
        ),
        (
            (
                _make_mxfp8((16, 128), device="cuda", seed=86),
                _make_mxfp8((24, 128), device="cuda", seed=87),
            ),
            64,
        ),
        (
            (
                _make_fp8_blockwise((20, 128), (4, 32), device="cuda", seed=84),
                _make_fp8_blockwise((28, 128), (4, 32), device="cuda", seed=85),
            ),
            64,
        ),
        (
            (
                _make_trellis(
                    (16, 128), block_size=64, group_size=64, variable=False, device="cuda"
                ),
                _make_trellis(
                    (24, 128), block_size=64, group_size=64, variable=False, device="cuda"
                ),
            ),
            64,
        ),
        (
            (
                _make_trellis(
                    (16, 128), block_size=64, group_size=64, variable=True, device="cuda"
                ),
                _make_trellis(
                    (24, 128), block_size=64, group_size=64, variable=True, device="cuda"
                ),
            ),
            64,
        ),
    ):
        torch.compiler.reset()
        ctr = CompileCounterWithBackend("aot_eager")
        compiled = torch.compile(_quant, backend=ctr, fullgraph=True, dynamic=True)
        for w in pair:
            cq, cs = compiled(w, gs)
            ref = ConvRotInt8Tensor.from_hp(w, group_size=gs)
            assert torch.equal(cq, ref.qdata)
            torch.testing.assert_close(cs, ref.scale, rtol=1e-6, atol=1e-9)
        assert ctr.frame_count == 1


@pytest.mark.gpu
@_nvidia
def test_trellis_from_hp_convrot_int8_fast_path_re_rotation_and_hessian() -> None:
    """Issue #972: ConvRotInt8Tensor -> ConvRotTrellisTensor fast path, re-rotation, and LDLQ."""
    # 1. Same group_size skips both dequantize and rotate kernels (2-D & 3-D, CPU & CUDA).
    i8_2d_cpu = _make_int8((16, 512), group_size=256, dtype=_BF16, seed=101)
    i8_2d_gpu = i8_2d_cpu.to("cuda")
    got_gpu, launches_same = record_triton_launches(
        partial(ConvRotTrellisTensor.from_hp, i8_2d_gpu, group_size=256, code_bits=4.0)
    )
    assert not any("convrot_int8_dequantize_groups" in name for name in launches_same)
    assert not any("convrot_rotate_groups" in name for name in launches_same)

    got_cpu_stream = ConvRotTrellisTensor.from_hp(
        i8_2d_cpu, group_size=256, code_bits=4.0, device="cuda"
    )
    _assert_trellis_close(got_cpu_stream, got_gpu)
    # Encoded result closely matches the exact FP32 logical weight of the INT8 source.
    ref_fp32 = i8_2d_gpu.dequantize(_FP32)
    err = (got_gpu.dequantize(_FP32) - ref_fp32).pow(2).mean()
    sig = ref_fp32.pow(2).mean()
    assert 10.0 * math.log10(float(sig / err)) > 22.0

    # 2. Different group_size streams chunk dequantize + re-rotation bit-identically to FP32 ref.
    got_diff, launches_diff = record_triton_launches(
        partial(ConvRotTrellisTensor.from_hp, i8_2d_gpu, group_size=64, code_bits=3.5)
    )
    assert any("convrot_int8_dequantize_groups" in name for name in launches_diff)
    assert any("convrot_rotate_groups" in name for name in launches_diff)
    ref_diff = ConvRotTrellisTensor.from_hp(ref_fp32, group_size=64, code_bits=3.5)
    assert got_diff.dtype is _BF16
    _assert_trellis_close(got_diff, ref_diff, check_dtype=False)
    got_diff_cpu = ConvRotTrellisTensor.from_hp(
        i8_2d_cpu, group_size=64, code_bits=3.5, device="cuda"
    )
    assert got_diff_cpu.dtype is _BF16
    _assert_trellis_close(got_diff_cpu, ref_diff, check_dtype=False)

    # 3. 3-D MoE bank (including outer-strided slab with NaN gap) + per-slot & pre-factored Hessian.
    i8_3d_cpu = _make_int8((4, 16, 512), group_size=256, dtype=_BF16, seed=102)
    i8_3d_gpu = i8_3d_cpu.to("cuda")
    i8_3d_slab = ConvRotInt8Tensor(
        _wrap_outer_strided_slab(i8_3d_gpu.qdata, gap_elems=256, fill_value=127),
        _wrap_outer_strided_slab(i8_3d_gpu.scale, gap_elems=8, fill_value=float("nan")),
        256,
        _BF16,
    )
    gen = torch.Generator().manual_seed(103)
    x = torch.randn((4, 256, 512), generator=gen, dtype=_FP32).cuda()
    h_3d = torch.matmul(x.transpose(-1, -2), x) / 256.0
    h_2d = h_3d[0]
    th_2d = TrellisHessian.from_hessian(h_2d, group_size=256)

    for hess in (None, h_2d, th_2d, h_3d):
        enc_gpu = ConvRotTrellisTensor.from_hp(
            i8_3d_gpu, group_size=256, code_bits=3.5, hessian=hess
        )
        enc_cpu = ConvRotTrellisTensor.from_hp(
            i8_3d_cpu, group_size=256, code_bits=3.5, hessian=hess, device="cuda"
        )
        enc_slab = ConvRotTrellisTensor.from_hp(
            i8_3d_slab, group_size=256, code_bits=3.5, hessian=hess
        )
        _assert_trellis_close(enc_cpu, enc_gpu)
        _assert_trellis_close(enc_slab, enc_gpu)

    # 4. Different group_size + 3-D per-slot Hessian parity against FP32 dequantize.
    enc_3d_diff = ConvRotTrellisTensor.from_hp(
        i8_3d_cpu, group_size=64, code_bits=3.5, hessian=h_3d, device="cuda"
    )
    ref_3d_diff = ConvRotTrellisTensor.from_hp(
        i8_3d_gpu.dequantize(_FP32), group_size=64, code_bits=3.5, hessian=h_3d
    )
    assert enc_3d_diff.dtype is _BF16
    _assert_trellis_close(enc_3d_diff, ref_3d_diff, check_dtype=False)


@pytest.mark.gpu
@_nvidia
def test_trellis_from_hp_all_quantized_sources_and_mixed_rate_multichunk() -> None:
    """Fp8, Mxfp4, Mxfp8, and Trellis (uniform & varrow) stream into Trellis from_hp cleanly."""
    # 1. All formats (2-D & 3-D, CPU -> CUDA and CUDA -> CUDA) parity vs FP32 dequantize.
    sources: list[tuple[str, QuantizedWeight, int]] = [
        ("fp8_2d_tiled", _make_fp8_blockwise((12, 512), (5, 32), seed=110), 256),
        ("fp8_3d_tiled", _make_fp8_blockwise((3, 12, 512), (5, 32), seed=111), 256),
        ("fp8_3d_scalar", _make_fp8_variants((3, 8, 512), seed=112)[0][1], 256),
        ("mx4_2d", _make_mxfp4((12, 512), scale_dtype=_E8M0, seed=113), 256),
        ("mx4_3d", _make_mxfp4((3, 8, 512), scale_dtype=torch.uint8, seed=114), 256),
        ("mx8_3d", _make_mxfp8((3, 8, 512), fp8_dtype=_E5M2, seed=115), 256),
        (
            "tr_2d_u_diff",
            _make_trellis((12, 512), block_size=256, group_size=64, variable=False, seed=116),
            256,
        ),
        (
            "tr_3d_v_diff",
            _make_trellis((3, 8, 512), block_size=64, group_size=64, variable=True, seed=117),
            256,
        ),
    ]
    for name, src_cpu, gs in sources:
        src_gpu = src_cpu.to("cuda")
        ref = ConvRotTrellisTensor.from_hp(src_gpu.dequantize(_FP32), group_size=gs, code_bits=3.5)
        got_c2g = ConvRotTrellisTensor.from_hp(src_cpu, group_size=gs, code_bits=3.5, device="cuda")
        got_g2g = ConvRotTrellisTensor.from_hp(src_gpu, group_size=gs, code_bits=3.5)
        assert got_c2g.dtype is src_cpu.dtype, name
        assert got_g2g.dtype is src_cpu.dtype, name
        _assert_trellis_close(got_c2g, ref, check_dtype=False)
        _assert_trellis_close(got_g2g, ref, check_dtype=False)

    # 2. Trellis -> Trellis same group_size skips rotate kernel and matches CPU->CUDA vs CUDA->CUDA.
    for variable in (False, True):
        tr_src_cpu = _make_trellis(
            (2, 10, 512), block_size=256, group_size=256, variable=variable, seed=118
        )
        tr_src_gpu = tr_src_cpu.to("cuda")
        got_g, launches = record_triton_launches(
            partial(ConvRotTrellisTensor.from_hp, tr_src_gpu, group_size=256, code_bits=3.0)
        )
        assert not any("convrot_rotate_groups" in name for name in launches)
        got_c = ConvRotTrellisTensor.from_hp(
            tr_src_cpu, group_size=256, code_bits=3.0, device="cuda"
        )
        _assert_trellis_close(got_c, got_g)


@pytest.mark.gpu
@_nvidia
def test_trellis_from_hp_mixed_rate_multichunk_and_nonfinite_rejections() -> None:
    """2-D & 3-D multi-chunk mixed-rate gathers and non-finite rejections on CUDA Trellis."""
    cols = 4096
    chunk_rows = max_encode_chunk_rows(cols, has_feedback=False)
    mc_rows = chunk_rows + 16
    rates = torch.tensor(
        [2.5 if i % 3 == 0 else (3.5 if i % 3 == 1 else 4.5) for i in range(mc_rows)],
        dtype=_FP32,
    )
    for name, src_cpu in (
        ("i8_same", _make_int8((mc_rows, cols), group_size=256, seed=120)),
        ("fp8_tiled", _make_fp8_blockwise((mc_rows, cols), (7, 64), seed=121)),
        ("mx4", _make_mxfp4((mc_rows, cols), seed=122)),
        (
            "tr_varrow",
            _make_trellis((mc_rows, cols), block_size=256, group_size=256, variable=True, seed=123),
        ),
    ):
        enc_c2g = ConvRotTrellisTensor.from_hp(
            src_cpu, group_size=256, code_bits=rates, device="cuda"
        )
        enc_g2g = ConvRotTrellisTensor.from_hp(src_cpu.to("cuda"), group_size=256, code_bits=rates)
        _assert_trellis_close(enc_c2g, enc_g2g)
        if name in ("fp8_tiled", "mx4"):
            # Spot-check tail rows crossing the chunk boundary against standalone FP32 encoding.
            blocks = cols // 256
            assert enc_c2g.row_offsets is not None
            tail_ids = [chunk_rows - 2, chunk_rows + 3, mc_rows - 1]
            tail_fp32 = src_cpu.dequantize(_FP32)[tail_ids].cuda()
            tail_ref = ConvRotTrellisTensor.from_hp(
                tail_fp32, group_size=256, code_bits=rates[tail_ids]
            )
            assert tail_ref.row_offsets is not None
            for pos, row_i in enumerate(tail_ids):
                b0 = int(enc_c2g.row_offsets[row_i].item()) * blocks
                b1 = int(enc_c2g.row_offsets[row_i + 1].item()) * blocks
                r0 = int(tail_ref.row_offsets[pos].item()) * blocks
                r1 = int(tail_ref.row_offsets[pos + 1].item()) * blocks
                assert torch.equal(enc_c2g.bitstreams[b0:b1], tail_ref.bitstreams[r0:r1]), name
                assert torch.equal(enc_c2g.block_scales[row_i], tail_ref.block_scales[pos]), name

    # 3b. 3-D multi-chunk mixed-rate encoding (num_slots > 1, rows > chunk_rows).
    mc3_rows = chunk_rows + 8
    rates_3d = torch.tensor(
        [2.5 if i % 2 == 0 else 4.0 for i in range(2 * mc3_rows)], dtype=_FP32
    ).view(2, mc3_rows)
    for src3_cpu in (
        _make_int8((2, mc3_rows, cols), group_size=256, seed=124),
        _make_trellis((2, mc3_rows, cols), block_size=256, group_size=256, variable=False, seed=12),
        _make_trellis((2, mc3_rows, cols), block_size=256, group_size=256, variable=True, seed=13),
    ):
        enc3_c2g = ConvRotTrellisTensor.from_hp(
            src3_cpu, group_size=256, code_bits=rates_3d, device="cuda"
        )
        enc3_g2g = ConvRotTrellisTensor.from_hp(
            src3_cpu.to("cuda"), group_size=256, code_bits=rates_3d
        )
        _assert_trellis_close(enc3_c2g, enc3_g2g)
        del enc3_c2g, enc3_g2g
    del src3_cpu

    # 4. Non-finite quantized sources fail closed on CUDA Trellis from_hp across all formats.
    bad_i8 = _make_int8((8, 512), group_size=256, device="cuda", seed=125)
    bad_i8.scale[3, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        ConvRotTrellisTensor.from_hp(bad_i8, group_size=256, code_bits=3.5)

    bad_fp8 = _make_fp8_blockwise((8, 512), (4, 32), device="cuda", seed=127)
    bad_fp8.qdata[1, 5] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        ConvRotTrellisTensor.from_hp(bad_fp8, group_size=256, code_bits=3.5)

    bad_mx4 = _make_mxfp4((8, 512), device="cuda", seed=126)
    bad_mx4.scale[2, 1] = 0xFF
    with pytest.raises(ValueError, match="finite"):
        ConvRotTrellisTensor.from_hp(bad_mx4, group_size=256, code_bits=3.5)

    bad_mx8 = _make_mxfp8((8, 512), scale_dtype=torch.uint8, device="cuda", seed=128)
    bad_mx8.scale[0, 3] = 0xFF
    with pytest.raises(ValueError, match="finite"):
        ConvRotTrellisTensor.from_hp(bad_mx8, group_size=256, code_bits=3.5)

    bad_tr = _make_trellis((8, 512), block_size=256, group_size=256, variable=True, device="cuda")
    bad_tr.scale[4, 0] = float("inf")
    with pytest.raises(ValueError, match="finite"):
        ConvRotTrellisTensor.from_hp(bad_tr, group_size=256, code_bits=3.5)


@pytest.mark.gpu
@_nvidia
def test_trellis_from_hp_3d_convrot_int8_streams_without_full_bf16_vram() -> None:
    """Streaming a 3-D CPU ConvRotInt8Tensor MoE bank keeps peak VRAM bounded (issue #972)."""
    # Warm up encoder kernels.
    _ = ConvRotTrellisTensor.from_hp(
        _make_int8((2, 32, 512), group_size=256, seed=130),
        group_size=256,
        code_bits=3.5,
        device="cuda",
    )

    # Measure peak VRAM growth when doubling a 3-D MoE bank from 128 -> 256 slots (64 -> 128 MiB
    # BF16, 128 -> 256 MiB FP32). Streaming keeps encoder workspace O(chunk), so peak growth is
    # only the ~15 MiB Trellis output delta rather than +64 MiB BF16 / +128 MiB FP32.
    def _measure_peak(bank: ConvRotInt8Tensor) -> tuple[ConvRotTrellisTensor, int]:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        out = ConvRotTrellisTensor.from_hp(bank, group_size=256, code_bits=3.5, device="cuda")
        torch.cuda.synchronize()
        return out, torch.cuda.max_memory_allocated() - base

    i8_256 = _make_int8((256, 512, 512), group_size=256, dtype=_BF16, device="cpu", seed=131)
    i8_128 = ConvRotInt8Tensor(i8_256.qdata[:128], i8_256.scale[:128], 256, _BF16)
    enc_128, peak_128 = _measure_peak(i8_128)
    del enc_128
    enc, peak_256 = _measure_peak(i8_256)
    assert enc.shape == (256, 512, 512)
    assert enc.device.type == "cuda"
    assert peak_256 - peak_128 < 24 * 1024 * 1024
    # Spot-check first and last slot against standalone encoding.
    for slot in (0, 255):
        slot_i8 = ConvRotInt8Tensor(
            i8_256.qdata[slot].cuda(), i8_256.scale[slot].cuda(), 256, _BF16
        )
        ref = ConvRotTrellisTensor.from_hp(slot_i8, group_size=256, code_bits=3.5)
        assert torch.equal(enc.bitstreams[slot], ref.bitstreams)
        assert torch.equal(enc.block_scales[slot], ref.block_scales)
        torch.testing.assert_close(enc.scale[slot], ref.scale, rtol=1e-6, atol=1e-9)


@pytest.mark.gpu
@_gpu
def test_trellis_chunk_decode_fails_closed_without_triton_driver(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ConvRotTrellisTensor sources fail closed without Triton, and 2-D embedding uses zero-copy."""
    tr_u_gpu = _make_trellis((8, 128), block_size=64, group_size=64, variable=False, device="cuda")
    emb_out, emb_launches = record_triton_launches(
        partial(F.embedding, torch.tensor([0, 3, 3, 7], device="cuda"), tr_u_gpu)
    )
    assert emb_out.shape == (4, 128)
    assert any("trellis_decode_int8_kernel" in name for name in emb_launches)
    assert not any("trellis_decode_slots_int8_kernel" in name for name in emb_launches)

    tr_cpu = _make_trellis((8, 128), block_size=64, group_size=64, variable=True, seed=140)
    tr_gpu = tr_cpu.to("cuda")
    monkeypatch.setattr(triton.runtime, "driver", None)
    with pytest.raises(ValueError, match="supported Triton accelerator"):
        ConvRotInt8Tensor.from_hp(tr_gpu, group_size=64)
    with pytest.raises(ValueError, match="supported Triton accelerator"):
        ConvRotInt8Tensor.from_hp(tr_cpu, group_size=64, device="cuda")
