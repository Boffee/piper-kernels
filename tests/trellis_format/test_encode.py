"""Tests for trellis encoding."""

from __future__ import annotations

from typing import Any

import pytest
import torch
import torch.nn.functional as F  # noqa: N812
from _oracles import rotate_groups
from _trellis_fixtures import decode_trellis_to_int8
from torch.testing import assert_close
from torch.utils._python_dispatch import TorchDispatchMode

from piper_kernels.ops import moe_ffn
from piper_kernels.weights import ConvRotInt8Tensor, ConvRotTrellisTensor
from piper_kernels.weights.trellis import (
    TrellisHessian,
    TrellisLayout,
    resolve_block_size,
    supported_code_bits,
)
from piper_kernels.weights.trellis._encoder.dispatch import (
    EncodeTargets,
    encode_chunk,
    max_encode_chunk_rows,
    pack_states_into,
    refit_block_scale_schur,
)
from piper_kernels.weights.trellis._reference import compute_code_numerators, compute_states
from trellis_format._encoding_vectors import ENCODER_VECTORS, EncoderVector, build_rows

type _T = torch.Tensor
type _W = ConvRotTrellisTensor

_nvidia = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="trellis encoding requires an NVIDIA GPU",
)
_gpu = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="requires a CUDA or ROCm GPU",
)
_SMALL_PACK_PAIRS = ((128, 128), (128, 576), (64, 64), (64, 288), (32, 32), (16, 32), (16, 96))
_CPU_PACK_LAYOUTS = [
    TrellisLayout(*p) for p in (*((256, b) for b in (256, 384, 512, 640, 1152)), *_SMALL_PACK_PAIRS)
]
_GPU_PACK_LAYOUTS = [
    TrellisLayout(*p) for p in (*((256, 256 + 128 * k) for k in range(11)), *_SMALL_PACK_PAIRS)
]


def _sqnr_db(ref: _T, approx: _T) -> float:
    noise = (ref.double() - approx.double()).square().sum()
    return float(10 * torch.log10(ref.double().square().sum() / noise))


def _randn_w(
    shape: tuple[int, ...],
    seed: int,
    scale: float = 0.02,
    gen_dtype: torch.dtype = torch.float32,
    out_dtype: torch.dtype | None = None,
) -> _T:
    gen = torch.Generator().manual_seed(seed)
    t = (torch.randn(shape, generator=gen, dtype=gen_dtype) * scale).cuda()
    return t if out_dtype is None else t.to(out_dtype)


def _decode_int8(enc: _W, gs: int | None = None) -> ConvRotInt8Tensor:
    return decode_trellis_to_int8(
        enc.bitstreams,
        enc.block_scales,
        enc.scale,
        enc.row_offsets,
        block_size=enc.block_size,
        group_size=enc.group_size if gs is None else gs,
    )


def _decode_f32(enc: _W, gs: int | None = None) -> _T:
    return _decode_int8(enc, gs).dequantize(torch.float32)


def _assert_enc_eq(
    a: _W, b: _W, *, row_off: bool = False, slot_off: bool = False, close: bool = False
) -> None:
    assert torch.equal(a.bitstreams, b.bitstreams)
    assert torch.equal(a.block_scales, b.block_scales)
    if close:
        assert_close(a.scale, b.scale, rtol=1e-6, atol=1e-9)
    else:
        assert torch.equal(a.scale, b.scale)
    if row_off:
        if b.row_offsets is None:
            assert a.row_offsets is None
        else:
            assert a.row_offsets is not None
            assert torch.equal(a.row_offsets, b.row_offsets)
    if slot_off:
        assert a.slot_offsets is not None
        assert b.slot_offsets is not None
        assert torch.equal(a.slot_offsets, b.slot_offsets)


def _assert_row_eq(
    var_t: _W, ref_t: _W, b0: int, b1: int, dst: Any, src: Any, *, close: bool = False
) -> None:
    ref_bs = ref_t.bitstreams.reshape(-1) if src is None else ref_t.bitstreams[src]
    ref_sc = ref_t.scale if src is None else ref_t.scale[src]
    assert torch.equal(var_t.bitstreams[b0:b1], ref_bs)
    assert torch.equal(
        var_t.block_scales[dst], ref_t.block_scales if src is None else ref_t.block_scales[src]
    )
    if close:
        assert_close(var_t.scale[dst], ref_sc, rtol=1e-6, atol=1e-9)
    else:
        assert torch.equal(var_t.scale[dst], ref_sc)


def _assert_zero_large_and_indep(
    cols: int,
    gs: int,
    z_cb: float,
    l_cb: float,
    l_gs: int,
    l_seed: int,
    min_sqnr: float,
    z_rows: int,
    *,
    h: TrellisHessian | None = None,
    close: bool = False,
) -> None:
    from_hp = ConvRotTrellisTensor.from_hp
    kw: dict[str, Any] = {"group_size": gs, "code_bits": z_cb, "hessian": h}
    flat = torch.full((1, cols), 0.02, device="cuda")
    imp = torch.zeros_like(flat)
    imp[0, 0] = 1.0
    s_f, s_i = from_hp(flat, **kw), from_hp(imp, **kw)
    mixed = from_hp(torch.cat((flat, imp, flat), dim=0), **kw)
    seq = (s_f, s_i, s_f)
    assert torch.equal(mixed.bitstreams, torch.cat([s.bitstreams for s in seq]))
    assert torch.equal(mixed.block_scales, torch.cat([s.block_scales for s in seq]))
    exp_sc = torch.cat([s.scale for s in seq])
    if close:
        assert_close(mixed.scale, exp_sc, rtol=1e-6, atol=1e-9)
    else:
        assert torch.equal(mixed.scale, exp_sc)

    z_enc = from_hp(torch.zeros(z_rows, cols, device="cuda"), **kw)
    assert bool(torch.isfinite(z_enc.scale).all())
    assert float(_decode_f32(z_enc, gs).abs().max()) < 1e-5

    lw = _randn_w((8, 512), l_seed, scale=1e20)
    l_enc = from_hp(lw, group_size=l_gs, code_bits=l_cb, hessian=h)
    l_dec = _decode_f32(l_enc, l_gs)
    assert bool(torch.isfinite(l_enc.scale).all())
    assert bool(torch.isfinite(l_enc.block_scales.float()).all())
    assert bool(torch.isfinite(l_dec).all())
    assert _sqnr_db(lw, l_dec) > min_sqnr


def _correlated_hessian(
    cols: int, *, num_samples: int = 2048, seed: int = 11, device: torch.device | str = "cpu"
) -> tuple[_T, _T]:
    gen = torch.Generator().manual_seed(seed)
    chunks = [torch.randn((num_samples, 256), generator=gen)]
    for _ in range(1, (cols + 255) // 256):
        chunks.append(0.85 * chunks[-1] + 0.52 * torch.randn((num_samples, 256), generator=gen))
    act = torch.cat(chunks, dim=1)[:, :cols].to(device=device)
    return (act.T @ act) / num_samples, act


@pytest.mark.parametrize("layout", _CPU_PACK_LAYOUTS, ids=str)
def test_pack_states_inverts_the_decoder_windows(layout: TrellisLayout) -> None:
    gen = torch.Generator().manual_seed(0)
    bits = torch.randint(0, 256, (5, layout.bytes_per_block), dtype=torch.uint8, generator=gen)
    states = compute_states(bits, layout)
    # Reassemble the circular little-endian bitstream from each 18-bit state's top step_bits bits.
    total, width = layout.block_bits, layout.step_bits
    unpacked = torch.empty((5, total), dtype=torch.int64)
    for t in range(layout.num_steps):
        for i in range(width):
            pos = (width * t + 18 - width + i) % total
            unpacked[:, pos] = (states[:, t] >> (18 - width + i)) & 1
    repacked = (unpacked.view(5, -1, 8) << torch.arange(8)).sum(-1).to(torch.uint8)
    assert torch.equal(repacked, bits)


@pytest.mark.gpu
@_nvidia
@pytest.mark.parametrize("vector", ENCODER_VECTORS, ids=lambda v: f"{v.cols}x{v.block_bits}")
def test_encoder_meets_sqnr_across_vectors(vector: EncoderVector) -> None:
    rows = build_rows(vector.rows, vector.cols, vector.seed).cuda()
    lay = TrellisLayout(resolve_block_size(vector.cols), vector.block_bits)
    blocks = vector.cols // lay.block_size
    row_bytes = blocks * lay.bytes_per_block
    bits = torch.empty((vector.rows * row_bytes,), dtype=torch.uint8, device=rows.device)
    bscales = torch.empty((1, vector.rows, blocks), dtype=torch.uint8, device=rows.device)
    scale = torch.empty((1, vector.rows, 1), dtype=torch.float32, device=rows.device)
    starts = (torch.arange(vector.rows, dtype=torch.int64, device=rows.device) * row_bytes).view(
        1, -1
    )
    encode_chunk(
        rows.unsqueeze(0),
        lay,
        block_size=lay.block_size,
        targets=EncodeTargets(starts, bits, bscales, scale),
    )
    offs = (
        torch.arange(rows.shape[0] + 1, dtype=torch.int32, device=rows.device) * lay.bytes_per_block
    )
    dec = decode_trellis_to_int8(
        bits, bscales.squeeze(0), scale.squeeze(0), offs, block_size=lay.block_size, group_size=16
    )
    assert _sqnr_db(rows, dec.qdata.float() * dec.scale) > vector.min_sqnr_db


@pytest.mark.gpu
@_nvidia
def test_encode_chunk_handles_noncontiguous_rotated_view() -> None:
    """Single-block sliced views whose reshape(-1, block_size) stays strided match contiguous."""
    rot_slice = _randn_w((1, 8, 512), 199)[:, :, :256]
    assert not rot_slice.reshape(-1, 256).is_contiguous()
    lay = TrellisLayout.from_code_bits(256, 4.0)
    starts = (torch.arange(8, dtype=torch.int64, device="cuda") * lay.bytes_per_block).view(1, 8)
    out = (
        torch.empty((8 * lay.bytes_per_block,), dtype=torch.uint8, device="cuda"),
        torch.empty((1, 8, 1), dtype=torch.uint8, device="cuda"),
        torch.empty((1, 8, 1), dtype=torch.float32, device="cuda"),
    )
    ref = tuple(torch.empty_like(t) for t in out)
    encode_chunk(rot_slice, lay, block_size=256, targets=EncodeTargets(starts, *out))
    encode_chunk(rot_slice.contiguous(), lay, block_size=256, targets=EncodeTargets(starts, *ref))
    for got, exp in zip(out, ref, strict=True):
        assert torch.equal(got, exp)


@pytest.mark.parametrize(
    ("code_bits", "min_sqnr_db"),
    [(1.0, 5.2), (1.5, 8.0), (2.0, 10.5), (2.5, 12.5), (3.5, 18.5), (4.5, 24.5), (5.5, 30.0)],
)
@pytest.mark.gpu
@_nvidia
def test_from_hp_round_trips_through_int8_decode(code_bits: float, min_sqnr_db: float) -> None:
    weight = _randn_w((48, 1024), 1, out_dtype=torch.bfloat16)
    enc = ConvRotTrellisTensor.from_hp(weight, group_size=256, code_bits=code_bits)
    dec = _decode_int8(enc, 256)
    lay = TrellisLayout.from_code_bits(256, code_bits)
    assert (enc.block_size, lay.block_size, enc.dtype, dec.dtype) == (
        256,
        256,
        torch.bfloat16,
        torch.bfloat16,
    )
    assert (enc.bitstreams.shape, enc.bitstreams.dtype) == (
        (48, 4 * lay.bytes_per_block),
        torch.uint8,
    )
    assert (enc.block_scales.shape, enc.block_scales.dtype) == ((48, 4), torch.uint8)
    assert (enc.scale.shape, enc.scale.dtype, enc.row_offsets) == ((48, 1), torch.float32, None)
    assert _sqnr_db(weight, dec.dequantize(torch.float32)) > min_sqnr_db
    assert _sqnr_db(weight, enc.dequantize(torch.float32)) > min_sqnr_db


@pytest.mark.gpu
@_nvidia
def test_from_hp_encodes_outlier_rows() -> None:
    gen, from_hp = torch.Generator().manual_seed(2), ConvRotTrellisTensor.from_hp
    het = torch.randn(8, 512, generator=gen) * 0.02
    het[:, 0:64] *= 4.0
    het[:, 256:320] *= 4.0
    het_cuda = het.cuda()
    assert (
        _sqnr_db(het_cuda, _decode_f32(from_hp(het_cuda, group_size=64, code_bits=4.5), 64)) > 22.0
    )

    h4 = torch.tensor((1.0, 1.0, 1.0, -1.0)) / 2.0
    h256 = torch.kron(torch.kron(torch.kron(h4, h4), h4), h4)
    spike = torch.randn(4, 512, generator=gen) * 0.02
    spike[:, :256] += 10.0 * 0.02 * h256
    spike_cuda = spike.cuda()
    assert (
        _sqnr_db(spike_cuda, _decode_f32(from_hp(spike_cuda, group_size=256, code_bits=4.5), 256))
        > 20.5
    )


@pytest.mark.gpu
@_nvidia
def test_from_hp_datafree_edge_cases() -> None:
    """Verify row independence, zeros, empty rows, non-finite rejection, and 1e20 weights."""
    from_hp = ConvRotTrellisTensor.from_hp
    _assert_zero_large_and_indep(256, 16, 4.0, 4.5, 256, 3, 24.5, 3)

    empty_w = torch.zeros(0, 256, device="cuda")
    empty = from_hp(empty_w, group_size=16, code_bits=4.0)
    empty_var = from_hp(empty_w, group_size=16, code_bits=torch.empty((0,), dtype=torch.float32))
    assert (empty.bitstreams.shape, empty.row_offsets, empty.scale.shape) == (
        (0, TrellisLayout.from_code_bits(256, 4.0).bytes_per_block),
        None,
        (0, 1),
    )
    assert (empty_var.bitstreams.shape, empty_var.scale.shape) == ((0,), (0, 1))
    assert empty_var.row_offsets is not None
    assert (empty_var.row_offsets.shape, int(empty_var.row_offsets[0].item())) == ((1,), 0)

    bad = torch.zeros(2, 256, device="cuda")
    bad[1, 7] = float("nan")
    for cb in (4.0, torch.tensor([2.5, 4.5], dtype=torch.float32)):
        with pytest.raises(ValueError, match="finite"):
            from_hp(bad, group_size=256, code_bits=cb)


@pytest.mark.parametrize(
    ("cols", "block_size", "code_bits"),
    [
        *((512, None, cb) for cb in (1.0, 1.5, 2.0, 4.5)),
        (512, 128, 1.5),
        (512, 128, 4.5),
        (512, 64, 1.0),
        (512, 64, 3.5),
        *((384, None, cb) for cb in (1.0, 1.5, 2.0, 2.5, 3.0, 4.5, 6.0)),
        (384, 64, 4.5),
    ],
)
@pytest.mark.gpu
@_nvidia
def test_from_hp_explicit_block_size_and_uniform_tensor_code_bits(
    cols: int, block_size: int | None, code_bits: float
) -> None:
    weight, from_hp = (
        _randn_w((4, cols), cols, out_dtype=torch.bfloat16),
        ConvRotTrellisTensor.from_hp,
    )
    s_enc = from_hp(weight, group_size=64, code_bits=code_bits, block_size=block_size)
    t_enc = from_hp(
        weight, group_size=64, code_bits=torch.full((4,), code_bits), block_size=block_size
    )
    exp_bs = resolve_block_size(cols) if block_size is None else block_size
    exp_lay = TrellisLayout.from_code_bits(exp_bs, code_bits)
    assert (s_enc.block_size, s_enc.block_scales.shape, s_enc.row_offsets) == (
        exp_bs,
        (4, cols // exp_bs),
        None,
    )
    assert s_enc.bitstreams.shape == (4, (cols // exp_bs) * exp_lay.bytes_per_block)
    assert t_enc.row_offsets is not None
    assert torch.equal(s_enc.bitstreams.reshape(-1), t_enc.bitstreams)
    assert torch.equal(s_enc.block_scales, t_enc.block_scales)
    assert torch.equal(s_enc.scale, t_enc.scale)
    assert torch.equal(
        t_enc.row_offsets.cpu(), torch.arange(5, dtype=torch.int32) * exp_lay.bytes_per_block
    )


def test_from_hp_validates_arguments() -> None:
    """Validate device, rank, dtype, divisibility, block/group sizes, and code_bits inputs."""
    w2, w4 = torch.zeros(2, 256), torch.zeros(4, 256)

    def _bad(
        msg: str,
        w: _T = w2,
        *,
        gs: int = 256,
        cb: object = 4.5,
        bs: int | None = None,
        exc: type[Exception] = ValueError,
    ) -> None:
        with pytest.raises(exc, match=msg):
            ConvRotTrellisTensor.from_hp(w, group_size=gs, code_bits=cb, block_size=bs)  # type: ignore[arg-type]

    _bad("NVIDIA CUDA device")
    _bad("2-D or 3-D", torch.zeros(2, 256, 3, 1))
    _bad("float64", torch.zeros(2, 256, dtype=torch.float64))
    _bad("not divisible by group size 256", torch.zeros(2, 320))
    _bad("group size must be one of", gs=32)
    for cb, bs, eb in (
        (0.5, None, 256),
        (4.3, None, 256),
        (1.0, 16, 16),
        (2.5, 16, 16),
        (1.5, 32, 32),
        (3.5, 32, 32),
    ):
        _bad(f"code_bits for block size {eb}", cb=cb, bs=bs)
    _bad("positive multiple of block_size 128", torch.zeros(2, 320), gs=64, cb=4.0, bs=128)
    _bad("positive multiple of block_size 64", torch.zeros(2, 0), gs=64, cb=4.0, bs=64)
    _bad("positive multiple of 16", torch.zeros(2, 0), gs=64, cb=4.0)
    for cb in (True, "4.5"):
        _bad("real number or torch.Tensor", w4, cb=cb, exc=TypeError)
    for cb in (torch.tensor(4.5), torch.full((3,), 4.5), torch.full((4, 1), 4.5)):
        _bad(r"must have shape \(4,\)", w4, cb=cb)
    _bad(r"must have shape \(2, 4\)", torch.zeros(2, 4, 256), cb=torch.full((4,), 4.5))
    for cb in (
        torch.ones((4,), dtype=torch.bool),
        torch.full((4,), 4.0 + 0j, dtype=torch.complex64),
    ):
        _bad("real numeric dtype", w4, cb=cb)
    _bad("meta device", w4, cb=torch.empty((4,), device="meta"))
    for v in (float("nan"), float("inf")):
        _bad("must be finite", w4, cb=torch.tensor([4.0, v, 4.0, 4.0]))
    _bad("code_bits for block size 256", w4, cb=torch.tensor([2.0, 4.3, 4.5, 6.0]))
    _bad("code_bits for block size 16", w4, cb=torch.tensor([2, 3, 4, 6], dtype=torch.int32), bs=16)
    _bad("code_bits for block size 256", w4, cb=torch.tensor([2, 7, 4, 6], dtype=torch.int32))


def test_trellis_hessian_and_from_hp_hessian_validation() -> None:
    """Validate TrellisHessian construction, factorization inputs, and from_hp Hessian checks."""
    vh, mh, w4 = torch.eye(256), torch.empty((256, 256), device="meta"), torch.zeros(4, 256)
    fh = TrellisHessian.from_hessian
    factor = fh(vh, group_size=256, block_size=256)
    w_grp, w_blk = fh(vh, group_size=64, block_size=256), fh(vh, group_size=256, block_size=128)

    def _bad_h(msg: str, h: object = vh, exc: type[Exception] = ValueError, **kw: Any) -> None:
        with pytest.raises(exc, match=msg):
            fh(h, **{"group_size": 64, **kw})  # type: ignore[arg-type]

    def _bad_ctor(msg: str, fb: object, exc: type[Exception] = ValueError) -> None:
        with pytest.raises(exc, match=msg):
            TrellisHessian(fb, group_size=64, block_size=256)  # type: ignore[arg-type]

    def _bad_hp(msg: str, exc: type[Exception] = ValueError, **kw: Any) -> None:
        with pytest.raises(exc, match=msg):
            ConvRotTrellisTensor.from_hp(w4, group_size=256, code_bits=4.5, **kw)

    _bad_h(r"torch\.Tensor", "invalid", TypeError)
    _bad_ctor(r"torch\.Tensor", "invalid", TypeError)
    _bad_h("meta", mh)
    _bad_h("meta", device="meta")
    _bad_ctor("meta", mh)
    _bad_h("group size", group_size=32)
    _bad_h("power of two in", block_size=512)
    _bad_h("divisible by group size", torch.eye(320), group_size=256)
    _bad_h("divisible by block size", torch.eye(320), block_size=128)
    _bad_h("square 2-D", torch.ones(256, 128))
    _bad_h("floating-point dtype", torch.ones(256, 256, dtype=torch.int8))
    _bad_h("non-negative", damping=-0.01)
    _bad_h("real scalar", exc=TypeError, damping=True)
    _bad_h("finite", torch.full((256, 256), float("nan")))
    _bad_h("not positive definite", -torch.eye(256), damping=0.01)
    _bad_ctor("contiguous float32", torch.eye(256, dtype=torch.float64))
    _bad_ctor("contiguous float32", torch.eye(256).t())
    _bad_hp("hessian_damping requires hessian", hessian_damping=0.01)
    _bad_hp("cannot be passed with a pre-factored", hessian=factor, hessian_damping=0.01)
    _bad_hp(r"torch\.Tensor, TrellisHessian, or None", TypeError, hessian="invalid")
    _bad_hp(r"trellis Hessian shape .* does not match", hessian=torch.eye(512))
    _bad_hp("group_size 64 does not match 256", hessian=w_grp)
    _bad_hp("block_size 128 does not match 256", hessian=w_blk)
    _bad_hp("meta", hessian=mh)


def test_trellis_hessian_3d_and_block_factors_validation() -> None:
    """Validate 3-D per-slot Hessian shapes and TrellisHessian.block_factors constraints."""
    vh, fh = torch.eye(256), TrellisHessian.from_hessian
    with pytest.raises(ValueError, match="square 2-D"):
        fh(torch.ones(0, 256, 256), group_size=256)
    with pytest.raises(ValueError, match="square 2-D"):
        TrellisHessian(torch.zeros(0, 256, 256), group_size=256, block_size=256)
    with pytest.raises(TypeError, match=r"block_factors.*torch\.Tensor"):
        TrellisHessian(vh, group_size=256, block_size=256, block_factors="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="block_factors cannot reside on a meta"):
        TrellisHessian(
            vh,
            group_size=256,
            block_size=256,
            block_factors=torch.empty((1, 256, 256), device="meta"),
        )
    with pytest.raises(ValueError, match="block_factors must be a contiguous float32"):
        TrellisHessian(
            vh, group_size=256, block_size=256, block_factors=torch.eye(256).unsqueeze(0).double()
        )
    with pytest.raises(ValueError, match="block_factors must be a contiguous float32"):
        TrellisHessian(
            vh,
            group_size=256,
            block_size=256,
            block_factors=torch.eye(256).unsqueeze(0).transpose(1, 2),
        )
    with pytest.raises(ValueError, match="block_factors shape"):
        TrellisHessian(vh, group_size=256, block_size=256, block_factors=torch.zeros(2, 256, 256))

    h3 = torch.eye(256).unsqueeze(0).repeat(2, 1, 1)
    f3 = fh(h3, group_size=256, block_size=256)
    w2, w3 = torch.zeros(4, 256), torch.zeros(3, 4, 256)
    with pytest.raises(ValueError, match="3-D per-slot trellis Hessian requires a 3-D weight"):
        ConvRotTrellisTensor.from_hp(w2, group_size=256, code_bits=4.5, hessian=h3)
    with pytest.raises(ValueError, match="3-D per-slot TrellisHessian requires a 3-D weight"):
        ConvRotTrellisTensor.from_hp(w2, group_size=256, code_bits=4.5, hessian=f3)
    with pytest.raises(ValueError, match="trellis Hessian slot count 2 does not match"):
        ConvRotTrellisTensor.from_hp(w3, group_size=256, code_bits=4.5, hessian=h3)
    with pytest.raises(ValueError, match="TrellisHessian slot count 2 does not match"):
        ConvRotTrellisTensor.from_hp(w3, group_size=256, code_bits=4.5, hessian=f3)


@pytest.mark.parametrize(("group_size", "cols"), [(16, 512), (64, 448), (256, 512)])
def test_trellis_hessian_structure_and_factorization_identity(group_size: int, cols: int) -> None:
    gen = torch.Generator().manual_seed(group_size + cols)
    x = torch.randn(cols + 64, cols, generator=gen, dtype=torch.float64)
    hessian = (x.T @ x) / x.shape[0]
    factor = TrellisHessian.from_hessian(hessian.float(), group_size=group_size, damping=0.01)

    exp_bs = resolve_block_size(cols)
    blocks = cols // exp_bs
    assert (factor.group_size, factor.block_size, factor.feedback.dtype, factor.feedback.shape) == (
        group_size,
        exp_bs,
        torch.float32,
        (cols, cols),
    )
    assert factor.block_factors is not None
    assert (factor.block_factors.dtype, factor.block_factors.shape) == (
        torch.float32,
        (blocks, exp_bs, exp_bs),
    )
    assert factor.block_factors.is_contiguous()
    assert factor.damping == pytest.approx(0.01)
    assert factor.feedback.is_contiguous()
    assert factor.to("cpu") is factor

    eye_block = torch.eye(exp_bs, dtype=torch.float32)
    h_norm = hessian / float(hessian.abs().max().item())
    h_rot = rotate_groups(rotate_groups(h_norm, group_size).t(), group_size)
    h_rot = 0.5 * (h_rot + h_rot.t())
    h_rot.diagonal().add_(factor.damping * float(h_rot.diagonal().mean().item()))
    l_chol = torch.linalg.cholesky(h_rot).float()
    for b in range(blocks):
        s, e = b * exp_bs, (b + 1) * exp_bs
        assert_close(factor.feedback[s:e, s:e], eye_block, atol=1e-6, rtol=1e-6)
        assert_close(factor.block_factors[b], l_chol[s:e, s:e], atol=1e-5, rtol=1e-5)
        if e < cols:
            assert float(factor.feedback[s:e, e:].abs().max()) == 0.0
            assert_close(
                factor.feedback[e:, s:e] @ l_chol[s:e, s:e], l_chol[e:, s:e], atol=1e-4, rtol=1e-4
            )
    full_l = factor.feedback @ torch.block_diag(*factor.block_factors)
    assert_close(full_l @ full_l.t(), h_rot.float(), atol=1e-4, rtol=1e-4)

    w_orig = torch.randn(12, cols, generator=gen, dtype=torch.float32)
    w_work, w_targets, w_hat = w_orig.clone(), torch.empty_like(w_orig), torch.empty_like(w_orig)
    for b in range(blocks - 1, -1, -1):
        s, e = b * exp_bs, (b + 1) * exp_bs
        w_targets[:, s:e] = w_work[:, s:e]
        w_hat[:, s:e] = w_targets[:, s:e] if b < blocks - 1 else (w_targets[:, s:e] * 0.9)
        if b > 0:
            w_work[:, :s].addmm_(w_orig[:, s:e] - w_hat[:, s:e], factor.feedback[s:e, :s])
    assert_close((w_orig - w_hat) @ factor.feedback, w_targets - w_hat, atol=1e-4, rtol=1e-4)


def test_trellis_hessian_scale_invariance_psd_and_zero_fallback() -> None:
    x = torch.randn(64, 512, generator=torch.Generator().manual_seed(7))
    psd = (x.T @ x) / x.shape[0]
    spd, fh = psd + 0.1 * torch.eye(512), TrellisHessian.from_hessian

    assert_close(
        fh(spd, group_size=64, damping=0.01).feedback,
        fh(spd * 100.0, group_size=64, damping=0.01).feedback,
        atol=1e-5,
        rtol=1e-5,
    )
    assert TrellisHessian(torch.eye(256), group_size=256, block_size=256).damping == pytest.approx(
        0.1
    )
    default_f, explicit_f = fh(spd, group_size=64), fh(spd, group_size=64, damping=0.1)
    assert default_f.damping == pytest.approx(0.1)
    assert torch.equal(default_f.feedback, explicit_f.feedback)

    with pytest.raises(ValueError, match="not positive definite"):
        fh(psd, group_size=64, damping=0.0)
    indef = psd - 2e-5 * float(psd.diagonal().mean().item()) * torch.eye(512)
    assert fh(indef, group_size=64, damping=1e-5).damping > 1e-5

    zeros = fh(torch.zeros(256, 256), group_size=256, damping=0.01)
    assert zeros.damping == pytest.approx(0.01)
    assert_close(zeros.feedback, torch.eye(256))
    assert zeros.block_factors is not None
    assert_close(zeros.block_factors, torch.eye(256).unsqueeze(0))

    huge = torch.eye(256, dtype=torch.float64) * 1e308
    huge_ref = huge.clone()
    assert_close(fh(huge, group_size=256).feedback, torch.eye(256))
    assert torch.equal(huge, huge_ref)
    assert_close(
        fh(torch.eye(256, dtype=torch.float64) * 1e-200, group_size=256).feedback, torch.eye(256)
    )

    eye_256 = torch.eye(256, dtype=torch.float64)
    ill_spd = torch.zeros((512, 512), dtype=torch.float64)
    ill_spd[:256, :256] = 1e-80 * eye_256
    ill_spd[256:, :256] = ill_spd[:256, 256:] = 1e-40 * eye_256
    ill_spd[256:, 256:] = 2.0 * eye_256
    with pytest.raises(ValueError, match="not positive definite"):
        fh(ill_spd, group_size=256, damping=0.0)

    # Cross-group 1e6 variance disparity stays accurate under equilibrated FP32 factorization.
    outlier_scales = torch.ones(512, dtype=torch.float64)
    outlier_scales[:256] = 1e3
    x_out = torch.randn(1024, 512, generator=torch.Generator().manual_seed(17), dtype=torch.float64)
    h_out = ((x_out * outlier_scales).T @ (x_out * outlier_scales)) / 1024.0
    f_out = fh(h_out.float(), group_size=256, damping=0.01)
    assert f_out.block_factors is not None
    h_out_norm = h_out / h_out.abs().max()
    h_out_rot = rotate_groups(rotate_groups(h_out_norm, 256).t(), 256)
    h_out_rot = 0.5 * (h_out_rot + h_out_rot.t())
    h_out_rot.diagonal().add_(0.01 * float(h_out_rot.diagonal().mean().item()))
    full_l_out = f_out.feedback @ torch.block_diag(*f_out.block_factors)
    assert_close(full_l_out @ full_l_out.t(), h_out_rot.float(), atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize(
    ("code_bits", "min_gain_db"), [(1.0, 0.8), (1.5, 1.2), (2.0, 1.5), (2.5, 2.0), (4.0, 2.0)]
)
@pytest.mark.gpu
@_nvidia
def test_from_hp_ldlq_improves_correlated_output_sqnr(code_bits: float, min_gain_db: float) -> None:
    cols, gs, from_hp = 1024, 256, ConvRotTrellisTensor.from_hp
    h_cpu, act_cpu = _correlated_hessian(cols, seed=40 + int(code_bits * 10))
    hessian, act = h_cpu.cuda(), act_cpu.cuda()
    weight = _randn_w((128, cols), 5, out_dtype=torch.bfloat16)

    datafree = from_hp(weight, group_size=gs, code_bits=code_bits)
    pre_f = TrellisHessian.from_hessian(hessian, group_size=gs)
    assert pre_f.damping == pytest.approx(0.1)
    ldlq_pre = from_hp(weight, group_size=gs, code_bits=code_bits, hessian=pre_f)
    for h_in in (hessian, h_cpu):
        _assert_enc_eq(
            ldlq_pre,
            from_hp(weight, group_size=gs, code_bits=code_bits, hessian=h_in),
            row_off=True,
        )
        assert ldlq_pre.row_offsets is None

    ref_out = F.linear(act, weight.float())
    assert (
        _sqnr_db(ref_out, F.linear(act, _decode_f32(ldlq_pre)))
        - _sqnr_db(ref_out, F.linear(act, _decode_f32(datafree)))
        > min_gain_db
    )


@pytest.mark.gpu
@_nvidia
def test_from_hp_ldlq_variable_rows_mixed_rates() -> None:
    cols, gs, blocks, from_hp = 1024, 256, 4, ConvRotTrellisTensor.from_hp
    h_cpu, act_cpu = _correlated_hessian(cols, seed=99)
    act, weight = act_cpu.cuda(), _randn_w((32, cols), 101, gen_dtype=torch.bfloat16)
    factor = TrellisHessian.from_hessian(h_cpu, group_size=gs, device="cuda")

    rate_list = [(1.0, 1.5, 3.5, 5.0)[i % 4] for i in range(32)]
    rates_cpu = torch.tensor(rate_list, dtype=torch.float32)
    df_direct = from_hp(weight, group_size=gs, code_bits=rates_cpu)
    h_direct = from_hp(weight, group_size=gs, code_bits=rates_cpu, hessian=factor)
    _assert_enc_eq(
        h_direct,
        from_hp(
            weight, group_size=gs, code_bits=rates_cpu.to("cuda", torch.bfloat16), hessian=factor
        ),
        row_off=True,
    )

    widths = [TrellisLayout.from_code_bits(256, r).bytes_per_block for r in rate_list]
    exp_off = torch.zeros(len(rate_list) + 1, dtype=torch.int32)
    exp_off[1:] = torch.tensor(widths, dtype=torch.int32).cumsum(0)
    assert h_direct.row_offsets is not None
    assert torch.equal(h_direct.row_offsets.cpu(), exp_off)
    assert h_direct.bitstreams.numel() == blocks * sum(widths)

    for r_idx, rate in enumerate(rate_list):
        single = from_hp(weight[r_idx : r_idx + 1], group_size=gs, code_bits=rate, hessian=factor)
        b0, b1 = int(exp_off[r_idx].item()) * blocks, int(exp_off[r_idx + 1].item()) * blocks
        _assert_row_eq(h_direct, single, b0, b1, slice(r_idx, r_idx + 1), None, close=True)

    df_int8, h_int8 = _decode_int8(df_direct), _decode_int8(h_direct)
    assert_close(
        h_direct.dequantize(torch.float32).cpu(),
        h_direct.cpu().dequantize(torch.float32),
        rtol=1e-5,
        atol=1e-5,
    )
    assert _sqnr_db(h_direct.dequantize(torch.float32), h_int8.dequantize(torch.float32)) > 25.0

    x_bf16 = act[:16].to(torch.bfloat16)
    for x_in in (x_bf16, x_bf16[:4]):
        ref_out = F.linear(x_in, weight)
        assert (
            _sqnr_db(ref_out, F.linear(x_in, h_direct)) - _sqnr_db(ref_out, F.linear(x_in, df_int8))
            > 1.5
        )


@pytest.mark.gpu
@_nvidia
def test_from_hp_3d_variable_rows_and_shared_hessian() -> None:
    num_slots, out_f, in_f, from_hp = 3, 24, 512, ConvRotTrellisTensor.from_hp
    weight = _randn_w((num_slots, out_f, in_f), 303, gen_dtype=torch.bfloat16)
    rates = torch.stack(
        [
            torch.tensor([2.0 if r % 2 == 0 else 3.5 for r in range(out_f)]),
            torch.tensor([4.5 if r < 12 else 6.0 for r in range(out_f)]),
            torch.tensor([2.5, 3.0, 4.0, 5.5] * (out_f // 4)),
        ]
    )
    h_cpu, _ = _correlated_hessian(in_f, seed=304)
    factor = TrellisHessian.from_hessian(h_cpu, group_size=64, block_size=128, device="cuda")

    stacked_df = from_hp(weight, group_size=64, code_bits=rates, block_size=128)
    stacked_h = from_hp(weight, group_size=64, code_bits=rates, block_size=128, hessian=factor)
    stacked_raw = from_hp(
        weight, group_size=64, code_bits=rates.cuda(), block_size=128, hessian=h_cpu
    )
    _assert_enc_eq(stacked_h, stacked_raw, row_off=True, slot_off=True)

    cursor = 0
    for s in range(num_slots):
        per_df = from_hp(weight[s], group_size=64, code_bits=rates[s], block_size=128)
        per_h = from_hp(
            weight[s], group_size=64, code_bits=rates[s], block_size=128, hessian=factor
        )
        nbytes = per_h.bitstreams.numel()
        for stacked, per_slot in ((stacked_df, per_df), (stacked_h, per_h)):
            assert stacked.slot_offsets is not None
            assert stacked.row_offsets is not None
            assert per_slot.row_offsets is not None
            assert int(stacked.slot_offsets[s].item()) == cursor
            _assert_row_eq(
                stacked, per_slot, cursor, cursor + nbytes, s, None, close=stacked is stacked_h
            )
            assert torch.equal(stacked.row_offsets[s], per_slot.row_offsets)
        cursor += nbytes
    assert (stacked_h.bitstreams.numel(), stacked_h.block_scales.shape) == (
        cursor,
        (num_slots, out_f, in_f // 128),
    )

    up_r = torch.tensor(
        [[4 if r < 64 else 5 for r in range(128)], [3 if r % 2 == 0 else 6 for r in range(128)]],
        dtype=torch.int32,
    )
    dn_r = torch.tensor(
        [
            [3.5 if r < 128 else 4.5 for r in range(256)],
            [4.0 if r % 2 == 0 else 5.0 for r in range(256)],
        ]
    )
    t_up = from_hp(
        _randn_w((2, 128, 256), 305, gen_dtype=torch.bfloat16), group_size=64, code_bits=up_r
    )
    t_dn = from_hp(
        _randn_w((2, 256, 64), 306, gen_dtype=torch.bfloat16), group_size=64, code_bits=dn_r
    )
    x = torch.randn(4, 256, device="cuda", dtype=torch.bfloat16)
    ids = torch.tensor([[0, 1], [1, 0], [0, 1], [1, 0]], device="cuda", dtype=torch.int64)
    out = moe_ffn(x, t_up, t_dn, ids, torch.full((4, 2), 0.5, device="cuda", dtype=torch.bfloat16))
    assert out.shape == x.shape
    assert torch.isfinite(out).all()


def test_trellis_hessian_3d_per_slot_factorization_matches_2d() -> None:
    """3-D per-slot factorization matches per-slot 2-D factorization including retries and zeros."""
    cols, gs = 512, 64
    h0, _ = _correlated_hessian(cols, seed=501)
    x1 = torch.randn(64, cols, generator=torch.Generator().manual_seed(502))
    psd1 = (x1.T @ x1) / x1.shape[0]
    h1 = psd1 - 2e-5 * float(psd1.diagonal().mean().item()) * torch.eye(cols)
    h2 = torch.zeros(cols, cols)
    h3 = torch.stack((h0 * 10.0, h1, h2), dim=0)

    f3 = TrellisHessian.from_hessian(h3, group_size=gs, damping=1e-5)
    assert f3.block_factors is not None
    assert f3.feedback.shape == (3, cols, cols)
    assert f3.block_factors.shape == (3, cols // 256, 256, 256)
    assert f3.damping > 1e-5
    for idx, h_slot in enumerate((h0, h1, h2)):
        f_slot = TrellisHessian.from_hessian(h_slot, group_size=gs, damping=1e-5)
        assert f_slot.block_factors is not None
        assert_close(f3.feedback[idx], f_slot.feedback, atol=1e-5, rtol=1e-5)
        assert_close(f3.block_factors[idx], f_slot.block_factors, atol=1e-5, rtol=1e-5)


@pytest.mark.gpu
@_nvidia
def test_from_hp_schur_refit_improves_over_feedback_only() -> None:
    """Intra-block Schur m_b refit and H-optimal row scale improve output SQNR over fb-only."""
    from_hp = ConvRotTrellisTensor.from_hp
    gen = torch.Generator().manual_seed(601)
    scales = torch.exp(torch.randn(1024, generator=gen) * 1.1)
    basis = torch.randn(32, 1024, generator=gen)
    z_tr = torch.randn(4096, 32, generator=gen) @ basis + 0.2 * torch.randn(
        4096, 1024, generator=gen
    )
    z_val = torch.randn(2048, 32, generator=gen) @ basis + 0.2 * torch.randn(
        2048, 1024, generator=gen
    )
    x_tr, x_val = (z_tr * scales).cuda(), (z_val * scales).cuda()
    h_tr = (x_tr.T @ x_tr) / x_tr.shape[0]
    w_cpu = torch.randn(256, 1024, generator=torch.Generator().manual_seed(602)) * 0.02
    w_cpu[:, scales.argsort()[:16]] *= 8.0
    weight = w_cpu.to(dtype=torch.bfloat16, device="cuda")
    ref_out = F.linear(x_val, weight.float())

    f_full = TrellisHessian.from_hessian(h_tr, group_size=256, damping=0.1)
    f_fb_only = TrellisHessian(f_full.feedback, group_size=256, block_size=256, damping=0.1)
    q_fb = from_hp(weight, group_size=256, code_bits=3.0, hessian=f_fb_only)
    q_full = from_hp(weight, group_size=256, code_bits=3.0, hessian=f_full)
    sq_fb = _sqnr_db(ref_out, F.linear(x_val, _decode_f32(q_fb)))
    sq_full = _sqnr_db(ref_out, F.linear(x_val, _decode_f32(q_full)))
    assert sq_full - sq_fb > 0.30

    # Independently verify both exact closed-form H-optimal scale and Schur m_b H-error reduction.
    h_f64 = h_tr.double()
    h_n = 0.5 * (h_f64 / h_f64.abs().amax() + (h_f64 / h_f64.abs().amax()).T)
    h_rot = rotate_groups(rotate_groups(h_n, 256).T, 256)
    h_rot = 0.5 * (h_rot + h_rot.T)
    h_rot.diagonal().add_(f_full.damping * h_rot.diagonal().mean())
    w_rot = rotate_groups(weight.float(), 256).double()
    q_full_i8 = _decode_int8(q_full).qdata.double()
    q_fb_i8 = _decode_int8(q_fb).qdata.double()
    opt_scale = (
        (((w_rot @ h_rot) * q_full_i8).sum(dim=-1) / ((q_full_i8 @ h_rot) * q_full_i8).sum(dim=-1))
        .float()
        .unsqueeze(-1)
    )
    assert_close(q_full.scale, opt_scale, rtol=1e-5, atol=1e-9)
    d_fb = w_rot - q_fb_i8 * q_fb.scale.double()
    d_schur_base = w_rot - q_full_i8 * q_fb.scale.double()
    assert float(((d_schur_base @ h_rot) * d_schur_base).sum()) < float(
        ((d_fb @ h_rot) * d_fb).sum()
    )


def _make_per_slot_hessians(num_slots: int, in_f: int, seed_base: int) -> tuple[_T, list[_T]]:
    hs_cpu: list[_T] = []
    xs_val: list[_T] = []
    for s in range(num_slots):
        gs = torch.Generator().manual_seed(seed_base + s)
        sc = torch.exp(torch.randn(in_f, generator=gs) * 1.1)
        zt = torch.randn(1024, in_f, generator=gs)
        zt[:, 256:] = 0.7 * zt[:, :256] + 0.71 * zt[:, 256:]
        xt = zt * sc
        hs_cpu.append((xt.T @ xt) / 1024)
        zv = torch.randn(512, in_f, generator=torch.Generator().manual_seed(seed_base + 40 + s))
        zv[:, 256:] = 0.7 * zv[:, :256] + 0.71 * zv[:, 256:]
        xs_val.append((zv * sc).cuda())
    return torch.stack(hs_cpu, dim=0), xs_val


@pytest.mark.gpu
@_nvidia
def test_from_hp_3d_per_slot_hessian_uniform_and_quality() -> None:
    """3-D per-slot Hessians match per-slot 2-D encoding and beat shared-H output SQNR."""
    num_slots, out_f, in_f, from_hp = 4, 24, 512, ConvRotTrellisTensor.from_hp
    weight = _randn_w((num_slots, out_f, in_f), 701, gen_dtype=torch.bfloat16)
    h3_cpu, xs_val = _make_per_slot_hessians(num_slots, in_f, 710)
    h3_gpu = h3_cpu.cuda()
    f3_gpu = TrellisHessian.from_hessian(h3_cpu, group_size=64, block_size=128, device="cuda")

    u_pre = from_hp(weight, group_size=64, code_bits=3.0, block_size=128, hessian=f3_gpu)
    u_cpu = from_hp(weight, group_size=64, code_bits=3.0, block_size=128, hessian=h3_cpu)
    u_gpu = from_hp(weight, group_size=64, code_bits=3.0, block_size=128, hessian=h3_gpu)
    _assert_enc_eq(u_pre, u_cpu, row_off=True)
    _assert_enc_eq(u_pre, u_gpu, row_off=True)
    assert u_pre.row_offsets is None
    assert u_pre.slot_offsets is None
    for s in range(num_slots):
        per = from_hp(weight[s], group_size=64, code_bits=3.0, block_size=128, hessian=h3_gpu[s])
        assert torch.equal(u_pre.bitstreams[s], per.bitstreams)
        assert torch.equal(u_pre.block_scales[s], per.block_scales)
        assert_close(u_pre.scale[s], per.scale, rtol=1e-6, atol=1e-9)

    u_shared = from_hp(
        weight, group_size=64, code_bits=3.0, block_size=128, hessian=h3_gpu.mean(dim=0)
    )
    dq_per, dq_sh = u_pre.dequantize(torch.float32), u_shared.dequantize(torch.float32)
    sq_per = (
        sum(
            _sqnr_db(F.linear(xs_val[s], weight[s].float()), F.linear(xs_val[s], dq_per[s]))
            for s in range(num_slots)
        )
        / num_slots
    )
    sq_sh = (
        sum(
            _sqnr_db(F.linear(xs_val[s], weight[s].float()), F.linear(xs_val[s], dq_sh[s]))
            for s in range(num_slots)
        )
        / num_slots
    )
    assert sq_per - sq_sh > 0.3

    ut = from_hp(
        weight,
        group_size=64,
        code_bits=torch.full((num_slots, out_f), 3.0),
        block_size=128,
        hessian=f3_gpu,
    )
    assert ut.row_offsets is not None
    assert ut.slot_offsets is not None
    assert torch.equal(ut.bitstreams, u_pre.bitstreams.reshape(-1))
    assert torch.equal(ut.block_scales, u_pre.block_scales)
    assert torch.equal(ut.scale, u_pre.scale)


@pytest.mark.gpu
@_nvidia
def test_from_hp_3d_per_slot_hessian_variable_edge_cases_and_moe() -> None:
    """3-D per-slot Hessians cover variable rows, feedback-only, empty, autograd, and moe_ffn."""
    num_slots, out_f, in_f, from_hp = 4, 24, 512, ConvRotTrellisTensor.from_hp
    weight = _randn_w((num_slots, out_f, in_f), 701, gen_dtype=torch.bfloat16)
    h3_cpu, _ = _make_per_slot_hessians(num_slots, in_f, 710)
    f3_gpu = TrellisHessian.from_hessian(h3_cpu, group_size=64, block_size=128, device="cuda")
    assert f3_gpu.block_factors is not None

    rates = torch.stack(
        [
            torch.tensor([2.0 if r % 2 == 0 else 3.5 for r in range(out_f)]),
            torch.tensor([4.5 if r < 12 else 6.0 for r in range(out_f)]),
            torch.tensor([2.5, 3.0, 4.0, 5.5] * (out_f // 4)),
            torch.tensor([3.0 if r % 3 == 0 else 4.0 for r in range(out_f)]),
        ]
    )
    v_pre = from_hp(weight, group_size=64, code_bits=rates, block_size=128, hessian=f3_gpu)
    v_raw = from_hp(weight, group_size=64, code_bits=rates.cuda(), block_size=128, hessian=h3_cpu)
    _assert_enc_eq(v_pre, v_raw, row_off=True, slot_off=True)
    cursor = 0
    for s in range(num_slots):
        per = from_hp(
            weight[s],
            group_size=64,
            code_bits=rates[s],
            block_size=128,
            hessian=TrellisHessian(
                f3_gpu.feedback[s],
                group_size=64,
                block_size=128,
                damping=f3_gpu.damping,
                block_factors=f3_gpu.block_factors[s],
            ),
        )
        nbytes = per.bitstreams.numel()
        assert v_pre.slot_offsets is not None
        assert v_pre.row_offsets is not None
        assert per.row_offsets is not None
        assert int(v_pre.slot_offsets[s].item()) == cursor
        _assert_row_eq(v_pre, per, cursor, cursor + nbytes, s, None, close=True)
        assert torch.equal(v_pre.row_offsets[s], per.row_offsets)
        cursor += nbytes

    f3_fb = TrellisHessian(f3_gpu.feedback, group_size=64, block_size=128, damping=f3_gpu.damping)
    u_fb = from_hp(weight, group_size=64, code_bits=3.0, block_size=128, hessian=f3_fb)
    assert u_fb.bitstreams.shape == (num_slots, out_f, (in_f // 128) * 48)

    # Dead-expert all-zero slot mixed with active slots + non-contiguous weight/Hessian views.
    h3_dead = h3_cpu.clone()
    h3_dead[1].zero_()
    u_dead = from_hp(
        weight.flip(0), group_size=64, code_bits=3.0, block_size=128, hessian=h3_dead.flip(0)
    )
    u_dead_ref = from_hp(
        weight.flip(0).contiguous(),
        group_size=64,
        code_bits=3.0,
        block_size=128,
        hessian=h3_dead.flip(0).contiguous(),
    )
    assert bool(torch.isfinite(u_dead.scale).all())
    assert bool(torch.isfinite(u_dead.dequantize(torch.float32)).all())
    _assert_enc_eq(u_dead, u_dead_ref, row_off=True, close=True)

    empty3 = from_hp(
        torch.empty((num_slots, 0, in_f), device="cuda", dtype=torch.bfloat16),
        group_size=64,
        code_bits=3.0,
        block_size=128,
        hessian=f3_gpu,
    )
    assert empty3.bitstreams.shape == (num_slots, 0, (in_f // 128) * 48)
    empty3_var = from_hp(
        torch.empty((num_slots, 0, in_f), device="cuda", dtype=torch.bfloat16),
        group_size=64,
        code_bits=torch.empty((num_slots, 0), dtype=torch.float32),
        block_size=128,
        hessian=f3_gpu,
    )
    assert (empty3_var.bitstreams.shape, empty3_var.scale.shape) == ((0,), (num_slots, 0, 1))
    assert empty3_var.row_offsets is not None
    assert empty3_var.slot_offsets is not None
    assert (empty3_var.row_offsets.shape, empty3_var.slot_offsets.shape) == ((num_slots, 1), (4,))

    f3_grad = TrellisHessian(
        f3_gpu.feedback.clone().requires_grad_(True),
        group_size=64,
        block_size=128,
        damping=f3_gpu.damping,
        block_factors=f3_gpu.block_factors.clone().requires_grad_(True),
    )
    u_pre = from_hp(weight, group_size=64, code_bits=3.0, block_size=128, hessian=f3_gpu)
    u_grad = from_hp(
        weight.clone().requires_grad_(True),
        group_size=64,
        code_bits=3.0,
        block_size=128,
        hessian=f3_grad,
    )
    assert not u_grad.scale.requires_grad
    _assert_enc_eq(u_grad, u_pre, row_off=True)

    t_up = from_hp(
        _randn_w((2, 128, 256), 705, gen_dtype=torch.bfloat16),
        group_size=64,
        code_bits=4.0,
        hessian=torch.stack(
            (_correlated_hessian(256, seed=706)[0], _correlated_hessian(256, seed=707)[0])
        ).cuda(),
    )
    t_dn = from_hp(
        _randn_w((2, 256, 64), 708, gen_dtype=torch.bfloat16),
        group_size=64,
        code_bits=4.0,
        hessian=torch.stack(
            (_correlated_hessian(64, seed=709)[0], _correlated_hessian(64, seed=710)[0])
        ).cuda(),
    )
    x = torch.randn(4, 256, device="cuda", dtype=torch.bfloat16)
    ids = torch.tensor([[0, 1], [1, 0], [0, 1], [1, 0]], device="cuda", dtype=torch.int64)
    out = moe_ffn(x, t_up, t_dn, ids, torch.full((4, 2), 0.5, device="cuda", dtype=torch.bfloat16))
    assert out.shape == x.shape
    assert bool(torch.isfinite(out).all())


@pytest.mark.gpu
@_gpu
def test_trellis_hessian_3d_device_transfer() -> None:
    """Validate 3-D block_factors device checks and .to() CPU/GPU round-trips."""
    h3_cpu, _ = _make_per_slot_hessians(2, 512, 752)
    f3_gpu = TrellisHessian.from_hessian(h3_cpu, group_size=64, block_size=128, device="cuda")
    assert f3_gpu.block_factors is not None

    with pytest.raises(ValueError, match=r"block_factors device .* does not match feedback device"):
        TrellisHessian(
            f3_gpu.feedback,
            group_size=64,
            block_size=128,
            damping=f3_gpu.damping,
            block_factors=f3_gpu.block_factors.cpu(),
        )
    f3_cpu = f3_gpu.to("cpu")
    assert f3_cpu.block_factors is not None
    assert (f3_cpu.feedback.device.type, f3_cpu.block_factors.device.type) == ("cpu", "cpu")
    f3_roundtrip = f3_cpu.to("cuda")
    assert f3_roundtrip.to("cuda") is f3_roundtrip
    assert f3_roundtrip.block_factors is not None
    assert torch.equal(f3_roundtrip.feedback, f3_gpu.feedback)
    assert torch.equal(f3_roundtrip.block_factors, f3_gpu.block_factors)


@pytest.mark.gpu
@_nvidia
def test_from_hp_3d_degenerate_block_factors_fallback() -> None:
    """Zero or non-finite 3-D block_factors fall back cleanly and deterministically."""
    from_hp = ConvRotTrellisTensor.from_hp
    weight = _randn_w((2, 16, 512), 751, gen_dtype=torch.bfloat16)
    h3_cpu, _ = _make_per_slot_hessians(2, 512, 752)
    f3_gpu = TrellisHessian.from_hessian(h3_cpu, group_size=64, block_size=128, device="cuda")
    assert f3_gpu.block_factors is not None

    for fill_val in (0.0, float("inf")):
        f3_edge_bf = TrellisHessian(
            f3_gpu.feedback,
            group_size=64,
            block_size=128,
            damping=f3_gpu.damping,
            block_factors=torch.full_like(f3_gpu.block_factors, fill_val),
        )
        u_a = from_hp(weight, group_size=64, code_bits=3.0, block_size=128, hessian=f3_edge_bf)
        u_b = from_hp(weight, group_size=64, code_bits=3.0, block_size=128, hessian=f3_edge_bf)
        assert bool(torch.isfinite(u_a.scale).all())
        assert bool(torch.isfinite(u_a.dequantize(torch.float32)).all())
        _assert_enc_eq(u_a, u_b, row_off=True)


@pytest.mark.gpu
@_nvidia
@pytest.mark.usefixtures("large_device_memory")
def test_from_hp_3d_per_slot_hessian_multichunk_factor_and_rows() -> None:
    """Batched small-K 3-D factorization with partial retry and multi-slot/multi-row 3-D encode."""
    from_hp = ConvRotTrellisTensor.from_hp

    # 5 slots x 2048x2048 FP32 = 80 MiB <= 256 MiB small-K budget -> single-chunk partial retry.
    cols = 2048
    eye = torch.eye(cols, dtype=torch.float32)
    gen = torch.Generator().manual_seed(801)
    h_chunks = []
    for s in range(5):
        u = torch.randn(64, cols, generator=gen)
        psd = (u.T @ u) / 64.0
        if s == 4:
            # Force damping retry specifically on the last slot inside the batched chunk.
            h_chunks.append(psd - 2e-5 * float(psd.diagonal().mean().item()) * eye)
        else:
            h_chunks.append(psd + 0.1 * eye)
    h5 = torch.stack(h_chunks, dim=0)
    f5 = TrellisHessian.from_hessian(h5, group_size=256, damping=1e-5, device="cuda")
    assert f5.block_factors is not None
    assert f5.damping > 1e-5
    for idx in (0, 4):
        f_ref = TrellisHessian.from_hessian(h5[idx], group_size=256, damping=1e-5, device="cuda")
        assert f_ref.block_factors is not None
        assert_close(f5.feedback[idx], f_ref.feedback, atol=2e-5, rtol=2e-5)
        assert_close(f5.block_factors[idx], f_ref.block_factors, atol=1e-5, rtol=1e-5)

    # Raw 3-D Hessian in from_hp batches all 5 slots cleanly against pre-factored f5.
    w5 = _randn_w((5, 8, cols), 805, gen_dtype=torch.bfloat16)
    enc5_raw = from_hp(w5, group_size=256, code_bits=3.0, hessian=h5, hessian_damping=1e-5)
    enc5_pre = from_hp(w5, group_size=256, code_bits=3.0, hessian=f5)
    _assert_enc_eq(enc5_raw, enc5_pre, row_off=True, close=True)
    del h5, f5, w5, enc5_raw, enc5_pre

    # 2 slots x 16400 rows x 32 cols (block_size=16, 2 blocks) -> chunk_rows=16384 ->
    # 2 slot chunks x 2 row chunks each with low Viterbi workspace (~280 MB).
    mc_slots, mc_rows, mc_in = 2, 16400, 32
    w_mc = _randn_w((mc_slots, mc_rows, mc_in), 802, gen_dtype=torch.bfloat16)
    h_mc = torch.stack(
        (_correlated_hessian(mc_in, seed=803)[0], _correlated_hessian(mc_in, seed=804)[0]), dim=0
    )
    f_mc = TrellisHessian.from_hessian(h_mc, group_size=16, block_size=16, device="cuda")

    u_mc = from_hp(w_mc, group_size=16, code_bits=4.0, block_size=16, hessian=f_mc)
    for s in range(mc_slots):
        tail_ref = from_hp(
            w_mc[s, 16384:], group_size=16, code_bits=4.0, block_size=16, hessian=h_mc[s]
        )
        assert torch.equal(u_mc.bitstreams[s, 16384:], tail_ref.bitstreams)
        assert torch.equal(u_mc.block_scales[s, 16384:], tail_ref.block_scales)
        assert_close(u_mc.scale[s, 16384:], tail_ref.scale, rtol=1e-6, atol=1e-9)

    # Variable rates spanning the 16384 row-chunk boundary (single-rate chunk 0, mixed chunk 1).
    rates_mc = torch.full((mc_slots, mc_rows), 4.0, dtype=torch.float32)
    rates_mc[:, 16384::2] = 6.0
    v_mc = from_hp(w_mc, group_size=16, code_bits=rates_mc, block_size=16, hessian=f_mc)
    assert v_mc.row_offsets is not None
    assert v_mc.slot_offsets is not None
    blocks = mc_in // 16
    for s in range(mc_slots):
        tail_ref = from_hp(
            w_mc[s, 16384:],
            group_size=16,
            code_bits=rates_mc[s, 16384:],
            block_size=16,
            hessian=h_mc[s],
        )
        base = int(v_mc.slot_offsets[s].item())
        b0 = base + int(v_mc.row_offsets[s, 16384].item()) * blocks
        b1 = base + int(v_mc.row_offsets[s, mc_rows].item()) * blocks
        _assert_row_eq(v_mc, tail_ref, b0, b1, (s, slice(16384, mc_rows)), None, close=True)


@pytest.mark.gpu
@_nvidia
def test_from_hp_ldlq_edge_cases() -> None:
    from_hp = ConvRotTrellisTensor.from_hp
    # Single-block (cols == block_size) benefits from intra-block Schur refit + H-optimal scale.
    w_single = _randn_w((64, 256), 201, gen_dtype=torch.bfloat16)
    g_s = torch.Generator().manual_seed(202)
    sc = torch.exp(torch.randn(256, generator=g_s) * 1.0)
    x_single = (torch.randn(1024, 256, generator=g_s) * sc).cuda()
    h_single = (x_single.T @ x_single) / x_single.shape[0]
    ref_single = F.linear(x_single, w_single.float())
    q_single_df = from_hp(w_single, group_size=256, code_bits=3.0)
    q_single_h = from_hp(w_single, group_size=256, code_bits=3.0, hessian=h_single)
    assert _sqnr_db(ref_single, F.linear(x_single, _decode_f32(q_single_h))) > _sqnr_db(
        ref_single, F.linear(x_single, _decode_f32(q_single_df))
    )

    f512 = TrellisHessian.from_hessian(_correlated_hessian(512, seed=203)[0].cuda(), group_size=64)
    empty = from_hp(
        torch.empty((0, 512), device="cuda", dtype=torch.bfloat16),
        group_size=64,
        code_bits=3.5,
        hessian=f512,
    )
    assert (empty.bitstreams.shape, empty.row_offsets) == ((0, 2 * 112), None)
    _assert_zero_large_and_indep(512, 64, 3.5, 4.5, 64, 204, 22.0, 4, h=f512, close=True)

    h448_cpu, x448_cpu = _correlated_hessian(448, seed=205)
    f448_cpu, w448 = TrellisHessian.from_hessian(h448_cpu, group_size=64), _randn_w((16, 448), 206)
    with pytest.raises(ValueError, match="does not match weight device"):
        from_hp(w448, group_size=64, code_bits=3.5, hessian=f448_cpu)
    f448_gpu = f448_cpu.to("cuda")
    assert f448_gpu.to("cuda") is f448_gpu
    assert f448_gpu.to(f448_gpu.feedback.device) is f448_gpu
    s448 = from_hp(w448, group_size=64, code_bits=3.5, hessian=f448_gpu)
    assert s448.block_size == 64
    x448 = x448_cpu.cuda()
    assert _sqnr_db(F.linear(x448, w448), F.linear(x448, _decode_f32(s448))) > 20.0


@pytest.mark.gpu
@_nvidia
def test_from_hp_ldlq_autograd_and_multichunk() -> None:
    from_hp = ConvRotTrellisTensor.from_hp
    f768 = TrellisHessian.from_hessian(_correlated_hessian(768, seed=207)[0].cuda(), group_size=256)
    assert f768.block_factors is not None
    f768_g = TrellisHessian(
        f768.feedback.clone().requires_grad_(True),
        group_size=256,
        block_size=256,
        damping=f768.damping,
        block_factors=f768.block_factors.clone().requires_grad_(True),
    )
    w_g = _randn_w((8, 768), 208, out_dtype=torch.bfloat16).requires_grad_(True)
    s_grad = from_hp(w_g, group_size=256, code_bits=3.5, hessian=f768_g)
    assert not s_grad.scale.requires_grad
    _assert_enc_eq(s_grad, from_hp(w_g, group_size=256, code_bits=3.5, hessian=f768))

    h512, x512 = _correlated_hessian(512, seed=209, device="cuda")
    f_chunk = TrellisHessian.from_hessian(h512, group_size=256)
    chunk_rows = max_encode_chunk_rows(512, has_feedback=True)
    w_big = _randn_w((chunk_rows + 4, 512), 210, gen_dtype=torch.bfloat16)
    s_big = from_hp(w_big, group_size=256, code_bits=3.5, hessian=f_chunk)
    assert (s_big.bitstreams.shape, s_big.row_offsets) == ((chunk_rows + 4, 2 * 112), None)
    s_tail_h = from_hp(w_big[chunk_rows:], group_size=256, code_bits=3.5, hessian=f_chunk)
    s_tail_df = from_hp(w_big[chunk_rows:], group_size=256, code_bits=3.5)
    assert s_tail_h.row_offsets is None
    assert torch.equal(s_big.bitstreams[chunk_rows:], s_tail_h.bitstreams)
    assert torch.equal(s_big.block_scales[chunk_rows:], s_tail_h.block_scales)
    assert_close(s_big.scale[chunk_rows:], s_tail_h.scale, rtol=1e-6, atol=1e-9)

    tail_h_dec = decode_trellis_to_int8(
        s_big.bitstreams[chunk_rows:],
        s_big.block_scales[chunk_rows:],
        s_big.scale[chunk_rows:],
        None,
        block_size=256,
        group_size=256,
    ).dequantize(torch.float32)
    ref_out = F.linear(x512, w_big[chunk_rows:].float())
    assert _sqnr_db(ref_out, F.linear(x512, tail_h_dec)) > _sqnr_db(
        ref_out, F.linear(x512, _decode_f32(s_tail_df))
    )


@pytest.mark.gpu
@_nvidia
@pytest.mark.parametrize("layout", _GPU_PACK_LAYOUTS, ids=str)
def test_gpu_pack_states_matches_cpu_and_scatter_layouts(layout: TrellisLayout) -> None:
    gen, n_rows, bpr = torch.Generator().manual_seed(91), 7, 3
    bits = torch.randint(
        0, 256, (n_rows * bpr, layout.bytes_per_block), dtype=torch.uint8, generator=gen
    )
    states_gpu = compute_states(bits, layout).cuda()
    bpb = layout.bytes_per_block
    contiguous = torch.empty((n_rows * bpr, bpb), dtype=torch.uint8, device="cuda")
    contiguous_starts = torch.arange(n_rows * bpr, dtype=torch.int64, device="cuda") * bpb
    pack_states_into(states_gpu, layout, contiguous.view(-1), contiguous_starts)
    assert torch.equal(contiguous.cpu(), bits)

    row_stride = bpr * bpb + 16
    row_starts = torch.arange(n_rows, dtype=torch.int64, device="cuda") * row_stride + 8
    flat_all = torch.zeros((n_rows * row_stride + 32,), dtype=torch.uint8, device="cuda")
    pack_states_into(states_gpu, layout, flat_all, row_starts, blocks_per_row=bpr)
    flat_col = torch.zeros_like(flat_all)
    for col in range(bpr):
        pack_states_into(
            states_gpu[col::bpr], layout, flat_col, row_starts, block_byte_offset=col * bpb
        )
    assert torch.equal(flat_all, flat_col)
    for r in range(n_rows):
        off = int(row_starts[r].item())
        assert torch.equal(
            flat_all[off : off + bpr * bpb].cpu(), bits[r * bpr : (r + 1) * bpr].reshape(-1)
        )


@pytest.mark.gpu
@_nvidia
def test_from_hp_variable_all_rates_and_multichunk_parity() -> None:
    """All 11 rungs concurrently (1.0..6.0 bpw butterfly + SMEM) and multi-chunk parity."""
    from_hp, rungs = ConvRotTrellisTensor.from_hp, supported_code_bits(256)
    rows, cols = 96, 512
    weight = _randn_w((rows, cols), 404, gen_dtype=torch.bfloat16)
    rates = torch.tensor([rungs[r % len(rungs)] for r in range(rows)], dtype=torch.float32)
    factor = TrellisHessian.from_hessian(
        _correlated_hessian(cols, seed=405)[0], group_size=256, block_size=256, device="cuda"
    )
    var_df = from_hp(weight, group_size=256, code_bits=rates)
    var_h = from_hp(weight, group_size=256, code_bits=rates, hessian=factor)
    assert var_df.row_offsets is not None
    blocks = cols // 256
    for rung in rungs:
        idx = torch.nonzero(rates == rung, as_tuple=False).reshape(-1)
        w_sel = weight.index_select(0, idx.cuda())
        ref_df = from_hp(w_sel, group_size=256, code_bits=rung)
        ref_h = from_hp(w_sel, group_size=256, code_bits=rung, hessian=factor)
        row_bytes = TrellisLayout.from_code_bits(256, rung).bytes_per_block * blocks
        for pos, row_i in enumerate(idx.tolist()):
            start = int(var_df.row_offsets[row_i].item()) * blocks
            _assert_row_eq(var_df, ref_df, start, start + row_bytes, row_i, pos)
            _assert_row_eq(var_h, ref_h, start, start + row_bytes, row_i, pos, close=True)

    mc_slots, mc_out, mc_in = 3, 1368, 4096
    mc_blocks = mc_in // 256
    w_mc = _randn_w((mc_slots, mc_out, mc_in), 406, gen_dtype=torch.bfloat16)
    r_mc = torch.tensor([rungs[i % len(rungs)] for i in range(mc_slots * mc_out)]).view(
        mc_slots, mc_out
    )
    mc_enc = from_hp(w_mc, group_size=256, code_bits=r_mc)
    assert mc_enc.slot_offsets is not None
    assert mc_enc.row_offsets is not None
    for slot_i in range(mc_slots):
        base = int(mc_enc.slot_offsets[slot_i].item())
        for row_i in range(len(rungs)):
            ref_row = from_hp(
                w_mc[slot_i, row_i : row_i + 1],
                group_size=256,
                code_bits=float(r_mc[slot_i, row_i].item()),
            )
            b0 = base + int(mc_enc.row_offsets[slot_i, row_i].item()) * mc_blocks
            b1 = base + int(mc_enc.row_offsets[slot_i, row_i + 1].item()) * mc_blocks
            _assert_row_eq(mc_enc, ref_row, b0, b1, (slot_i, row_i), 0)

    bad = w_mc.clone()
    bad[-1, -1, 5] = float("inf")
    with pytest.raises(ValueError, match="finite"):
        from_hp(bad, group_size=256, code_bits=r_mc)


def test_trellis_hessian_multitile_and_low_precision_inputs() -> None:
    """Multi-tile FP64 normalization at K=2304 (tile_rows < cols), plus FP16/BF16 inputs."""
    cols, gs = 2304, 256
    gen = torch.Generator().manual_seed(901)
    x = torch.randn(128, cols, generator=gen, dtype=torch.float32)
    h = (x.T @ x) / 128.0 + 0.1 * torch.eye(cols, dtype=torch.float32)
    factor = TrellisHessian.from_hessian(h.double(), group_size=gs, damping=0.05)
    assert factor.block_factors is not None
    assert factor.feedback.is_contiguous()
    h_norm = h.double() / float(h.double().abs().max().item())
    h_rot = rotate_groups(rotate_groups(h_norm, gs).t(), gs)
    h_rot = 0.5 * (h_rot + h_rot.t())
    h_rot.diagonal().add_(0.05 * float(h_rot.diagonal().mean().item()))
    full_l = factor.feedback @ torch.block_diag(*factor.block_factors)
    assert_close(full_l @ full_l.t(), h_rot.float(), atol=1e-4, rtol=1e-4)

    h_small = h[:512, :512].contiguous()
    ref_small = TrellisHessian.from_hessian(h_small, group_size=gs, damping=0.1)
    for dt, tol in ((torch.float16, 2e-2), (torch.bfloat16, 5e-2)):
        f_lp = TrellisHessian.from_hessian(h_small.to(dt), group_size=gs, damping=0.1)
        assert_close(f_lp.feedback, ref_small.feedback, atol=tol, rtol=tol)

    # Huge finite damping that overflows diag0 to inf fails closed cleanly.
    with pytest.raises(ValueError, match="not positive definite"):
        TrellisHessian.from_hessian(h_small, group_size=gs, damping=1e39)


@pytest.mark.gpu
@_gpu
def test_trellis_hessian_cuda_last_pivot_retry_and_peak_vram() -> None:
    """Catch CUDA B==1 negative last-pivot info==0 NaNs, valid0=False recovery, and VRAM cap."""
    gs, cols = 256, 512
    # 1. All-positive rotated diagonals with negative last Schur pivot at 1x -> recovers at 5x.
    d_last_pivot = torch.eye(cols, dtype=torch.float32)
    d_last_pivot[cols - 2, cols - 1] = d_last_pivot[cols - 1, cols - 2] = 1.6
    h_last_pivot = rotate_groups(rotate_groups(d_last_pivot, gs).t(), gs).contiguous()
    for dev in ("cpu", "cuda"):
        f_lp = TrellisHessian.from_hessian(h_last_pivot, group_size=gs, damping=0.2, device=dev)
        assert f_lp.damping > 0.2
        assert bool(torch.isfinite(f_lp.feedback).all())
        with pytest.raises(ValueError, match="not positive definite"):
            TrellisHessian.from_hessian(h_last_pivot, group_size=gs, damping=0.0, device=dev)

    # 2. Negative last rotated diagonal (valid0=False) -> skips pass 0 and recovers at 5x.
    d_neg_diag = torch.eye(cols, dtype=torch.float32)
    d_neg_diag[cols - 1, cols - 1] = -0.3
    h_neg_diag = rotate_groups(rotate_groups(d_neg_diag, gs).t(), gs).contiguous()
    for dev in ("cpu", "cuda"):
        f_nd = TrellisHessian.from_hessian(h_neg_diag, group_size=gs, damping=0.1, device=dev)
        assert f_nd.damping >= 0.5
        assert bool(torch.isfinite(f_nd.feedback).all())

    # 3. 3-D batches with partial pass-0 validity and single-slot negative last-pivot retry.
    h_pair = torch.stack([torch.eye(cols, dtype=torch.float32), h_last_pivot], dim=0)
    f_pair = TrellisHessian.from_hessian(h_pair, group_size=gs, damping=0.2, device="cuda")
    assert f_pair.damping > 0.2
    assert bool(torch.isfinite(f_pair.feedback).all())
    assert_close(f_pair.feedback[0], torch.eye(cols, device="cuda"), atol=1e-5, rtol=1e-5)

    h_mixed = torch.stack([torch.eye(cols, dtype=torch.float32), h_neg_diag], dim=0)
    f_mixed = TrellisHessian.from_hessian(h_mixed, group_size=gs, damping=0.1, device="cuda")
    assert f_mixed.damping >= 0.5
    assert bool(torch.isfinite(f_mixed.feedback).all())
    assert_close(f_mixed.feedback[0], torch.eye(cols, device="cuda"), atol=1e-5, rtol=1e-5)

    # 4. Unindexed device="cuda" must not mutate a CUDA FP64 caller Hessian in place.
    h_cuda_f64 = torch.eye(cols, device="cuda", dtype=torch.float64) * 1e100
    h_cuda_f64_ref = h_cuda_f64.clone()
    f_cuda_f64 = TrellisHessian.from_hessian(h_cuda_f64, group_size=gs, damping=0.1, device="cuda")
    assert torch.equal(h_cuda_f64, h_cuda_f64_ref)
    assert_close(f_cuda_f64.feedback, torch.eye(cols, device="cuda"), atol=1e-5, rtol=1e-5)


@pytest.mark.gpu
@_gpu
def test_trellis_hessian_peak_vram_bounded() -> None:
    """Factorization extra peak VRAM stays <= 2.3x FP32 across FP64 host and 5x CUDA retry."""
    gs, big_k = 256, 4096
    unit_bytes = big_k * big_k * 4
    torch.cuda.empty_cache()

    h_cpu_f64 = torch.eye(big_k, dtype=torch.float64) * 1e100
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    f_64 = TrellisHessian.from_hessian(h_cpu_f64, group_size=gs, damping=0.1, device="cuda")
    peak_64 = torch.cuda.max_memory_allocated() - base
    del f_64, h_cpu_f64
    assert peak_64 <= 2.3 * unit_bytes

    # Non-contiguous transposed CUDA FP64 must not materialize a full copy or strided scratch.
    h_cuda_f64_t = (torch.eye(big_k, device="cuda", dtype=torch.float64) * 1e100).t()
    assert not h_cuda_f64_t.is_contiguous()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    f_64_t = TrellisHessian.from_hessian(h_cuda_f64_t, group_size=gs, damping=0.1, device="cuda")
    peak_64_t = torch.cuda.max_memory_allocated() - base
    del f_64_t, h_cuda_f64_t
    assert peak_64_t <= 2.3 * unit_bytes

    # Batched small-K FP64 host -> CUDA (256 MiB FP32 chunk) tiles FP64 cast to stay <= 2.3x.
    h_batch_f64 = torch.eye(2048, dtype=torch.float64).unsqueeze(0).expand(16, -1, -1).contiguous()
    h_batch_f64.mul_(1e100)
    batch_unit_bytes = 16 * 2048 * 2048 * 4
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    f_batch_64 = TrellisHessian.from_hessian(h_batch_f64, group_size=gs, damping=0.1, device="cuda")
    peak_batch_64 = torch.cuda.max_memory_allocated() - base
    del f_batch_64, h_batch_f64
    assert peak_batch_64 <= 2.3 * batch_unit_bytes

    h_cuda_f32 = torch.eye(big_k, device="cuda", dtype=torch.float32)
    h_cuda_f32[big_k - 2, big_k - 1] = h_cuda_f32[big_k - 1, big_k - 2] = 1.6
    h_cuda_f32 = rotate_groups(rotate_groups(h_cuda_f32, gs).t(), gs).contiguous()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    f_retry = TrellisHessian.from_hessian(h_cuda_f32, group_size=gs, damping=0.2, device="cuda")
    peak_retry = torch.cuda.max_memory_allocated() - base
    assert f_retry.damping > 0.2
    del f_retry, h_cuda_f32
    assert peak_retry <= 2.3 * unit_bytes


@pytest.mark.gpu
@_nvidia
def test_from_hp_trellis_peak_vram_bounded() -> None:
    """Data-free and mixed low-bit LDLQ trellis from_hp stay well below multi-GiB blowups."""
    cols = 4096
    x = _randn_w((256, cols), 950, scale=1.0)
    h_mat = (x.T @ x) / 256.0 + 0.05 * torch.eye(cols, device="cuda")
    hessian = TrellisHessian.from_hessian(h_mat, group_size=256, device="cuda")
    del x, h_mat

    def _measure_from_hp(
        weight: _T, code_bits: float | _T, *, h: TrellisHessian | None = None
    ) -> tuple[int, int]:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base_alloc = torch.cuda.memory_allocated()
        base_res = torch.cuda.memory_reserved()
        enc = ConvRotTrellisTensor.from_hp(weight, group_size=256, code_bits=code_bits, hessian=h)
        torch.cuda.synchronize()
        peak_alloc = torch.cuda.max_memory_allocated() - base_alloc
        peak_res = torch.cuda.max_memory_reserved() - base_res
        del enc
        return peak_alloc, peak_res

    w_df = _randn_w((8192, cols), 951, out_dtype=torch.bfloat16)
    w_ldlq = _randn_w((4096, cols), 952, out_dtype=torch.bfloat16)
    rates = torch.tensor([2.0, 2.5, 3.0, 3.5] * 1024, dtype=torch.float32)

    # Warm up kernels before measuring steady-state peak memory.
    _ = ConvRotTrellisTensor.from_hp(w_df[:64], group_size=256, code_bits=4.0)
    _ = ConvRotTrellisTensor.from_hp(
        w_ldlq[:64], group_size=256, code_bits=rates[:64], hessian=hessian
    )

    # 1. Data-free 4.0 bpw (old peaked ~4.6 GB alloc / ~6.0 GB reserved).
    peak_alloc, peak_res = _measure_from_hp(w_df, 4.0)
    assert peak_alloc < 1100 * 1024 * 1024
    assert peak_res < 1600 * 1024 * 1024

    # 2. Mixed low-bit LDLQ (old peaked ~4.4-5.2 GB alloc / ~7.8-14.5 GB reserved).
    peak_alloc, peak_res = _measure_from_hp(w_ldlq, rates, h=hessian)
    assert peak_alloc < 2200 * 1024 * 1024
    assert peak_res < 3000 * 1024 * 1024

    # 3. Mid-sized mixed-rate buckets (640 blocks/bkt): must not multiply pools across streams.
    w_mid = _randn_w((2560, cols), 953, out_dtype=torch.bfloat16)
    peak_alloc, peak_res = _measure_from_hp(w_mid, rates[:2560], h=hessian)
    assert peak_alloc < 1800 * 1024 * 1024
    assert peak_res < 2400 * 1024 * 1024

    # 4. Small data-free mixed low-bit (160 rows -> 640 blocks/bkt across [1.0..2.5]).
    w_small_df = _randn_w((160, cols), 954, out_dtype=torch.bfloat16)
    rates_low = torch.tensor([1.0, 1.5, 2.0, 2.5] * 40, dtype=torch.float32)
    peak_alloc, peak_res = _measure_from_hp(w_small_df, rates_low)
    assert peak_alloc < 1800 * 1024 * 1024
    assert peak_res < 2400 * 1024 * 1024


def test_from_hp_trellis_device_validation() -> None:
    """Portable target-device validation for ConvRotTrellisTensor.from_hp."""
    from_hp = ConvRotTrellisTensor.from_hp
    w_small = torch.randn(4, 256, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="meta device"):
        from_hp(w_small, group_size=256, code_bits=4.0, device="meta")
    with pytest.raises(TypeError, match=r"torch\.device, str, or None"):
        from_hp(w_small, group_size=256, code_bits=4.0, device=0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cpu or cuda"):
        from_hp(w_small, group_size=256, code_bits=4.0, device="mps")
    with pytest.raises(ValueError, match="NVIDIA CUDA"):
        from_hp(w_small, group_size=256, code_bits=4.0, device="cpu")
    with pytest.raises(ValueError, match="NVIDIA CUDA"):
        from_hp(w_small, group_size=256, code_bits=4.0, device="cpu:0")
    if torch.cuda.is_available():
        with pytest.raises(ValueError, match="out of range"):
            from_hp(w_small, group_size=256, code_bits=4.0, device="cuda:99")


@pytest.mark.gpu
@_nvidia
def test_from_hp_trellis_streams_mmap_2d_to_cuda(tmp_path) -> None:
    """Multi-chunk disk-mmap 2-D weights stream onto CUDA bit-exactly with bounded VRAM."""
    from_hp = ConvRotTrellisTensor.from_hp

    empty = from_hp(
        torch.empty(0, 256, dtype=torch.bfloat16), group_size=256, code_bits=4.0, device="cuda"
    )
    assert empty.device.type == "cuda"
    assert empty.bitstreams.shape == (0, TrellisLayout.from_code_bits(256, 4.0).bytes_per_block)

    rows, cols = 4200, 4096
    mmap_file = tmp_path / "trellis_w2d.bin"
    mapped = torch.from_file(
        str(mmap_file), shared=True, size=rows * cols, dtype=torch.bfloat16
    ).view(rows, cols)
    gen = torch.Generator().manual_seed(960)
    mapped.copy_(torch.randn(rows, cols, generator=gen, dtype=torch.bfloat16) * 0.02)
    rates = torch.tensor([3.0, 4.0, 5.0] * (rows // 3), dtype=torch.float32)
    act_scale = torch.tensor(0.03, device="cuda")

    _ = from_hp(mapped[:64], group_size=256, code_bits=4.0, device="cuda")
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    got_uni = from_hp(mapped, group_size=256, code_bits=4.0, device="cuda")
    torch.cuda.synchronize()
    peak_uni = torch.cuda.max_memory_allocated() - base
    assert peak_uni < 900 * 1024 * 1024
    ref_uni = from_hp(mapped.cuda(), group_size=256, code_bits=4.0)
    _assert_enc_eq(got_uni, ref_uni)
    del got_uni, ref_uni

    got_var = from_hp(
        mapped, group_size=256, code_bits=rates, act_per_tensor_scale=act_scale, device="cuda"
    )
    ref_var = from_hp(
        mapped.cuda(), group_size=256, code_bits=rates, act_per_tensor_scale=act_scale
    )
    assert got_var.device.type == "cuda"
    assert got_var.act_per_tensor_scale is act_scale
    _assert_enc_eq(got_var, ref_var, row_off=True)


@pytest.mark.gpu
@_nvidia
def test_from_hp_trellis_streams_cpu_3d_and_ldlq_to_cuda() -> None:
    """Non-contiguous 2-D, sliced 3-D, per-slot LDLQ, and error paths stream CPU -> CUDA."""
    from_hp = ConvRotTrellisTensor.from_hp
    gen = torch.Generator().manual_seed(961)

    w2_nc = (torch.randn(512, 32, generator=gen, dtype=torch.bfloat16) * 0.02).t()
    assert not w2_nc.is_contiguous()
    _assert_enc_eq(
        from_hp(w2_nc, group_size=256, code_bits=4.0, device="cuda"),
        from_hp(w2_nc.contiguous().cuda(), group_size=256, code_bits=4.0),
    )

    h_cpu = _correlated_hessian(512, seed=961)[0]
    h_gpu = TrellisHessian.from_hessian(h_cpu, group_size=256, device="cuda")
    gate_up_cpu = torch.randn(3, 32, 512, generator=gen, dtype=torch.bfloat16) * 0.02
    w3_sliced = gate_up_cpu[:, :16, :]
    assert w3_sliced.stride(0) != w3_sliced.shape[1] * w3_sliced.stride(1)
    _assert_enc_eq(
        from_hp(w3_sliced, group_size=256, code_bits=4.0, device="cuda"),
        from_hp(w3_sliced.contiguous().cuda(), group_size=256, code_bits=4.0),
    )
    _assert_enc_eq(
        from_hp(w3_sliced, group_size=256, code_bits=4.0, hessian=h_cpu, device="cuda"),
        from_hp(w3_sliced.contiguous().cuda(), group_size=256, code_bits=4.0, hessian=h_cpu),
    )
    _assert_enc_eq(
        from_hp(w3_sliced, group_size=256, code_bits=4.0, hessian=h_gpu, device="cuda"),
        from_hp(w3_sliced.contiguous().cuda(), group_size=256, code_bits=4.0, hessian=h_gpu),
    )

    w3_cpu = gate_up_cpu[:, :16, :].contiguous()
    h3_cpu = torch.stack([_correlated_hessian(512, seed=962 + i)[0] for i in range(3)], dim=0)
    _assert_enc_eq(
        from_hp(w3_cpu, group_size=256, code_bits=3.5, hessian=h3_cpu, device="cuda"),
        from_hp(w3_cpu.cuda(), group_size=256, code_bits=3.5, hessian=h3_cpu),
    )

    w2_cpu = w3_cpu[0]
    with pytest.raises(ValueError, match="does not match weight device"):
        from_hp(w2_cpu, group_size=256, code_bits=4.0, hessian=h_gpu.to("cpu"), device="cuda")
    with pytest.raises(ValueError, match="must share the weight device"):
        from_hp(
            w2_cpu,
            group_size=256,
            code_bits=4.0,
            act_per_tensor_scale=torch.tensor(0.03),
            device="cuda",
        )
    rates_gpu = torch.full((w2_cpu.shape[0],), 4.0, device="cuda")
    _assert_enc_eq(
        from_hp(w2_cpu, group_size=256, code_bits=rates_gpu, device="cuda"),
        from_hp(w2_cpu.cuda(), group_size=256, code_bits=rates_gpu),
        row_off=True,
    )
    w_bad = w2_cpu.clone()
    w_bad[-1, 5] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        from_hp(w_bad, group_size=256, code_bits=4.0, device="cuda")


class _BaddbmmBatchRecorder(TorchDispatchMode):
    """Record ``(slots, rows)`` of ``aten.baddbmm_`` LDLQ feedback updates."""

    def __init__(self) -> None:
        super().__init__()
        self.shapes: list[tuple[int, int]] = []

    def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
        if func is torch.ops.aten.baddbmm_.default:
            delta = args[1]
            self.shapes.append((int(delta.shape[0]), int(delta.shape[1])))
        return func(*args, **(kwargs or {}))


@pytest.mark.gpu
@_nvidia
@pytest.mark.usefixtures("large_device_memory")
def test_from_hp_3d_ldlq_batches_wide_raw_hessians_and_strided_shared() -> None:
    """Raw 3-D K=4096 Hessians batch under 1 GiB residency; strided 3-D + shared 2-D batches."""
    from_hp = ConvRotTrellisTensor.from_hp
    gen = torch.Generator().manual_seed(970)

    # 1. Raw 3-D per-slot Hessian at K=4096 (64 MiB/slot): 18 slots must split 16 + 2 under the
    # 1 GiB residency budget instead of throttling to slot_chunk=1, while matching per-slot.
    slots, rows, cols = 18, 16, 4096
    w_cpu = torch.randn(slots, rows, cols, generator=gen, dtype=torch.bfloat16) * 0.02
    eye = torch.eye(cols, dtype=torch.float32)
    h_list = []
    for s in range(slots):
        u = torch.randn(64, cols, generator=gen, dtype=torch.float32)
        h_list.append((u.T @ u) / 64.0 + (0.05 + 0.01 * s) * eye)
    h_cpu = torch.stack(h_list, dim=0)
    rates = torch.tensor(
        [[(2.5, 3.0, 3.5, 4.0)[(s + r) % 4] for r in range(rows)] for s in range(slots)],
        dtype=torch.float32,
    )

    # Warm up before peak-VRAM measurement so compilation/allocator overhead is excluded.
    _ = from_hp(w_cpu[:1], group_size=256, code_bits=rates[:1], hessian=h_cpu[:1], device="cuda")
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base_alloc = torch.cuda.memory_allocated()
    with _BaddbmmBatchRecorder() as rec:
        got_raw = from_hp(w_cpu, group_size=256, code_bits=rates, hessian=h_cpu, device="cuda")
    torch.cuda.synchronize()
    peak_alloc = torch.cuda.max_memory_allocated() - base_alloc
    # 16 blocks/row -> 15 baddbmm_ updates per slot chunk -> chunk 0 has 16 slots, chunk 1 has 2.
    assert rec.shapes == [(16, rows)] * 15 + [(2, rows)] * 15
    assert peak_alloc < 1600 * 1024 * 1024
    assert got_raw.slot_offsets is not None
    assert got_raw.row_offsets is not None
    for s_idx in (0, 15, 16, 17):
        per = from_hp(
            w_cpu[s_idx].cuda(),
            group_size=256,
            code_bits=rates[s_idx],
            hessian=h_cpu[s_idx],
        )
        assert per.row_offsets is not None
        b0 = int(got_raw.slot_offsets[s_idx].item())
        _assert_row_eq(got_raw, per, b0, b0 + int(per.bitstreams.numel()), s_idx, None, close=True)
        assert torch.equal(got_raw.row_offsets[s_idx], per.row_offsets)
    del got_raw, h_cpu, w_cpu

    # 2. Strided/sliced 3-D weight (e.g. gate_up[:, :R, :]) + shared 2-D Hessian (raw, full,
    # feedback-only) and data-free mixed-rate must batch all 4 slots in one flattened chunk.
    s_sh, r_sh, k_sh = 4, 16, 512
    gate_up = torch.randn(s_sh, 2 * r_sh, k_sh, generator=gen, dtype=torch.bfloat16) * 0.02
    w_sliced_cpu = gate_up[:, :r_sh, :]
    w_sliced_cuda = gate_up.cuda()[:, :r_sh, :]
    assert w_sliced_cpu.stride(0) != r_sh * w_sliced_cpu.stride(1)
    assert w_sliced_cuda.stride(0) != r_sh * w_sliced_cuda.stride(1)
    h2d_cpu = _correlated_hessian(k_sh, seed=971)[0]
    h2d_gpu = TrellisHessian.from_hessian(h2d_cpu, group_size=256, device="cuda")
    h2d_fb_only = TrellisHessian(h2d_gpu.feedback, group_size=256, block_size=256)
    rates_sh = torch.tensor(
        [[(2.0, 3.0, 4.0, 5.0)[(s + r) % 4] for r in range(r_sh)] for s in range(s_sh)],
        dtype=torch.float32,
    )
    for w_in in (w_sliced_cpu, w_sliced_cuda):
        for h_arg in (h2d_cpu, h2d_gpu, h2d_fb_only):
            for cb_arg in (3.5, rates_sh):
                with _BaddbmmBatchRecorder() as rec_sh:
                    got_sh = from_hp(
                        w_in, group_size=256, code_bits=cb_arg, hessian=h_arg, device="cuda"
                    )
                assert rec_sh.shapes == [(1, s_sh * r_sh)]
                ref_sh = from_hp(
                    w_in.contiguous(),
                    group_size=256,
                    code_bits=cb_arg,
                    hessian=h_arg,
                    device="cuda",
                )
                _assert_enc_eq(
                    got_sh,
                    ref_sh,
                    row_off=True,
                    slot_off=isinstance(cb_arg, torch.Tensor),
                    close=True,
                )
        got_df = from_hp(w_in, group_size=256, code_bits=rates_sh, device="cuda")
        ref_df = from_hp(w_in.contiguous(), group_size=256, code_bits=rates_sh, device="cuda")
        _assert_enc_eq(got_df, ref_df, row_off=True, slot_off=True)


class _FactorChunkRecorder(TorchDispatchMode):
    """Record ``(batch, cols)`` of Cholesky and ``batch`` of TRSM during Hessian factorization."""

    def __init__(self) -> None:
        super().__init__()
        self.cholesky_batches: list[tuple[int, int]] = []
        self.trsm_batches: list[int] = []

    def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
        packet = getattr(func, "overloadpacket", None)
        if packet is torch.ops.aten.linalg_cholesky_ex:
            mat = args[0]
            self.cholesky_batches.append((int(mat.shape[0]), int(mat.shape[-1])))
        elif packet is torch.ops.aten.linalg_solve_triangular:
            rhs = args[1]
            self.trsm_batches.append(int(rhs.shape[0]))
        return func(*args, **(kwargs or {}))


@pytest.mark.gpu
@_gpu
@pytest.mark.usefixtures("large_device_memory")
def test_trellis_hessian_4k_multichunk_and_asymmetric_parity() -> None:
    """Multi-chunk factorization (64 MiB wide, 32,768-row small-K) and asymmetric input parity."""
    cols = 4096
    eye = torch.eye(cols, dtype=torch.float32)
    gen = torch.Generator().manual_seed(811)
    u0 = torch.randn(32, cols, generator=gen)
    u1 = torch.randn(32, cols, generator=gen)
    skew = torch.randn(cols, cols, generator=gen) * 1e-3
    h_asym0 = (u0.T @ u0) / 32.0 + 0.1 * eye + (skew - skew.T)
    psd1 = (u1.T @ u1) / 32.0
    h_retry1 = psd1 - 2e-5 * float(psd1.diagonal().mean().item()) * eye
    h2 = torch.stack((h_asym0, h_retry1), dim=0)

    f2 = TrellisHessian.from_hessian(h2, group_size=256, damping=1e-5, device="cuda")
    assert f2.block_factors is not None
    assert f2.damping > 1e-5
    f_sym0 = TrellisHessian.from_hessian(
        0.5 * (h_asym0 + h_asym0.T), group_size=256, damping=1e-5, device="cuda"
    )
    f_ref1 = TrellisHessian.from_hessian(h_retry1, group_size=256, damping=1e-5, device="cuda")
    assert f_sym0.block_factors is not None
    assert f_ref1.block_factors is not None
    assert_close(f2.feedback[0], f_sym0.feedback, atol=2e-5, rtol=2e-5)
    assert_close(f2.block_factors[0], f_sym0.block_factors, atol=1e-5, rtol=1e-5)
    assert_close(f2.feedback[1], f_ref1.feedback, atol=2e-5, rtol=2e-5)
    assert_close(f2.block_factors[1], f_ref1.block_factors, atol=1e-5, rtol=1e-5)
    del h2, f2, f_sym0, f_ref1

    # Small-K multi-chunk: 65 x 1024x1024 (> 32 slots/chunk) and 128 x 512x512 (> 64 slots/chunk),
    # keeping batched TRSM rows <= 32,768 across CUDA and ROCm.
    for cols_s, total_slots, group_s in ((1024, 65, 256), (512, 128, 256)):
        eye_s = torch.eye(cols_s, dtype=torch.float32)
        u_s = torch.randn(32, cols_s, generator=gen)
        psd_s = (u_s.T @ u_s) / 32.0
        h_ok_s = psd_s + 0.1 * eye_s
        h_retry_s = psd_s - 2e-5 * float(psd_s.diagonal().mean().item()) * eye_s
        h_many = torch.cat(
            (h_ok_s.unsqueeze(0).expand(total_slots - 1, -1, -1), h_retry_s.unsqueeze(0)), dim=0
        )
        with _FactorChunkRecorder() as rec:
            f_many = TrellisHessian.from_hessian(
                h_many, group_size=group_s, damping=1e-5, device="cuda"
            )
        assert rec.cholesky_batches
        assert rec.trsm_batches
        assert max(b for b, _ in rec.cholesky_batches) == 32_768 // cols_s
        assert all(b * c <= 32_768 for b, c in rec.cholesky_batches)
        assert all(b * cols_s <= 32_768 for b in rec.trsm_batches)
        assert f_many.block_factors is not None
        assert f_many.damping > 1e-5
        for idx, h_ref in ((0, h_ok_s), (total_slots - 1, h_retry_s)):
            f_ref = TrellisHessian.from_hessian(
                h_ref, group_size=group_s, damping=1e-5, device="cuda"
            )
            assert f_ref.block_factors is not None
            assert_close(f_many.feedback[idx], f_ref.feedback, atol=2e-5, rtol=2e-5)
            assert_close(f_many.block_factors[idx], f_ref.block_factors, atol=1e-5, rtol=1e-5)


def _ref_schur_mb_fp64(
    w_col: _T, states: _T, row_scale: _T, base_codes: _T, l_bb: _T
) -> tuple[_T, _T]:
    """Exact FP64 PyTorch reference for lower-triangular Schur ``m_b`` refit."""
    dev = w_col.device
    numerators = compute_code_numerators(states).to(torch.int32)
    offsets = torch.arange(-8, 9, device=dev, dtype=torch.int32)
    cands = (base_codes.to(torch.int32).unsqueeze(-1) + offsets).clamp(1, 63)
    l_bb64 = l_bb.double()
    w_proj = torch.matmul((w_col / row_scale.unsqueeze(-1)).double(), l_bb64)
    best_err = torch.full(base_codes.shape, float("inf"), device=dev, dtype=torch.float64)
    best_mb = base_codes.clone()
    for ci in range(cands.shape[-1]):
        mb = cands[..., ci]
        q_i8 = ((numerators * mb.unsqueeze(-1) + 128) >> 8).to(torch.int8)
        err = (w_proj - torch.matmul(q_i8.double(), l_bb64)).square().sum(dim=-1)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_mb = torch.where(better, mb.to(torch.uint8), best_mb)
    ref_q = ((numerators * best_mb.to(torch.int32).unsqueeze(-1) + 128) >> 8).to(torch.int8)
    return best_mb, ref_q


@pytest.mark.gpu
@_nvidia
@pytest.mark.parametrize("block_size", [16, 32, 64, 128, 256])
def test_trellis_encode_refit_scale_schur_kernel_parity(block_size: int) -> None:
    """Fused lower-triangular Schur m_b refit matches FP64 reference across all block sizes."""
    num_slots, rows, num_blocks = 3, 37, 3
    cols = num_blocks * block_size
    block_idx = 1
    start, end = block_idx * block_size, (block_idx + 1) * block_size
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(1100 + block_size)

    w_col = torch.randn((num_slots, rows, block_size), generator=gen, device=dev) * 0.5
    w_orig_full = torch.randn((num_slots, rows, cols), generator=gen, device=dev) * 0.5
    states = torch.randint(
        0, 1 << 18, (num_slots, rows, block_size // 2), generator=gen, device=dev, dtype=torch.int32
    )
    row_scale = torch.rand((num_slots, rows), generator=gen, device=dev) * 0.05 + 0.01
    base_codes = torch.randint(
        1, 64, (num_slots, rows), generator=gen, device=dev, dtype=torch.uint8
    )
    # Exercise both clamp boundaries (1 and 63) inside the +-8 candidate window.
    base_codes[0, 0], base_codes[0, 1] = 1, 63
    raw = torch.randn((num_slots, num_blocks, block_size, block_size), generator=gen, device=dev)
    # Exercise real block_factors[:, block_idx] slot stride (non-contiguous across slots).
    l_bb = torch.linalg.cholesky(
        torch.matmul(raw, raw.transpose(-1, -2)) * 0.01 + torch.eye(block_size, device=dev)
    ).contiguous()[:, block_idx]
    assert l_bb.stride(0) == num_blocks * block_size * block_size

    best_mb, ref_q = _ref_schur_mb_fp64(w_col, states, row_scale, base_codes, l_bb)
    ref_delta = w_orig_full[:, :, start:end] - ref_q.to(torch.float32) * row_scale.unsqueeze(-1)

    # Exercise strided destination slices (including strided delta_out) for both write_delta modes.
    for write_delta in (False, True):
        bscales_full = torch.full((num_slots, rows, num_blocks), 255, dtype=torch.uint8, device=dev)
        q_full = torch.full((num_slots, rows, cols), -127, dtype=torch.int8, device=dev)
        delta_full = torch.full((num_slots, rows, cols), float("nan"), device=dev)
        out_codes_slice, q_slice = bscales_full[:, :, block_idx], q_full[:, :, start:end]
        delta_slice = delta_full[:, :, start:end]
        got_mb, got_q = refit_block_scale_schur(
            w_col,
            states,
            row_scale,
            base_codes,
            l_bb,
            out_codes=out_codes_slice,
            q_out=q_slice,
            w_orig=w_orig_full[:, :, start:end] if write_delta else None,
            delta_out=delta_slice if write_delta else None,
        )
        assert got_mb.data_ptr() == out_codes_slice.data_ptr()
        assert got_q.data_ptr() == q_slice.data_ptr()
        assert torch.equal(out_codes_slice, best_mb)
        assert torch.equal(q_slice, ref_q)
        # Neighboring blocks in all strided output buffers remain untouched.
        assert bool((bscales_full[:, :, 0] == 255).all())
        assert bool((bscales_full[:, :, 2] == 255).all())
        assert bool((q_full[:, :, :start] == -127).all())
        assert bool((q_full[:, :, end:] == -127).all())
        if write_delta:
            assert_close(delta_slice, ref_delta, atol=1e-6, rtol=1e-6)
            assert bool(torch.isnan(delta_full[:, :, :start]).all())
            assert bool(torch.isnan(delta_full[:, :, end:]).all())


@pytest.mark.gpu
@_nvidia
def test_refit_block_scale_schur_edge_cases_and_validation() -> None:
    """Default outputs, non-contiguous inputs, empty/degenerate L_bb, and stride/arg errors."""
    slots, rows, bs = 2, 13, 32
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(1200)
    w_col = torch.randn((slots, rows, bs), generator=gen, device=dev) * 0.5
    w_orig = torch.randn((slots, rows, bs), generator=gen, device=dev) * 0.5
    states = torch.randint(0, 1 << 18, (slots, rows, bs // 2), generator=gen, device=dev).int()
    row_scale = torch.rand((slots, rows), generator=gen, device=dev) * 0.05 + 0.01
    base_codes = torch.randint(1, 64, (slots, rows), generator=gen, device=dev, dtype=torch.uint8)
    raw = torch.randn((slots, bs, bs), generator=gen, device=dev)
    l_bb = torch.linalg.cholesky(
        torch.matmul(raw, raw.transpose(-1, -2)) * 0.01 + torch.eye(bs, device=dev)
    ).contiguous()

    # 1. Default out_codes=None / q_out=None and non-contiguous read inputs match contiguous.
    ref_mb, ref_q = refit_block_scale_schur(w_col, states, row_scale, base_codes, l_bb)
    assert ref_mb.shape == (slots, rows)
    assert ref_q.shape == (slots, rows, bs)
    nc_delta = torch.empty_like(w_orig)
    got_mb, got_q = refit_block_scale_schur(
        w_col.transpose(0, 1).contiguous().transpose(0, 1),
        states.transpose(0, 1).contiguous().transpose(0, 1),
        row_scale.t().contiguous().t(),
        base_codes.t().contiguous().t(),
        l_bb.transpose(1, 2).contiguous().transpose(1, 2),
        w_orig=w_orig.transpose(1, 2).contiguous().transpose(1, 2),
        delta_out=nc_delta,
    )
    assert torch.equal(got_mb, ref_mb)
    assert torch.equal(got_q, ref_q)
    assert_close(nc_delta, w_orig - ref_q.float() * row_scale.unsqueeze(-1), atol=1e-6, rtol=1e-6)

    # 2. Empty slots / rows return cleanly for both write_delta modes.
    for e_slots, e_rows in ((0, rows), (slots, 0)):
        ew = torch.empty((e_slots, e_rows, bs), device=dev)
        es = torch.empty((e_slots, e_rows, bs // 2), dtype=torch.int32, device=dev)
        ers = torch.empty((e_slots, e_rows), device=dev)
        ebc = torch.empty((e_slots, e_rows), dtype=torch.uint8, device=dev)
        el = torch.empty((e_slots, bs, bs), device=dev)
        ed = torch.empty_like(ew)
        emb, eq = refit_block_scale_schur(ew, es, ers, ebc, el, w_orig=ew, delta_out=ed)
        assert emb.shape == (e_slots, e_rows)
        assert eq.shape == (e_slots, e_rows, bs)

    # 3. Degenerate L_bb (0.0 and inf) stay finite, deterministic, and within [1, 63].
    for fill_val in (0.0, float("inf")):
        d_out = torch.empty_like(w_orig)
        mb_deg, q_deg = refit_block_scale_schur(
            w_col,
            states,
            row_scale,
            base_codes,
            torch.full_like(l_bb, fill_val),
            w_orig=w_orig,
            delta_out=d_out,
        )
        assert bool(((mb_deg >= 1) & (mb_deg <= 63)).all())
        assert bool(torch.isfinite(d_out).all())
        if fill_val == float("inf"):
            assert torch.equal(mb_deg, base_codes)
        assert q_deg.shape == (slots, rows, bs)

    # 4. Validation errors: partial delta args, wrong shapes, non-unit trailing strides.
    bad_q = torch.empty((slots, bs, rows), dtype=torch.int8, device=dev).transpose(1, 2)
    bad_d = torch.empty((slots, bs, rows), device=dev).transpose(1, 2)
    with pytest.raises(ValueError, match="l_bb shape"):
        refit_block_scale_schur(w_col, states, row_scale, base_codes, l_bb[:1])
    bad_kwargs: tuple[tuple[str, dict[str, Any]], ...] = (
        ("both be provided", {"w_orig": w_orig}),
        ("both be provided", {"delta_out": nc_delta}),
        ("out_codes shape", {"out_codes": base_codes[:1]}),
        ("q_out shape", {"q_out": ref_q[:1]}),
        ("w_orig shape", {"w_orig": w_orig[:1], "delta_out": nc_delta}),
        ("delta_out shape", {"w_orig": w_orig, "delta_out": nc_delta[:1]}),
        ("q_out trailing stride", {"q_out": bad_q}),
        ("delta_out trailing stride", {"w_orig": w_orig, "delta_out": bad_d}),
    )
    for match, kw in bad_kwargs:
        with pytest.raises(ValueError, match=match):
            refit_block_scale_schur(w_col, states, row_scale, base_codes, l_bb, **kw)


@pytest.mark.gpu
@_nvidia
def test_from_hp_ldlq_row_scale_matches_closed_form_hessian_optimum() -> None:
    """LDLQ residual-identity row-scale refit matches exact FP64 ``<W_rot L, q L> / ||q L||^2``."""
    # 2 slots x 4100 rows x 1024 cols > 8M _REFIT_CHUNK_WEIGHTS -> exercises r0=4096 > 0 chunking
    # with multi-slot non-contiguous w_work[:, r0:r1] slicing in _refit_row_scale_hessian.
    slots, rows, cols, bs = 2, 4100, 1024, 256
    w = _randn_w((slots, rows, cols), 1250, gen_dtype=torch.bfloat16)
    h3_cpu = torch.stack([_correlated_hessian(cols, seed=1251 + s)[0] for s in range(slots)], dim=0)
    factor = TrellisHessian.from_hessian(h3_cpu, group_size=256, block_size=bs, device="cuda")
    assert factor.block_factors is not None
    enc = ConvRotTrellisTensor.from_hp(
        w, group_size=256, code_bits=4.0, block_size=bs, hessian=factor
    )

    sample = slice(4092, rows)  # Spans the r0=4096 _refit_row_scale_hessian chunk boundary.
    w_rot = rotate_groups(w[:, sample].float(), 256)
    for s in range(slots):
        q_i8 = decode_trellis_to_int8(
            enc.bitstreams[s, sample],
            enc.block_scales[s, sample],
            torch.ones((rows - 4092, 1), device="cuda"),
            None,
            block_size=bs,
            group_size=256,
        ).qdata.double()
        full_l = factor.feedback[s].double() @ torch.block_diag(*factor.block_factors[s].double())
        u = w_rot[s].double() @ full_l
        v = q_i8 @ full_l
        opt_scale = ((u * v).sum(dim=-1) / v.square().sum(dim=-1)).float().unsqueeze(-1)
        assert_close(enc.scale[s, sample], opt_scale, rtol=1e-5, atol=1e-7)
