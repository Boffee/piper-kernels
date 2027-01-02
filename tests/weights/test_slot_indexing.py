"""Zero-copy 3-D ``dim=0`` slot indexing contracts, parity, and compile tests."""

from __future__ import annotations

import copy
import io
from collections.abc import Callable

import pytest
import torch
import torch.nn.functional as F  # noqa: N812
from torch._dynamo.testing import CompileCounterWithBackend
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv

from piper_kernels._validation import is_aligned_inplace_pair
from piper_kernels.ops import moe_ffn
from piper_kernels.weights import (
    ConvRotInt8Tensor,
    ConvRotTrellisTensor,
    Fp8Tensor,
    Mxfp4Tensor,
    Mxfp8Tensor,
    QuantizedWeight,
)
from piper_kernels.weights.trellis._encoder.dispatch import supports_encoder_device

_GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")


def _make_int8_3d(
    num_slots: int = 4,
    rows: int = 16,
    cols: int = 64,
    *,
    device: str = "cpu",
    padded: bool = False,
    seed: int = 10,
) -> ConvRotInt8Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    q_raw = torch.randint(-120, 120, (num_slots, rows, cols), generator=gen, dtype=torch.int8)
    s_raw = torch.rand((num_slots, rows, 1), generator=gen, dtype=torch.float32) * 0.05 + 0.01
    if device == "meta":
        q = torch.empty((num_slots, rows, cols), dtype=torch.int8, device="meta")
        s = torch.empty((num_slots, rows, 1), dtype=torch.float32, device="meta")
        return ConvRotInt8Tensor(q, s, group_size=64, dtype=torch.bfloat16)
    q_dev = q_raw.to(device=device)
    s_dev = s_raw.to(device=device)
    if not padded:
        return ConvRotInt8Tensor(q_dev, s_dev, group_size=64, dtype=torch.bfloat16)
    q_stride = rows * cols + 256
    s_stride = rows + 20
    q_slab = torch.zeros(96 + max(1, num_slots) * q_stride, dtype=torch.int8, device=device)
    s_slab = torch.ones(24 + max(1, num_slots) * s_stride, dtype=torch.float32, device=device)
    q_view = q_slab.as_strided((num_slots, rows, cols), (q_stride, cols, 1), 96)
    s_view = s_slab.as_strided((num_slots, rows, 1), (s_stride, 1, 1), 24)
    q_view.copy_(q_dev)
    s_view.copy_(s_dev)
    return ConvRotInt8Tensor(q_view, s_view, group_size=64, dtype=torch.bfloat16)


def _make_uniform_trellis_3d(
    num_slots: int = 4,
    rows: int = 16,
    bpr: int = 2,
    *,
    block_size: int = 64,
    bpb: int = 28,
    device: str = "cpu",
    padded: bool = False,
    seed: int = 20,
) -> ConvRotTrellisTensor:
    row_bytes = bpr * bpb
    if device == "meta":
        return ConvRotTrellisTensor(
            torch.empty((num_slots, rows, row_bytes), dtype=torch.uint8, device="meta"),
            torch.empty((num_slots, rows, bpr), dtype=torch.uint8, device="meta"),
            torch.empty((num_slots, rows, 1), dtype=torch.float32, device="meta"),
            block_size,
            64,
            dtype=torch.bfloat16,
        )
    gen = torch.Generator(device="cpu").manual_seed(seed)
    bs_raw = torch.randint(0, 256, (num_slots, rows, row_bytes), generator=gen, dtype=torch.uint8)
    bsc_raw = torch.randint(0, 64, (num_slots, rows, bpr), generator=gen, dtype=torch.uint8)
    sc_raw = torch.rand((num_slots, rows, 1), generator=gen, dtype=torch.float32) * 0.05 + 0.01
    bs_dev = bs_raw.to(device=device)
    bsc_dev = bsc_raw.to(device=device)
    sc_dev = sc_raw.to(device=device)
    if not padded:
        return ConvRotTrellisTensor(bs_dev, bsc_dev, sc_dev, block_size, 64, dtype=torch.bfloat16)
    bs_stride = rows * row_bytes + 128
    bsc_stride = rows * bpr + 20
    sc_stride = rows + 24
    bs_slab = torch.zeros(96 + max(1, num_slots) * bs_stride, dtype=torch.uint8, device=device)
    bsc_slab = torch.zeros(20 + max(1, num_slots) * bsc_stride, dtype=torch.uint8, device=device)
    sc_slab = torch.ones(28 + max(1, num_slots) * sc_stride, dtype=torch.float32, device=device)
    bs_view = bs_slab.as_strided((num_slots, rows, row_bytes), (bs_stride, row_bytes, 1), 96)
    bsc_view = bsc_slab.as_strided((num_slots, rows, bpr), (bsc_stride, bpr, 1), 20)
    sc_view = sc_slab.as_strided((num_slots, rows, 1), (sc_stride, 1, 1), 28)
    bs_view.copy_(bs_dev)
    bsc_view.copy_(bsc_dev)
    sc_view.copy_(sc_dev)
    return ConvRotTrellisTensor(bs_view, bsc_view, sc_view, block_size, 64, dtype=torch.bfloat16)


def _make_varrow_trellis_3d(
    num_slots: int = 4,
    rows: int = 16,
    *,
    device: str = "cpu",
    seed: int = 30,
) -> ConvRotTrellisTensor:
    bpr = 1
    row_bytes = 36
    slot_bytes = rows * row_bytes
    if device == "meta":
        return ConvRotTrellisTensor(
            torch.empty((num_slots * slot_bytes,), dtype=torch.uint8, device="meta"),
            torch.empty((num_slots, rows, bpr), dtype=torch.uint8, device="meta"),
            torch.empty((num_slots, rows, 1), dtype=torch.float32, device="meta"),
            64,
            64,
            dtype=torch.bfloat16,
            row_offsets=torch.empty((num_slots, rows + 1), dtype=torch.int32, device="meta"),
            slot_offsets=torch.empty((num_slots,), dtype=torch.int64, device="meta"),
        )
    gen = torch.Generator(device="cpu").manual_seed(seed)
    bs = torch.randint(0, 256, (num_slots * slot_bytes,), generator=gen, dtype=torch.uint8).to(
        device
    )
    bsc = torch.randint(0, 64, (num_slots, rows, bpr), generator=gen, dtype=torch.uint8).to(device)
    sc = (torch.rand((num_slots, rows, 1), generator=gen, dtype=torch.float32) * 0.05 + 0.01).to(
        device
    )
    roff = (
        torch.arange(rows + 1, dtype=torch.int32)
        .mul(row_bytes)
        .unsqueeze(0)
        .expand(num_slots, -1)
        .contiguous()
        .to(device)
    )
    soff = (torch.arange(num_slots, dtype=torch.int64) * slot_bytes).to(device)
    return ConvRotTrellisTensor(
        bs,
        bsc,
        sc,
        64,
        64,
        dtype=torch.bfloat16,
        row_offsets=roff,
        slot_offsets=soff,
    )


def _make_fp8_3d(
    num_slots: int = 4,
    rows: int = 16,
    cols: int = 64,
    *,
    scale_kind: str = "per_row_3d",
    device: str = "cpu",
    padded: bool = False,
    seed: int = 40,
) -> Fp8Tensor:
    block_shape: tuple[int, int] | None = None
    scale_shape_map: dict[str, tuple[int, ...]] = {
        "global_0d": (),
        "global_1d": (1,),
        "global_2d": (1, 1),
        "global_3d": (1, 1, 1),
        "per_slot_1d": (num_slots,),
        "per_slot_2d": (num_slots, 1),
        "per_slot_3d": (num_slots, 1, 1),
        "per_row_2d": (num_slots, rows),
        "per_row_3d": (num_slots, rows, 1),
        "block_inferred": (num_slots, 2, 2),
        "block_explicit": (num_slots, 2, 2),
        "block_explicit_single": (num_slots, 1, 1),
    }
    scale_shape = scale_shape_map[scale_kind]
    if scale_kind == "block_explicit":
        block_shape = (8, 32)
    elif scale_kind == "block_explicit_single":
        block_shape = (128, 128)
    if device == "meta":
        return Fp8Tensor(
            torch.empty((num_slots, rows, cols), dtype=torch.float8_e4m3fn, device="meta"),
            torch.empty(scale_shape, dtype=torch.float32, device="meta"),
            dtype=torch.bfloat16,
            block_shape=block_shape,
        )
    gen = torch.Generator(device="cpu").manual_seed(seed)
    q_dev = (
        (torch.randn((num_slots, rows, cols), generator=gen) * 0.5)
        .to(torch.float8_e4m3fn)
        .to(device=device)
    )
    s_dev = (torch.rand(scale_shape, generator=gen, dtype=torch.float32) * 0.5 + 0.1).to(
        device=device
    )
    if not padded:
        return Fp8Tensor(q_dev, s_dev, dtype=torch.bfloat16, block_shape=block_shape)
    q_stride = rows * cols + 128
    q_slab = torch.zeros(
        64 + max(1, num_slots) * q_stride, dtype=torch.float8_e4m3fn, device=device
    )
    q_view = q_slab.as_strided((num_slots, rows, cols), (q_stride, cols, 1), 64)
    q_view.copy_(q_dev)
    if s_dev.ndim >= 2 and s_dev.shape[0] == num_slots and not scale_kind.startswith("global_"):
        s_inner = int(s_dev[0].numel()) if num_slots > 0 else 1
        s_stride = s_inner + 8
        s_slab = torch.ones(16 + max(1, num_slots) * s_stride, dtype=torch.float32, device=device)
        s_strides = (s_stride, *s_dev.stride()[1:])
        s_view = s_slab.as_strided(scale_shape, s_strides, 16)
        s_view.copy_(s_dev)
        s_dev = s_view
    return Fp8Tensor(q_view, s_dev, dtype=torch.bfloat16, block_shape=block_shape)


def _make_mxfp_3d(
    cls: type[Mxfp4Tensor] | type[Mxfp8Tensor],
    num_slots: int = 4,
    rows: int = 16,
    cols: int = 64,
    *,
    device: str = "cpu",
    padded: bool = False,
    seed: int = 50,
) -> Mxfp4Tensor | Mxfp8Tensor:
    is_mxfp4 = cls is Mxfp4Tensor
    q_cols = cols // 2 if is_mxfp4 else cols
    s_cols = cols // 32
    q_dtype = torch.uint8 if is_mxfp4 else torch.float8_e4m3fn
    if device == "meta":
        return cls(
            torch.empty((num_slots, rows, q_cols), dtype=q_dtype, device="meta"),
            torch.empty((num_slots, rows, s_cols), dtype=torch.uint8, device="meta"),
            dtype=torch.bfloat16,
        )
    gen = torch.Generator(device="cpu").manual_seed(seed)
    if is_mxfp4:
        q_dev = torch.randint(
            0, 256, (num_slots, rows, q_cols), generator=gen, dtype=torch.uint8
        ).to(device=device)
    else:
        q_dev = (
            (torch.randn((num_slots, rows, q_cols), generator=gen) * 0.5)
            .to(torch.float8_e4m3fn)
            .to(device=device)
        )
    s_dev = torch.randint(120, 136, (num_slots, rows, s_cols), generator=gen, dtype=torch.uint8).to(
        device=device
    )
    if not padded:
        return cls(q_dev, s_dev, dtype=torch.bfloat16)
    q_stride = rows * q_cols + 64
    s_stride = rows * s_cols + 16
    q_slab = torch.zeros(32 + max(1, num_slots) * q_stride, dtype=q_dtype, device=device)
    s_slab = torch.full((16 + max(1, num_slots) * s_stride,), 127, dtype=torch.uint8, device=device)
    q_view = q_slab.as_strided((num_slots, rows, q_cols), (q_stride, q_cols, 1), 32)
    s_view = s_slab.as_strided((num_slots, rows, s_cols), (s_stride, s_cols, 1), 16)
    q_view.copy_(q_dev)
    s_view.copy_(s_dev)
    return cls(q_view, s_view, dtype=torch.bfloat16)


_FORMAT_FACTORIES: list[tuple[str, Callable[..., QuantizedWeight]]] = [
    ("int8", _make_int8_3d),
    ("trellis_uniform", _make_uniform_trellis_3d),
    ("fp8_per_slot_1d", lambda **kw: _make_fp8_3d(scale_kind="per_slot_1d", **kw)),
    ("fp8_per_row_3d", lambda **kw: _make_fp8_3d(scale_kind="per_row_3d", **kw)),
    ("fp8_block_explicit", lambda **kw: _make_fp8_3d(scale_kind="block_explicit", **kw)),
    ("mxfp4", lambda **kw: _make_mxfp_3d(Mxfp4Tensor, **kw)),
    ("mxfp8", lambda **kw: _make_mxfp_3d(Mxfp8Tensor, **kw)),
]


def _assert_zero_copy_alias(view: QuantizedWeight, base: QuantizedWeight) -> None:
    assert type(view) is type(base)
    assert view.dtype is base.dtype
    assert view.device == base.device
    assert torch._C._is_alias_of(view, base)
    view_names, view_meta = view.__tensor_flatten__()
    base_names, base_meta = base.__tensor_flatten__()
    assert view_names == base_names
    assert view_meta == base_meta
    for name in view_names:
        assert torch._C._is_alias_of(getattr(view, name), getattr(base, name))


@pytest.mark.parametrize("padded", [False, True], ids=["contig", "padded_slab"])
@pytest.mark.parametrize(
    ("name", "factory"), _FORMAT_FACTORIES, ids=[n for n, _ in _FORMAT_FACTORIES]
)
def test_slot_select_slice_and_unbind_parity_across_formats(
    name: str, factory: Callable[..., QuantizedWeight], padded: bool
) -> None:
    del name
    w = factory(num_slots=4, padded=padded)
    full = w.dequantize(torch.float32)

    # Select (positive, negative, method, ellipsis).
    for idx, actual in [
        (0, w[0]),
        (2, w.select(0, 2)),
        (3, w[-1]),
        (1, w.select(-3, -3)),
        (2, w[2, ...]),
    ]:
        _assert_zero_copy_alias(actual, w)
        assert actual.shape == w.shape[1:]
        assert torch.equal(actual.dequantize(torch.float32), full[idx])

    # Slice / narrow / full / trailing colon / ellipsis.
    for sl, actual in [
        (slice(1, 3), w[1:3]),
        (slice(None), w[:]),
        (slice(-3, -1), w[-3:-1]),
        (slice(1, 3), w.narrow(0, 1, 2)),
        (slice(1, 3), w.narrow(-3, 1, 2)),
        (slice(1, 3), w[1:3, :]),
        (slice(1, 3), w[1:3, ...]),
        (slice(2, 2), w[2:2]),
        (slice(3, 1), w[3:1]),
        (slice(5, 10), w[5:10]),
        (slice(-10, 2), w[-10:2]),
    ]:
        _assert_zero_copy_alias(actual, w)
        assert actual.shape == full[sl].shape
        assert torch.equal(actual.dequantize(torch.float32), full[sl])

    # Unbind + iteration + stack/cat round-trip.
    unbound = torch.unbind(w, 0)
    assert len(unbound) == 4
    assert len(w.unbind(-3)) == 4
    iterated = list(w)
    assert len(iterated) == 4
    for i, (u, it) in enumerate(zip(unbound, iterated, strict=True)):
        _assert_zero_copy_alias(u, w)
        _assert_zero_copy_alias(it, w)
        assert torch.equal(u.dequantize(torch.float32), full[i])
        assert torch.equal(it.dequantize(torch.float32), full[i])
    assert torch.equal(torch.stack(list(w), dim=0).dequantize(torch.float32), full)
    assert torch.equal(torch.cat([w[:2], w[2:]], dim=0).dequantize(torch.float32), full)

    # Chained views: slice -> select, slice -> slice, select -> transpose/view/unsqueeze.
    sub = w[1:4]
    _assert_zero_copy_alias(sub[1], w)
    assert torch.equal(sub[1].dequantize(torch.float32), full[2])
    _assert_zero_copy_alias(sub[1:3], w)
    assert torch.equal(sub[1:3].dequantize(torch.float32), full[2:4])
    slot2 = w[2]
    assert slot2.t().shape == (w.shape[2], w.shape[1])
    assert torch._C._is_alias_of(slot2.t(), w)
    assert torch._C._is_alias_of(slot2.view(slot2.shape), w)
    assert torch.equal(slot2.unsqueeze(0).dequantize(torch.float32), full[2:3])


@pytest.mark.parametrize(
    "scale_kind",
    [
        "per_slot_1d",
        "per_slot_2d",
        "per_slot_3d",
        "per_row_2d",
        "per_row_3d",
        "block_inferred",
        "block_explicit",
        "block_explicit_single",
    ],
)
def test_fp8_per_slot_scale_layouts_and_single_slot_indexing(scale_kind: str) -> None:
    for num_slots in (1, 4):
        w = _make_fp8_3d(num_slots=num_slots, scale_kind=scale_kind)
        full = w.dequantize(torch.float32)
        for i in range(num_slots):
            slot = w[i]
            _assert_zero_copy_alias(slot, w)
            assert slot.shape == (16, 64)
            assert torch.equal(slot.dequantize(torch.float32), full[i])
        empty = w[num_slots:num_slots]
        _assert_zero_copy_alias(empty, w)
        assert empty.shape == (0, 16, 64)
        assert empty.scale.shape[0] == 0
        assert torch.equal(empty.dequantize(torch.float32), full[num_slots:num_slots])
        if num_slots == 4:
            one = w[2:3]
            _assert_zero_copy_alias(one, w)
            chained = one[0]
            assert chained.scale.shape == w[2].scale.shape
            assert torch.equal(chained.dequantize(torch.float32), full[2])
            # Chained empty slice from 1-slot view must slice scale to 0 (never mutate slot 2).
            dst = _make_fp8_3d(num_slots=4, scale_kind=scale_kind, seed=41)
            dst_before = dst.dequantize(torch.float32).clone()
            dst_empty = dst[2:3][0:0]
            assert dst_empty.shape == (0, 16, 64)
            assert dst_empty.scale.shape[0] == 0
            dst_empty.copy_(w[1:2][0:0])
            assert torch.equal(dst.dequantize(torch.float32), dst_before)
            dst[2:3][0].copy_(w[1])
            assert torch.equal(dst[2].dequantize(torch.float32), full[1])
            for untouched in (0, 1, 3):
                assert torch.equal(dst[untouched].dequantize(torch.float32), dst_before[untouched])

    # 2-D global-scalar Fp8Tensor promoted via unsqueeze(0) has per-slot dim=0 and round-trips.
    q2 = torch.randn((16, 64)).to(torch.float8_e4m3fn)
    for scale_shape in ((), (1,), (1, 1)):
        w2 = Fp8Tensor(q2, torch.full(scale_shape, 0.5, dtype=torch.float32), dtype=torch.bfloat16)
        promoted = w2.unsqueeze(0)
        assert promoted.scale.shape == (1, *scale_shape)
        assert promoted[0].scale.shape == scale_shape
        assert torch.equal(promoted[0].dequantize(torch.float32), w2.dequantize(torch.float32))
        assert promoted[0:0].scale.shape == (0, *scale_shape)


@pytest.mark.parametrize(
    ("scale_kind", "num_slots"),
    [
        ("global_0d", 4),
        ("global_0d", 1),
        ("global_0d", 0),
        ("global_1d", 4),
        ("global_1d", 0),
        ("global_2d", 4),
        ("global_2d", 0),
        ("global_3d", 4),
        ("global_3d", 0),
    ],
)
def test_fp8_shared_global_scalar_rejects_slot_indexing(scale_kind: str, num_slots: int) -> None:
    for device in ("cpu", "meta"):
        w = _make_fp8_3d(num_slots=num_slots, scale_kind=scale_kind, device=device)
        ops = [
            lambda x=w: x.select(0, 0),
            lambda x=w: x[:],
            lambda x=w: x[0:0],
            lambda x=w: x.unbind(0),
        ]
        if num_slots > 0:
            ops.insert(0, lambda x=w: x[0])
        for op in ops:
            with pytest.raises(NotImplementedError, match="per-slot scales"):
                op()


@pytest.mark.parametrize(
    ("name", "factory"), _FORMAT_FACTORIES, ids=[n for n, _ in _FORMAT_FACTORIES]
)
def test_zero_slot_3d_weights_indexing(name: str, factory: Callable[..., QuantizedWeight]) -> None:
    del name
    w0 = factory(num_slots=0)
    assert w0[:].shape == w0.shape
    assert w0[0:0].shape == w0.shape
    assert w0.narrow(0, 0, 0).shape == w0.shape
    assert torch.unbind(w0, 0) == ()
    assert list(w0) == []
    with pytest.raises(IndexError):
        _ = w0[0]


@pytest.mark.parametrize(
    ("name", "factory"),
    [
        ("int8", _make_int8_3d),
        ("trellis_uniform", _make_uniform_trellis_3d),
        ("fp8_per_row", lambda **kw: _make_fp8_3d(scale_kind="per_row_3d", **kw)),
        ("mxfp4", lambda **kw: _make_mxfp_3d(Mxfp4Tensor, **kw)),
        ("mxfp8", lambda **kw: _make_mxfp_3d(Mxfp8Tensor, **kw)),
    ],
)
def test_inplace_copy_clone_contiguous_and_serialization_on_views(
    name: str, factory: Callable[..., QuantizedWeight]
) -> None:
    del name
    dst = factory(num_slots=4, padded=True, seed=101)
    src = factory(num_slots=4, padded=False, seed=202)
    orig = dst.dequantize(torch.float32).clone()
    src_ref = src.dequantize(torch.float32)

    # In-place copy into a single selected slot mutates only that slot.
    dst[2].copy_(src[1])
    after_single = dst.dequantize(torch.float32)
    assert torch.equal(after_single[0], orig[0])
    assert torch.equal(after_single[1], orig[1])
    assert torch.equal(after_single[2], src_ref[1])
    assert torch.equal(after_single[3], orig[3])

    # In-place copy into a 3-D slice mutates only that slice.
    dst[0:2].copy_(src[2:4])
    after_slice = dst.dequantize(torch.float32)
    assert torch.equal(after_slice[0:2], src_ref[2:4])
    assert torch.equal(after_slice[2], src_ref[1])
    assert torch.equal(after_slice[3], orig[3])

    # Clone, contiguous, deepcopy, and torch.save/torch.load round-trip on views.
    for view in (dst[2], dst[1:3]):
        cloned = view.clone()
        assert not torch._C._is_alias_of(cloned, dst)
        assert torch.equal(cloned.dequantize(torch.float32), view.dequantize(torch.float32))
        compacted = view.contiguous()
        assert torch.equal(compacted.dequantize(torch.float32), view.dequantize(torch.float32))
        dc = copy.deepcopy(view)
        assert not torch._C._is_alias_of(dc, dst)
        assert torch.equal(dc.dequantize(torch.float32), view.dequantize(torch.float32))
        buf = io.BytesIO()
        torch.save(view, buf)
        buf.seek(0)
        with torch.serialization.safe_globals([type(view)]):
            loaded = torch.load(buf, weights_only=True)
        assert torch.equal(loaded.dequantize(torch.float32), view.dequantize(torch.float32))


def test_copy_validates_overlap_and_mutability_before_mutating() -> None:
    # 1. Overlapping scale while qdata is disjoint fails without partially mutating dst.qdata.
    q_dst = torch.zeros((2, 4, 64), dtype=torch.int8)
    q_src = torch.full((2, 4, 64), 7, dtype=torch.int8)
    s_slab = torch.arange(3 * 4, dtype=torch.float32).reshape(3, 4, 1) + 1.0
    s_before = s_slab.clone()
    dst = ConvRotInt8Tensor(q_dst, s_slab[1:3], 64)
    src = ConvRotInt8Tensor(q_src, s_slab[0:2], 64)
    with pytest.raises(RuntimeError, match="overlapping storage tensors"):
        dst.copy_(src)
    assert torch.equal(q_dst, torch.zeros_like(q_dst))
    assert torch.equal(s_slab, s_before)

    # 2. Cross-tensor overlap (dst.qdata overlaps src.scale) fails before mutating dst.
    slab = torch.zeros(1024, dtype=torch.uint8)
    q_dst_c = slab[:256].view(torch.int8).view(4, 64)
    s_src_c = slab[:16].view(torch.float32).view(4, 1)
    s_src_c.fill_(3.25)
    q_dst_before = q_dst_c.clone()
    s_dst_c = torch.ones((4, 1), dtype=torch.float32)
    dst_c = ConvRotInt8Tensor(q_dst_c, s_dst_c, 64)
    src_c = ConvRotInt8Tensor(torch.full((4, 64), 11, dtype=torch.int8), s_src_c, 64)
    with pytest.raises(RuntimeError, match="overlapping storage tensors"):
        dst_c.copy_(src_c)
    assert torch.equal(q_dst_c, q_dst_before)
    assert torch.equal(s_dst_c, torch.ones_like(s_dst_c))

    # 3. Overlapping destination storage tensors (dst.qdata overlaps dst.scale) fail closed.
    dst_alias = ConvRotInt8Tensor(q_dst_c, s_src_c, 64)
    src_clean = ConvRotInt8Tensor(torch.full((4, 64), 5, dtype=torch.int8), torch.ones(4, 1), 64)
    with pytest.raises(RuntimeError, match="overlapping destination storage tensors"):
        dst_alias.copy_(src_clean)
    assert torch.equal(q_dst_c, q_dst_before)

    # 4. Mixed inference-mode destination rejects outside inference_mode before mutating qdata.
    q_dst_m = torch.zeros((4, 64), dtype=torch.int8)
    with torch.inference_mode():
        s_inf = torch.ones((4, 1), dtype=torch.float32)
    dst_m = ConvRotInt8Tensor(q_dst_m, s_inf, 64)
    src_m = ConvRotInt8Tensor(torch.full((4, 64), 9, dtype=torch.int8), torch.full((4, 1), 2.0), 64)
    with pytest.raises(RuntimeError, match="Cannot mutate inference"):
        dst_m.copy_(src_m)
    assert torch.equal(q_dst_m, torch.zeros_like(q_dst_m))
    assert torch.equal(s_inf, torch.ones_like(s_inf))

    # 5. Valid disjoint same-slab copies, identical self-copies, and inference_mode view copies.
    w_slab = _make_int8_3d(num_slots=4, padded=True, seed=303)
    ref = w_slab.dequantize(torch.float32).clone()
    with pytest.raises(RuntimeError, match="overlapping storage tensors"):
        w_slab[1:3].copy_(w_slab[0:2])
    assert torch.equal(w_slab.dequantize(torch.float32), ref)
    w_slab.copy_(w_slab)
    w_slab.detach().copy_(w_slab)
    w_slab[1].copy_(w_slab[1])
    assert torch.equal(w_slab.dequantize(torch.float32), ref)
    w_slab[2:4].copy_(w_slab[0:2])
    assert torch.equal(w_slab.dequantize(torch.float32)[2:4], ref[0:2])
    with torch.inference_mode():
        w_slab[0].copy_(w_slab[2])
    assert torch.equal(w_slab.dequantize(torch.float32)[0], ref[0])


def test_copy_meta_fake_and_compile_self_and_overlap() -> None:
    def _make_symbolic_weight(device: str, *, padded: bool) -> ConvRotInt8Tensor:
        if not padded:
            q = torch.empty((4, 8, 64), dtype=torch.int8, device=device)
            s = torch.empty((4, 8, 1), dtype=torch.float32, device=device)
        else:
            q = torch.empty(96 + 4 * 768, dtype=torch.int8, device=device).as_strided(
                (4, 8, 64), (768, 64, 1), 96
            )
            s = torch.empty(24 + 4 * 28, dtype=torch.float32, device=device).as_strided(
                (4, 8, 1), (28, 1, 1), 24
            )
        return ConvRotInt8Tensor(q, s, 64, dtype=torch.bfloat16)

    def _assert_symbolic_copy_contract(device: str) -> None:
        for padded in (False, True):
            w = _make_symbolic_weight(device, padded=padded)
            w.copy_(w)
            w.detach().copy_(w)
            w[1].copy_(w[1])
            w[2:4].copy_(w[0:2])
            with pytest.raises(RuntimeError, match="overlapping storage tensors"):
                w[1:3].copy_(w[0:2])

    # 1. Meta weights (3-D contiguous/padded, 2-D with 0-D act_scale, 1-slot stride-0 mismatch).
    _assert_symbolic_copy_contract("meta")
    w2_meta = ConvRotInt8Tensor(
        torch.empty((8, 64), dtype=torch.int8, device="meta"),
        torch.empty((8, 1), dtype=torch.float32, device="meta"),
        64,
        dtype=torch.bfloat16,
        act_per_tensor_scale=torch.empty((), dtype=torch.float32, device="meta"),
    )
    w2_meta.detach().copy_(w2_meta)

    q_m = torch.empty(4 * 512, dtype=torch.int8, device="meta")
    s_m = torch.empty(4 * 8, dtype=torch.float32, device="meta")
    wa = ConvRotInt8Tensor(
        q_m.as_strided((1, 8, 64), (512, 64, 1), 512),
        s_m.as_strided((1, 8, 1), (8, 1, 1), 8),
        64,
    )
    wb = ConvRotInt8Tensor(
        q_m.as_strided((1, 8, 64), (1024, 64, 1), 512),
        s_m.as_strided((1, 8, 1), (16, 1, 1), 8),
        64,
    )
    wa.copy_(wb)

    # 2. Standalone FakeTensorMode (concrete and symbolic ShapeEnv).
    with FakeTensorMode():
        _assert_symbolic_copy_contract("cpu")

    shape_env = ShapeEnv()
    with FakeTensorMode(shape_env=shape_env):
        sym_rows = shape_env.create_unbacked_symint()
        q_sym = torch.empty((4, sym_rows, 64), dtype=torch.int8, device="cpu")
        s_sym = torch.empty((4, sym_rows, 1), dtype=torch.float32, device="cpu")
        assert not is_aligned_inplace_pair(q_sym, q_sym.detach(), require_contiguous=False)
        w_sym = ConvRotInt8Tensor(q_sym, s_sym, 64)
        w_sym.copy_(w_sym)
        w_sym.detach().copy_(w_sym)
        w_sym[1].copy_(w_sym[1])

    # 3. Direct is_aligned_inplace_pair strided contract.
    w_slab = _make_int8_3d(num_slots=4, padded=True, seed=303)
    with pytest.raises(ValueError, match="flatten_groups requires require_contiguous=True"):
        is_aligned_inplace_pair(
            w_slab.qdata, w_slab.qdata, flatten_groups=True, require_contiguous=False
        )
    assert not is_aligned_inplace_pair(w_slab.qdata, w_slab.qdata.detach(), require_contiguous=True)
    assert is_aligned_inplace_pair(w_slab.qdata, w_slab.qdata.detach(), require_contiguous=False)


def test_copy_compile_self_disjoint_and_overlap() -> None:
    for dynamic in (False, True):
        w_comp = _make_int8_3d(num_slots=4, padded=True, seed=304)
        ref_comp = w_comp.dequantize(torch.float32).clone()
        torch._dynamo.reset()

        @torch.compile(backend="aot_eager", fullgraph=True, dynamic=dynamic)
        def _compiled_copy(x: ConvRotInt8Tensor) -> torch.Tensor:
            x.copy_(x)
            x.detach().copy_(x)
            x[1].copy_(x[1])
            x[2:4].copy_(x[0:2])
            return x.dequantize(torch.float32)

        got_comp = _compiled_copy(w_comp)
        assert torch.equal(got_comp[:2], ref_comp[:2])
        assert torch.equal(got_comp[2:4], ref_comp[:2])

    w_ov = _make_int8_3d(num_slots=4, padded=True, seed=305)
    torch._dynamo.reset()

    @torch.compile(backend="aot_eager", fullgraph=True, dynamic=False)
    def _compiled_overlap(x: ConvRotInt8Tensor) -> torch.Tensor:
        x[1:3].copy_(x[0:2])
        return x.dequantize(torch.float32)

    with pytest.raises(Exception, match="overlapping storage tensors"):
        _compiled_overlap(w_ov)


def test_inference_mode_views_preserve_aliasing_and_inference_flag() -> None:
    w_outer = _make_int8_3d(num_slots=4, padded=True)
    with torch.inference_mode():
        v_sel = w_outer[2]
        v_sl = w_outer[1:3]
        v_unb = w_outer.unbind(0)
        assert not v_sel.is_inference()
        assert not v_sl.is_inference()
        _assert_zero_copy_alias(v_sel, w_outer)
        _assert_zero_copy_alias(v_sl, w_outer)
        assert all(not u.is_inference() and torch._C._is_alias_of(u, w_outer) for u in v_unb)

        w_inner = _make_int8_3d(num_slots=4)
        assert w_inner.is_inference()
        assert w_inner[2].is_inference()
        assert w_inner[1:3].is_inference()
        _assert_zero_copy_alias(w_inner[2], w_inner)


def test_slot_indexing_rejections_and_error_types() -> None:
    w3 = _make_int8_3d(num_slots=4)
    w2 = w3[0].clone()
    w5 = ConvRotInt8Tensor.from_quantized(
        torch.zeros(4, 3, 3, 3, 64, dtype=torch.int8),
        torch.ones(4, 1, dtype=torch.float32),
        group_size=64,
        act_per_tensor_scale=torch.tensor(1.0, dtype=torch.float32),
    )

    # 2-D, 5-D, and transposed weights reject select / slice / unbind.
    for bad in (w2, w2.t(), w5):
        for op in (
            lambda x=bad: x[0],
            lambda x=bad: x[:1],
            lambda x=bad: x.unbind(0),
            lambda x=bad: x.narrow(0, 0, 1),
        ):
            with pytest.raises(NotImplementedError):
                op()

    # Non-dim=0 on 3-D raises NotImplementedError.
    for op in (
        lambda: w3.select(1, 0),
        lambda: w3.select(2, 0),
        lambda: w3.select(-1, 0),
        lambda: w3.select(-2, 0),
        lambda: w3[:, 0],
        lambda: w3[:, :4],
        lambda: w3[:, :, :4],
        lambda: w3.narrow(1, 0, 4),
        lambda: w3.narrow(2, 0, 4),
        lambda: w3.unbind(1),
        lambda: w3.unbind(-1),
    ):
        with pytest.raises(NotImplementedError, match="dim=0"):
            op()

    # Out-of-range dim and out-of-range select index raise IndexError.
    for op in (
        lambda: w3.select(3, 0),
        lambda: w3.select(-4, 0),
        lambda: torch.ops.aten.slice.Tensor(w3, 3, 0, 1, 1),
        lambda: w3.unbind(3),
        lambda: w3[4],
        lambda: w3[-5],
    ):
        with pytest.raises(IndexError):
            op()

    # Non-int dim raises TypeError.
    for op in (
        lambda: w3.select(None, 0),  # type: ignore[arg-type]
        lambda: w3.narrow(None, 0, 1),  # type: ignore[arg-type]
        lambda: w3.unbind(None),  # type: ignore[arg-type]
    ):
        with pytest.raises(TypeError):
            op()

    # Step != 1: step > 1 -> NotImplementedError; step <= 0 -> ValueError.
    for op in (
        lambda: w3[::2],
        lambda: torch.ops.aten.slice.Tensor(w3, 0, 0, 4, 2),
    ):
        with pytest.raises(NotImplementedError, match="step=1"):
            op()
    for op in (
        lambda: w3[::-1],
        lambda: torch.ops.aten.slice.Tensor(w3, 0, 0, 4, 0),
        lambda: torch.ops.aten.slice.Tensor(w3, 0, 0, 4, -1),
    ):
        with pytest.raises(ValueError, match="greater than zero"):
            op()

    # Variable-row 3-D Trellis (including 0-slot) rejects select, slice, and unbind.
    for num_slots in (4, 0):
        v3 = _make_varrow_trellis_3d(num_slots=num_slots)
        varrow_ops = [
            lambda x=v3: x.select(0, 0),
            lambda x=v3: x[:],
            lambda x=v3: x[0:0],
            lambda x=v3: x.unbind(0),
            lambda x=v3: list(x),
        ]
        if num_slots > 0:
            varrow_ops.insert(0, lambda x=v3: x[0])
        for op in varrow_ops:
            with pytest.raises(NotImplementedError, match="uniform storage"):
                op()
        if num_slots == 0:
            with pytest.raises(IndexError):
                _ = v3[0]


@pytest.mark.parametrize(
    ("name", "factory"), _FORMAT_FACTORIES, ids=[n for n, _ in _FORMAT_FACTORIES]
)
def test_meta_and_fake_tensor_slot_indexing(
    name: str, factory: Callable[..., QuantizedWeight]
) -> None:
    del name
    w_meta = factory(num_slots=4, device="meta")
    assert w_meta[2].device.type == "meta"
    assert w_meta[2].shape == w_meta.shape[1:]
    assert w_meta[1:3].shape == (2, *w_meta.shape[1:])
    assert len(w_meta.unbind(0)) == 4

    with FakeTensorMode():
        w_fake = factory(num_slots=4, device="meta")
        assert w_fake[-1].shape == w_fake.shape[1:]
        assert w_fake[1:-1].shape == (2, *w_fake.shape[1:])
        assert len(w_fake.unbind(0)) == 4

    v_meta = _make_varrow_trellis_3d(num_slots=4, device="meta")
    with pytest.raises(NotImplementedError, match="uniform storage"):
        _ = v_meta[0]


@pytest.mark.gpu
@_GPU
def test_gpu_slot_indexing_zero_sync_linear_and_cuda_graph() -> None:
    x = torch.randn(5, 128, device="cuda", dtype=torch.bfloat16) * 0.2
    w_i8_gpu = _make_int8_3d(num_slots=4, rows=32, cols=128, device="cuda", padded=True)
    w_tr_gpu = _make_uniform_trellis_3d(
        num_slots=4, rows=32, bpr=2, block_size=64, bpb=28, device="cuda", padded=True
    )
    v_tr_gpu = _make_varrow_trellis_3d(num_slots=4, rows=32, device="cuda")
    fp8_global_gpu = _make_fp8_3d(
        num_slots=4, rows=32, cols=128, scale_kind="global_0d", device="cuda"
    )

    # Zero host syncs on GPU slot indexing & unsupported-layout rejections.
    prev_sync = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        for w3 in (w_i8_gpu, w_tr_gpu):
            _ = w3[2]
            _ = w3[1:3]
            _ = w3.unbind(0)
        with pytest.raises(NotImplementedError, match="uniform storage"):
            _ = v_tr_gpu[0]
        with pytest.raises(NotImplementedError, match="uniform storage"):
            _ = v_tr_gpu[:]
        with pytest.raises(NotImplementedError, match="uniform storage"):
            _ = v_tr_gpu.unbind(0)
        with pytest.raises(NotImplementedError, match="per-slot scales"):
            _ = fp8_global_gpu[0]
        with pytest.raises(NotImplementedError, match="per-slot scales"):
            _ = fp8_global_gpu[:]
        with pytest.raises(NotImplementedError, match="per-slot scales"):
            _ = fp8_global_gpu.unbind(0)
    finally:
        torch.cuda.set_sync_debug_mode(prev_sync)

    # F.linear parity + CUDA Graph capture/replay on padded slabs (bs=64 & bs=256).
    for w3 in (w_i8_gpu, w_tr_gpu):
        for i in range(4):
            torch.testing.assert_close(
                F.linear(x, w3[i]), F.linear(x, w3[i].clone()), rtol=0, atol=0
            )
        w_slot = w3[2]
        x_g = x.clone()
        _ = F.linear(x_g, w_slot)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            y_g = F.linear(x_g, w_slot)
        x_g.copy_(torch.randn_like(x_g) * 0.2)
        graph.replay()
        torch.testing.assert_close(y_g, F.linear(x_g, w_slot.clone()), rtol=0, atol=0)
    w_bs256 = _make_uniform_trellis_3d(
        num_slots=4, rows=32, bpr=1, block_size=256, bpb=112, device="cuda", padded=True
    )
    x256 = torch.randn(3, 256, device="cuda", dtype=torch.bfloat16) * 0.2
    for i in range(4):
        torch.testing.assert_close(
            F.linear(x256, w_bs256[i]), F.linear(x256, w_bs256[i].clone()), rtol=0, atol=0
        )


@pytest.mark.gpu
@_GPU
def test_gpu_slot_indexing_transfer_update_moe_and_from_hp() -> None:
    # Single-slot .to("cuda") transfers only slot i (not the full 3-D buffer).
    w_cpu = _make_int8_3d(num_slots=4, rows=32, cols=128, device="cpu")
    slot_gpu = w_cpu[2].to("cuda")
    assert slot_gpu.shape == (32, 128)
    assert slot_gpu.qdata.untyped_storage().nbytes() == 32 * 128
    assert torch.equal(slot_gpu.dequantize(torch.float32).cpu(), w_cpu.dequantize(torch.float32)[2])

    # In-place GPU addmm_ on selected INT8 slot updates only that slot.
    w_upd = _make_int8_3d(num_slots=4, rows=32, cols=128, device="cuda", padded=True)
    before = w_upd.dequantize(torch.float32).clone()
    a = torch.randn(32, 8, device="cuda", dtype=torch.bfloat16) * 0.05
    b = torch.randn(8, 128, device="cuda", dtype=torch.bfloat16) * 0.05
    w_upd[1].addmm_(a, b)
    after = w_upd.dequantize(torch.float32)
    assert torch.equal(after[0], before[0])
    assert not torch.equal(after[1], before[1])
    assert torch.equal(after[2], before[2])
    assert torch.equal(after[3], before[3])

    # moe_ffn on sliced 3-D INT8 & uniform Trellis weights matches cloned sub-slices.
    ti = torch.tensor([[0], [1], [0], [1], [1], [0]], device="cuda", dtype=torch.int64)
    tw = torch.ones(6, 1, device="cuda", dtype=torch.float32)
    xm64 = torch.randn(6, 64, device="cuda", dtype=torch.bfloat16) * 0.2
    for gu, dn in (
        (
            _make_int8_3d(num_slots=4, rows=128, cols=64, device="cuda", padded=True, seed=75),
            _make_int8_3d(num_slots=4, rows=64, cols=64, device="cuda", padded=True, seed=76),
        ),
        (
            _make_uniform_trellis_3d(
                num_slots=4,
                rows=128,
                bpr=1,
                block_size=64,
                bpb=28,
                device="cuda",
                padded=True,
                seed=77,
            ),
            _make_uniform_trellis_3d(
                num_slots=4,
                rows=64,
                bpr=1,
                block_size=64,
                bpb=28,
                device="cuda",
                padded=True,
                seed=78,
            ),
        ),
    ):
        torch.testing.assert_close(
            moe_ffn(xm64, gu[1:3], dn[1:3], ti, tw),
            moe_ffn(xm64, gu[1:3].clone(), dn[1:3].clone(), ti, tw),
            rtol=0,
            atol=0,
        )

    # from_hp accepts zero-copy 2-D and 3-D views from external formats.
    fp8_3d = _make_fp8_3d(num_slots=4, rows=32, cols=64, scale_kind="per_row_3d", device="cuda")
    q_slot = ConvRotInt8Tensor.from_hp(fp8_3d[2], group_size=64)
    q_slot_ref = ConvRotInt8Tensor.from_hp(fp8_3d[2].dequantize(torch.float32), group_size=64)
    assert torch.equal(q_slot.qdata, q_slot_ref.qdata)
    if supports_encoder_device(fp8_3d.device):
        q_slice = ConvRotTrellisTensor.from_hp(fp8_3d[1:3], code_bits=3.0, group_size=64)
        assert q_slice.shape == (2, 32, 64)


@pytest.mark.gpu
@_GPU
@pytest.mark.parametrize("kind", ["int8", "trellis"])
def test_gpu_slot_indexing_compile_linear_views_and_symbolic(kind: str) -> None:
    x = torch.randn(5, 128, device="cuda", dtype=torch.bfloat16) * 0.2
    if kind == "int8":
        w4 = _make_int8_3d(num_slots=4, rows=32, cols=128, device="cuda", padded=True, seed=81)
        w6 = _make_int8_3d(num_slots=6, rows=32, cols=128, device="cuda", padded=True, seed=82)
    else:
        w4 = _make_uniform_trellis_3d(
            num_slots=4, rows=32, bpr=2, block_size=64, bpb=28, device="cuda", padded=True, seed=83
        )
        w6 = _make_uniform_trellis_3d(
            num_slots=6, rows=32, bpr=2, block_size=64, bpb=28, device="cuda", padded=True, seed=84
        )

    for fn in (lambda a, w: F.linear(a, w[-1]), lambda a, w: F.linear(a, w[1:4][1])):
        torch._dynamo.reset()
        ctr = CompileCounterWithBackend("inductor")
        compiled = torch.compile(fn, backend=ctr, fullgraph=True, dynamic=True)
        for w in (w4, w6):
            torch.testing.assert_close(compiled(x, w), fn(x, w), rtol=0, atol=0)
        assert ctr.frame_count == 1
        torch.testing.assert_close(compiled(x, w6[1:5]), fn(x, w6[1:5]), rtol=0, atol=0)

    # Eager w[2] and eager 3-D slice w[2:5] (padded slabs) compile fresh with dynamic=True.
    w2 = w4[2]
    torch._dynamo.reset()
    c_lin = torch.compile(F.linear, backend="inductor", fullgraph=True, dynamic=True)
    torch.testing.assert_close(c_lin(x, w2), F.linear(x, w2), rtol=0, atol=0)
    w_eager_slice = w6[2:5]
    torch._dynamo.reset()
    c_sl_lin = torch.compile(
        lambda a, w: F.linear(a, w[-1]), backend="inductor", fullgraph=True, dynamic=True
    )
    torch.testing.assert_close(
        c_sl_lin(x, w_eager_slice), F.linear(x, w_eager_slice[-1]), rtol=0, atol=0
    )
    torch._dynamo.reset()
    c_sl_deq = torch.compile(
        lambda w: w.dequantize(), backend="inductor", fullgraph=True, dynamic=True
    )
    torch.testing.assert_close(c_sl_deq(w_eager_slice), w_eager_slice.dequantize(), rtol=0, atol=0)

    for view_fn in (lambda w: w.t(), lambda w: w.view(w.shape), lambda w: w.unsqueeze(0)):
        torch._dynamo.reset()
        c_view = torch.compile(view_fn, backend="aot_eager", fullgraph=True, dynamic=True)
        got = c_view(w2)
        exp = view_fn(w2)
        assert got.shape == exp.shape
        assert torch._C._is_alias_of(got, w2)
        got_deq = (
            got.t().dequantize(torch.float32) if got.transposed else got.dequantize(torch.float32)
        )
        exp_deq = (
            exp.t().dequantize(torch.float32) if exp.transposed else exp.dequantize(torch.float32)
        )
        assert torch.equal(got_deq, exp_deq)

    # Symbolic SymInt index and slice bounds under dynamic=True.
    torch._dynamo.reset()
    c_sym_sel = torch.compile(
        lambda a, w: F.linear(a, w[a.shape[0] - 2]),
        backend="inductor",
        fullgraph=True,
        dynamic=True,
    )
    for n_tok in (3, 5):
        xa = torch.randn(n_tok, 128, device="cuda", dtype=torch.bfloat16) * 0.2
        torch.testing.assert_close(c_sym_sel(xa, w6), F.linear(xa, w6[n_tok - 2]), rtol=0, atol=0)
    torch._dynamo.reset()
    c_sym_sl = torch.compile(
        lambda a, w: w[: a.shape[0]].dequantize(),
        backend="inductor",
        fullgraph=True,
        dynamic=True,
    )
    for n_tok in (2, 4):
        xa = torch.randn(n_tok, 128, device="cuda", dtype=torch.bfloat16) * 0.2
        torch.testing.assert_close(c_sym_sl(xa, w6), w6[:n_tok].dequantize(), rtol=0, atol=0)


@pytest.mark.gpu
@_GPU
def test_gpu_slot_indexing_compile_formats_moe_and_fail_closed() -> None:
    # All 5 subclasses trace select/slice/unbind dequantize inside inductor dynamic=True.
    for _, factory in _FORMAT_FACTORIES:
        w4 = factory(num_slots=4, device="cuda", padded=True, seed=91)
        w6 = factory(num_slots=6, device="cuda", padded=True, seed=92)
        for fn in (
            lambda w: w[-1].dequantize(),
            lambda w: w[1:-1].dequantize(),
        ):
            torch._dynamo.reset()
            c = torch.compile(fn, backend="inductor", fullgraph=True, dynamic=True)
            for w in (w4, w6):
                torch.testing.assert_close(c(w), fn(w), rtol=0, atol=0)
        torch._dynamo.reset()
        c_unb = torch.compile(
            lambda w: (w.unbind(0)[0].dequantize(), w.unbind(0)[-1].dequantize()),
            backend="inductor",
            fullgraph=True,
            dynamic=True,
        )
        g0, g3 = c_unb(w4)
        torch.testing.assert_close(g0, w4[0].dequantize(), rtol=0, atol=0)
        torch.testing.assert_close(g3, w4[-1].dequantize(), rtol=0, atol=0)

    # 3. Compiled moe_ffn on sliced 3-D INT8 & uniform Trellis weights.
    xm = torch.randn(4, 64, device="cuda", dtype=torch.bfloat16) * 0.2
    ti = torch.tensor([[0], [1], [0], [1]], device="cuda", dtype=torch.int64)
    tw = torch.ones(4, 1, device="cuda", dtype=torch.float32)
    for gu, dn in (
        (
            _make_int8_3d(num_slots=4, rows=128, cols=64, device="cuda", padded=True, seed=93),
            _make_int8_3d(num_slots=4, rows=64, cols=64, device="cuda", padded=True, seed=94),
        ),
        (
            _make_uniform_trellis_3d(
                num_slots=4,
                rows=128,
                bpr=1,
                block_size=64,
                bpb=28,
                device="cuda",
                padded=True,
                seed=95,
            ),
            _make_uniform_trellis_3d(
                num_slots=4,
                rows=64,
                bpr=1,
                block_size=64,
                bpb=28,
                device="cuda",
                padded=True,
                seed=96,
            ),
        ),
    ):
        torch._dynamo.reset()
        c_moe = torch.compile(
            lambda a, w_gu, w_dn, idx, wts: moe_ffn(a, w_gu[1:3], w_dn[1:3], idx, wts),
            backend="inductor",
            fullgraph=True,
            dynamic=True,
        )
        torch.testing.assert_close(
            c_moe(xm, gu, dn, ti, tw),
            moe_ffn(xm, gu[1:3], dn[1:3], ti, tw),
            rtol=0,
            atol=0,
        )

    # 4. Returning a bare 3-D slot view from torch.compile fails loudly (never silent wrong slot).
    w_i8 = _make_int8_3d(num_slots=4, device="cuda")
    for bare_fn in (lambda w: w[0], lambda w: w[2], lambda w: w[1:3], lambda w: w.unbind(0)):
        torch._dynamo.reset()
        c_bare = torch.compile(bare_fn, backend="aot_eager", fullgraph=True)
        with pytest.raises(NotImplementedError, match="as_strided"):
            c_bare(w_i8)
