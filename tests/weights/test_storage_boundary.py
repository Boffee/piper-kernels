"""Contract tests for the QuantizedWeight storage boundary and 3-D view dispatch."""

from __future__ import annotations

import gc
import json
import math
import shutil
import subprocess
import sys
import weakref
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from pathlib import Path

import pytest
import torch
from _accelerators import trellis_encoder_available
from _trellis_fixtures import make_trellis_2d, make_trellis_3d, uniform_to_variable
from _triton_inspection import capture_triton_launches
from torch import nn
from torch._dynamo.testing import CompileCounterWithBackend
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.autograd import forward_ad
from torch.nn import functional as F  # noqa: N812

import piper_kernels
import piper_kernels.weights as weights_pkg
from piper_kernels._validation import tensors_may_overlap
from piper_kernels.weights import (
    SUPPORTED_WEIGHT_FORMATS,
    ConcatSlotSpan,
    ConvRotInt8Tensor,
    ConvRotTrellisTensor,
    GatherSlotSpan,
    QuantizedWeight,
    SlotSpan,
    StoragePlan,
    StridedSlotSpan,
    WeightCapabilities,
    WeightMetadataSpec,
    decode_weight_metadata,
    encode_weight_metadata,
    resolve_weight_format,
    shard_quantized_weight,
)

_BF16, _FP16, _FP32 = torch.bfloat16, torch.float16, torch.float32
_I8, _TR, _QW = ConvRotInt8Tensor, ConvRotTrellisTensor, QuantizedWeight
_shard = shard_quantized_weight
_enc, _dec = encode_weight_metadata, decode_weight_metadata
_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")


def _cs(ro: torch.Tensor | None, so: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
    slots = {"row_offsets": ro} if ro is not None else {}
    if so is not None:
        slots["slot_offsets"] = so
    return slots


def _z(*shape: int, dt: torch.dtype = torch.uint8) -> torch.Tensor:
    return torch.zeros(shape, dtype=dt)


# ---------------------------------------------------------------------------
# Shared builders and contract assertion helpers
# ---------------------------------------------------------------------------


class _StubWeight(QuantizedWeight):
    def __new__(cls, shape: tuple[int, ...] = (8, 64)) -> _StubWeight:
        return torch.Tensor._make_wrapper_subclass(
            cls, shape, dtype=_BF16, device="meta", requires_grad=False
        )


def _err(
    match: str | None,
    fn: Callable[[], object],
    exc: type[BaseException] | tuple[type[BaseException], ...] = ValueError,
) -> None:
    with pytest.raises(exc, match=match):
        fn()


def _deq_eq(actual: QuantizedWeight, expected: QuantizedWeight | torch.Tensor) -> None:
    ref = expected.dequantize() if isinstance(expected, QuantizedWeight) else expected
    torch.testing.assert_close(actual.dequantize(), ref, rtol=0, atol=0)


def _assert_uniform(w: QuantizedWeight) -> dict[str, torch.Tensor]:
    st = w.as_storage()[0]
    assert "row_offsets" not in st
    assert "slot_offsets" not in st
    return st


def _empty_i8(
    shape: tuple[int, ...],
    *,
    gs: int = 16,
    dtype: torch.dtype = _BF16,
    dev: str = "cpu",
    act: bool = False,
) -> ConvRotInt8Tensor:
    s_shape = (shape[0], 1) if len(shape) == 5 else (*shape[:-1], 1)
    ts: dict[str, torch.Tensor] = {
        "qdata": torch.empty(shape, dtype=torch.int8, device=dev),
        "scale": torch.empty(s_shape, dtype=_FP32, device=dev),
    }
    if act:
        ts["act_per_tensor_scale"] = torch.empty((), dtype=_FP32, device=dev)
    return _I8.from_storage(ts, {"group_size": gs, "dtype": dtype})


def _empty_u(
    prefix: tuple[int, ...],
    blocks: int,
    bpb: int,
    *,
    bs: int = 64,
    gs: int = 64,
    dtype: torch.dtype = _BF16,
    dev: str = "cpu",
) -> ConvRotTrellisTensor:
    return _TR.from_storage(
        {
            "bitstreams": torch.empty((*prefix, blocks * bpb), dtype=torch.uint8, device=dev),
            "block_scales": torch.empty((*prefix, blocks), dtype=torch.uint8, device=dev),
            "scale": torch.empty((*prefix, 1), dtype=_FP32, device=dev),
        },
        {"block_size": bs, "group_size": gs, "dtype": dtype},
    )


def _empty_v(
    prefix: tuple[int, ...],
    blocks: int,
    nbytes: int = 0,
    *,
    bs: int = 64,
    gs: int = 64,
    dtype: torch.dtype = _BF16,
    dev: str = "cpu",
    act: bool = False,
    row_offsets: torch.Tensor | None = None,
    slot_offsets: torch.Tensor | None = None,
) -> ConvRotTrellisTensor:
    ro = (
        row_offsets
        if row_offsets is not None
        else torch.empty((*prefix[:-1], prefix[-1] + 1), dtype=torch.int32, device=dev)
    )
    ts: dict[str, torch.Tensor] = {
        "bitstreams": torch.empty((nbytes,), dtype=torch.uint8, device=dev),
        "block_scales": torch.empty((*prefix, blocks), dtype=torch.uint8, device=dev),
        "scale": torch.empty((*prefix, 1), dtype=_FP32, device=dev),
        "row_offsets": ro,
    }
    if len(prefix) == 2:
        ts["slot_offsets"] = (
            slot_offsets
            if slot_offsets is not None
            else torch.empty((prefix[0],), dtype=torch.int64, device=dev)
        )
    if act:
        ts["act_per_tensor_scale"] = torch.empty((), dtype=_FP32, device=dev)
    return _TR.from_storage(ts, {"block_size": bs, "group_size": gs, "dtype": dtype})


def _i8_2d(*, device: str = "cpu", static_act: bool = False) -> ConvRotInt8Tensor:
    torch.manual_seed(11)
    act = torch.tensor(0.25, device=device, dtype=_FP32) if static_act else None
    return _I8.from_hp(
        torch.randn(32, 64, device=device, dtype=_BF16) * 0.2,
        group_size=16,
        act_per_tensor_scale=act,
    )


def _i8_conv3d(*, device: str = "cpu") -> ConvRotInt8Tensor:
    return _I8.from_quantized(
        torch.randint(-60, 60, (16, 3, 3, 3, 64), device=device, dtype=torch.int8),
        torch.full((16, 1), 0.05, device=device, dtype=_FP32),
        group_size=16,
        logical_dtype=_FP16,
        act_per_tensor_scale=torch.tensor(0.25, device=device, dtype=_FP32),
    )


def _i8_3d(
    slots: int = 3,
    rows: int = 16,
    cols: int = 64,
    *,
    gs: int = 16,
    dtype: torch.dtype = _BF16,
    device: str = "cpu",
) -> ConvRotInt8Tensor:
    gen = torch.Generator().manual_seed(401)
    dense = torch.randn((slots, rows, cols), generator=gen, dtype=dtype) * 0.25
    return _I8.from_hp(dense.to(device), group_size=gs)


def _t_uni() -> ConvRotTrellisTensor:
    return make_trellis_2d(8, 64, block_size=16, group_size=16, bytes_per_block=8, seed=101)


def _t_var() -> ConvRotTrellisTensor:
    return make_trellis_2d(8, 64, block_size=16, group_size=16, widths=(4, 8, 12, 8), seed=102)


def _t_var_padded() -> tuple[ConvRotTrellisTensor, ConvRotTrellisTensor, torch.Tensor]:
    act = torch.tensor(0.25, dtype=_FP32)
    vb = _t_var()
    vt = _TR.from_quantized(
        torch.cat([vb.bitstreams, torch.zeros(20, dtype=torch.uint8)]),
        vb.block_scales,
        vb.scale,
        vb.row_offsets,
        block_size=16,
        group_size=16,
        logical_dtype=vb.dtype,
        act_per_tensor_scale=act,
    )
    return vb, vt, act


def _t3d(
    slots: int = 3,
    rows: int = 8,
    blocks: int = 4,
    *,
    bs: int = 16,
    gs: int = 16,
    widths: tuple[tuple[int, ...], ...] = ((4, 8, 12, 8), (8, 12, 4, 8), (12, 4, 8, 12)),
    dtype: torch.dtype = _BF16,
    device: str = "cpu",
) -> ConvRotTrellisTensor:
    return make_trellis_3d(
        slots,
        rows,
        blocks * bs,
        block_size=bs,
        group_size=gs,
        widths_per_slot=widths,
        dtype=dtype,
        device=device,
    )


def _u2d(
    *,
    rows: int = 16,
    bpr: int = 2,
    bs: int = 64,
    gs: int = 64,
    bpb: int = 28,
    dtype: torch.dtype = _BF16,
    device: str = "cpu",
    act: bool = False,
    seed: int = 101,
) -> tuple[ConvRotTrellisTensor, ConvRotTrellisTensor]:
    act_t = torch.tensor(0.25, dtype=_FP32, device=device) if act else None
    u = make_trellis_2d(
        rows,
        bpr * bs,
        block_size=bs,
        group_size=gs,
        dtype=dtype,
        device=device,
        bytes_per_block=bpb if bpr > 0 else None,
        uniform_2d=True,
        act_per_tensor_scale=act_t,
        seed=seed,
    )
    return u, uniform_to_variable(u)


def _u3d(
    *,
    slots: int = 3,
    rows: int = 8,
    bpr: int = 2,
    bs: int = 64,
    gs: int = 64,
    bpb: int = 28,
    dtype: torch.dtype = _BF16,
    device: str = "cpu",
    seed: int = 501,
) -> ConvRotTrellisTensor:
    return make_trellis_3d(
        slots,
        rows,
        bpr * bs,
        block_size=bs,
        group_size=gs,
        bytes_per_block=bpb,
        uniform_3d=True,
        dtype=dtype,
        device=device,
        seed=seed,
    )


def _meta_trellis(
    *,
    rows: int = 8,
    blocks: int = 4,
    bs: int = 16,
    gs: int = 16,
    widths: tuple[int, ...] = (4, 8, 12, 8),
    tail: int = 0,
    act: bool = False,
    dtype: torch.dtype = _BF16,
) -> tuple[ConvRotTrellisTensor, torch.Tensor]:
    off = torch.zeros((rows + 1,), dtype=torch.int32)
    if rows > 0:
        off[1:] = torch.tensor(
            [widths[i % len(widths)] for i in range(rows)], dtype=torch.int32
        ).cumsum(0)
    nb = int(off[-1].item()) * blocks + tail
    return _empty_v((rows,), blocks, nb, bs=bs, gs=gs, dtype=dtype, dev="meta", act=act), off


def _round_trip(w: QuantizedWeight) -> QuantizedWeight:
    assert isinstance(w, QuantizedWeight)
    ts, meta = w.as_storage()
    assert isinstance(ts, dict)
    assert isinstance(meta, dict)
    assert "transposed" not in meta
    assert all(isinstance(k, str) for k in ts)
    assert all(
        isinstance(v, torch.Tensor) and not isinstance(v, QuantizedWeight) for v in ts.values()
    )
    assert all(not isinstance(v, torch.Tensor) for v in meta.values())

    rebuilt = type(w).from_storage(ts, meta)
    assert (type(rebuilt), tuple(rebuilt.shape), rebuilt.stride(), rebuilt.dtype) == (
        type(w),
        tuple(w.shape),
        w.stride(),
        w.dtype,
    )
    for k, buf in ts.items():
        orig = getattr(w, k)
        assert isinstance(orig, torch.Tensor)
        if buf.shape == orig.shape:
            assert buf is orig
        assert buf.data_ptr() == orig.data_ptr()
        restored = getattr(rebuilt, k)
        if restored.shape == buf.shape:
            assert restored is buf
        assert restored.data_ptr() == orig.data_ptr()

    rt, rm = rebuilt.as_storage()
    assert (list(rt), rm) == (list(ts), meta)
    return rebuilt


def _extract_span(
    src: torch.Tensor, span: SlotSpan | StridedSlotSpan | GatherSlotSpan
) -> torch.Tensor:
    flat = src.reshape(-1)
    if isinstance(span, SlotSpan):
        return flat.narrow(0, span.offset, math.prod(span.shape)).view(span.shape)
    if isinstance(span, StridedSlotSpan):
        assert span.num_chunks * span.chunk == math.prod(span.shape)
        chunks = [
            flat.narrow(0, span.offset + i * span.stride, span.chunk)
            for i in range(span.num_chunks)
        ]
        return (torch.cat(chunks, dim=0) if chunks else flat.new_empty((0,))).view(span.shape)
    assert int(span.lengths.sum().item()) == math.prod(span.shape)
    chunks = [
        flat.narrow(0, int(o), int(n))
        for o, n in zip(span.offsets.tolist(), span.lengths.tolist(), strict=True)
    ]
    return (torch.cat(chunks, dim=0) if chunks else flat.new_empty((0,))).view(span.shape)


def _apply_plan(
    weights: QuantizedWeight | Sequence[QuantizedWeight],
    plan: StoragePlan,
    *,
    exact_keys: bool = False,
) -> QuantizedWeight:
    w_list = [weights] if isinstance(weights, QuantizedWeight) else list(weights)
    exported = [w.as_storage()[0] for w in w_list]
    if len(w_list) == 1:
        keys = set(plan.slots)
        assert (
            keys == set(exported[0])
            if exact_keys
            else keys.issubset(set(exported[0]) | {"row_offsets", "slot_offsets"})
        )
    out: dict[str, torch.Tensor] = {}
    for k, spec in plan.slots.items():
        if isinstance(spec, torch.Tensor):
            out[k] = spec.to(device=w_list[0].device)
        elif isinstance(spec, ConcatSlotSpan):
            parts = [
                exported[i][k] if s is None else _extract_span(exported[i][k], s)
                for i, s in spec.parts
            ]
            out[k] = torch.cat(parts, dim=0).reshape(spec.shape)
        elif spec is None:
            out[k] = exported[0][k]
        else:
            out[k] = _extract_span(exported[0][k], spec)
    return type(w_list[0]).from_storage(out, dict(plan.metadata))


def _slab_view(
    slab: torch.Tensor, byte_off: int, dtype: torch.dtype, shape: tuple[int, ...]
) -> torch.Tensor:
    slots, stride = int(slab.shape[0]), int(slab.shape[1])
    eb = dtype.itemsize
    strides = [1] * len(shape)
    run = 1
    for i in range(len(shape) - 1, -1, -1):
        strides[i] = run
        run *= shape[i]
    flat = slab.reshape(-1).view(dtype)
    base = flat.storage_offset()
    off = base + (byte_off // eb) if slots > 0 and run > 0 else base
    return flat.as_strided((slots, *shape), (stride // eb, *strides), off)


def _pack_slab(
    fields: tuple[tuple[str, torch.Tensor], ...],
    *,
    align: int = 4,
    pad: int = 16,
    tail: int = 12,
    lead_rows: int = 0,
    lead_bytes: int = 0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    slots, dev = int(fields[0][1].shape[0]), fields[0][1].device
    offsets: dict[str, int] = {}
    cur = lead_bytes
    for k, t in fields:
        offsets[k] = cur
        nb = int(t[0].numel() * t.element_size()) if slots > 0 else 0
        cur = ((cur + nb + pad + align - 1) // align) * align
    stride = ((cur + tail + align - 1) // align) * align
    slab = torch.zeros((lead_rows + slots, stride), dtype=torch.uint8, device=dev)[lead_rows:]
    views: dict[str, torch.Tensor] = {}
    for k, t in fields:
        off = offsets[k]
        nb = int(t[0].numel() * t.element_size()) if slots > 0 else 0
        for s in range(slots):
            slab[s, off : off + nb].copy_(t[s].reshape(-1).view(torch.uint8))
        views[k] = _slab_view(slab, off, t.dtype, tuple(int(d) for d in t.shape[1:]))
    return slab, views


def _pack_i8_slab(
    w: ConvRotInt8Tensor, *, lead_rows: int = 0
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    return _pack_slab((("qdata", w.qdata), ("scale", w.scale)), lead_rows=lead_rows)


def _pack_u3d_slab(
    bs: torch.Tensor, bscales: torch.Tensor, scale: torch.Tensor, *, align: int = 64
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    return _pack_slab(
        (("scale", scale), ("block_scales", bscales), ("bitstreams", bs)),
        align=align,
        pad=0,
        tail=0,
        lead_bytes=align,
    )


def _repack_arena(
    w: ConvRotTrellisTensor,
    *,
    gap: int,
    reverse: bool = True,
    fill: int = 0x5A,
    lead: int = 0,
    tail: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    assert w.slot_offsets is not None
    slots, blocks = int(w.shape[0]), int(w.block_scales.shape[2])
    order = list(reversed(range(slots))) if reverse else list(range(slots))
    chunks: list[torch.Tensor] = []
    so_list = [0] * slots
    cur = 0
    for s in order:
        st = int(w.slot_offsets[s].item())
        nb = int(w.row_offsets[s, -1].item()) * blocks
        so_list[s] = cur
        chunks.append(w.bitstreams[st : st + nb].clone())
        chunks.append(torch.full((gap,), fill, dtype=torch.uint8, device=w.device))
        cur += nb + gap
    if tail:
        chunks.append(torch.zeros((tail,), dtype=torch.uint8, device=w.device))
    body = torch.cat(chunks) if chunks else torch.empty((0,), dtype=torch.uint8, device=w.device)
    buf = torch.zeros((lead + body.numel(),), dtype=torch.uint8, device=w.device)
    if body.numel() > 0:
        buf[lead:].copy_(body)
    return buf[lead:], torch.tensor(so_list, dtype=torch.int64, device=w.device)


def _pack_split_arena(
    w: ConvRotTrellisTensor, *, lead_rows: int = 0, arena_lead: int = 0, reverse: bool = False
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    m_slab, views = _pack_slab(
        (("block_scales", w.block_scales), ("scale", w.scale), ("row_offsets", w.row_offsets)),
        lead_rows=lead_rows,
    )
    arena, so = _repack_arena(w, gap=12, reverse=reverse, lead=arena_lead)
    return m_slab, arena, so, {"bitstreams": arena, **views, "slot_offsets": so}


def _swap_slots(slab: torch.Tensor, i: int, j: int, so: torch.Tensor | None = None) -> None:
    saved = slab[i].clone()
    slab[i].copy_(slab[j])
    slab[j].copy_(saved)
    if so is not None:
        off = so[i].clone()
        so[i].copy_(so[j])
        so[j].copy_(off)


# ---------------------------------------------------------------------------
# Basic storage boundary round-trip, offload, rejections, cache key, CUDA views
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "builder",
    [
        partial(_i8_2d, static_act=False),
        partial(_i8_2d, static_act=True),
        _i8_conv3d,
        _t_uni,
        _t_var,
    ],
)
def test_storage_boundary_round_trip_and_offload_cpu(
    builder: Callable[[], QuantizedWeight],
) -> None:
    w = builder()
    rebuilt = _round_trip(w)
    if w.ndim == 2 and not isinstance(w, _TR):
        _deq_eq(rebuilt, w)
    ts, meta = w.as_storage()
    copied = {k: torch.empty_like(v).copy_(v) for k, v in ts.items()}
    offloaded = type(w).from_storage(copied, meta)
    assert all(getattr(offloaded, k).data_ptr() == copied[k].data_ptr() for k in copied)
    if isinstance(w, _I8) and w.ndim == 2:
        _deq_eq(offloaded, w)


def test_storage_boundary_meta_template_round_trip() -> None:
    src = _i8_2d(static_act=True)
    cpu_ts, meta = src.as_storage()
    meta_ts = {k: torch.empty_like(v, device="meta") for k, v in cpu_ts.items()}
    assert _I8.from_storage(meta_ts, meta).device.type == "meta"
    dest = {k: torch.empty_like(v, device="cpu").copy_(cpu_ts[k]) for k, v in meta_ts.items()}
    _deq_eq(_I8.from_storage(dest, meta), src)


def test_storage_boundary_rejects_invalid_inputs() -> None:
    _err("concrete subclass", partial(_QW.from_storage, {}, {}), TypeError)
    w = _i8_2d(static_act=True)
    _err("transposed", lambda: w.t().as_storage(), NotImplementedError)
    t, m = w.as_storage()
    sq = torch.empty(32, 128, dtype=torch.int8)[:, ::2]
    for match, exc, ts, ms in (
        ("mapping", TypeError, list(t.items()), m),
        ("mapping", TypeError, t, list(m.items())),
        ("transposed", ValueError, t, {**m, "transposed": False}),
        ("missing required tensors", ValueError, {"qdata": t["qdata"]}, m),
        ("unexpected tensors", ValueError, {**t, "extra": torch.empty(1)}, m),
        (r"plain torch\.Tensor", TypeError, {**t, "qdata": w}, m),
        (r"plain torch\.Tensor", TypeError, {**t, "act_per_tensor_scale": "bad"}, m),
        ("missing required metadata", ValueError, t, {"dtype": m["dtype"]}),
        ("unexpected metadata", ValueError, t, {**m, "unknown": 1}),
        ("must not contain tensors", TypeError, t, {**m, "dtype": torch.empty(1)}),
        ("contiguous", ValueError, {**t, "qdata": sq}, m),
        ("device", ValueError, {**t, "scale": t["scale"].to("meta")}, m),
        ("int8", ValueError, {**t, "qdata": t["qdata"].to(torch.uint8)}, m),
        ("scale", ValueError, {**t, "scale": torch.ones(16, 1)}, m),
        ("divisible", ValueError, t, {**m, "group_size": 256}),
    ):
        _err(match, partial(_I8.from_storage, ts, ms), exc)

    tv, tm = _t_var().as_storage()
    u_w, v_w = _u2d(rows=8, bpr=2, bs=256, bpb=112)
    ut, um = u_w.as_storage()
    nv = tv["bitstreams"].numel()
    ua_v = _z(nv + 4)[1 : 1 + nv]
    ua_u = _z(8 * 224 + 4)[1 : 1 + 8 * 224].view(8, 224)
    bad3 = torch.as_strided(_z(3 * 1796), (3, 8, 224), (1796, 224, 1))
    bs3 = {"block_scales": torch.ones((3, 8, 2), dtype=torch.uint8), "scale": torch.ones((3, 8, 1))}
    zb0 = {"block_scales": _z(8, 0), "scale": torch.ones((8, 1))}
    no_bs = {k: v for k, v in tv.items() if k != "block_scales"}
    no_ro = {k: v for k, v in tv.items() if k != "row_offsets"}
    for match, ts, ms in (
        ("contiguous", {**tv, "bitstreams": _z(nv * 2)[::2]}, tm),
        ("missing required tensors", no_bs, tm),
        ("2-D uint8 tensor", no_ro, tm),
        ("1-D uint8", {**tv, "bitstreams": _z(8, 4, 8)}, tm),
        ("multiple of 4", {**tv, "bitstreams": tv["bitstreams"][:-1].clone()}, tm),
        ("4-byte aligned", {**tv, "bitstreams": ua_v}, tm),
        ("row_offsets", {**tv, "row_offsets": torch.ones(9, dtype=torch.uint8)}, tm),
        ("do not accept slot_offsets", {**ut, "slot_offsets": _z(1, dt=torch.int64)}, um),
        ("1-D uint8", {**ut, "row_offsets": v_w.row_offsets}, um),
        ("divisible by blocks_per_row", {**ut, "bitstreams": _z(8, 223)}, um),
        ("trellis blocks", {**ut, "bitstreams": _z(8, 48)}, um),
        ("trellis blocks", {**ut, "bitstreams": _z(8, 512)}, um),
        ("must be 0 when blocks_per_row is 0", {"bitstreams": _z(8, 16), **zb0}, um),
        ("4-byte aligned", {**ut, "bitstreams": ua_u}, um),
        ("contiguous", {**ut, "bitstreams": _z(8, 448)[:, ::2]}, um),
        ("multiple of 8", {"bitstreams": bad3, **bs3}, um),
        ("3-D uint8 tensor", {"bitstreams": _z(3 * 8 * 224), **bs3}, um),
    ):
        _err(match, partial(_TR.from_storage, ts, ms))


def test_stable_cache_key_covers_formats_and_package_source(tmp_path: Path) -> None:
    i8, tu, tv = _i8_2d(), _t_uni(), _t_var()
    assert len({w._stable_hash_for_caching() for w in (i8, tu, tv)}) == 2
    for w in (i8, tu, tv):
        assert w._stable_hash_for_caching() != w.t()._stable_hash_for_caching()
        assert w._stable_hash_for_caching() != w.to(_FP16)._stable_hash_for_caching()

    pkg = tmp_path / "piper_kernels"
    assert piper_kernels.__file__ is not None
    shutil.copytree(
        Path(piper_kernels.__file__).parent, pkg, ignore=shutil.ignore_patterns("__pycache__")
    )
    ops_f = pkg / "ops" / "_linear" / "convrot" / "int8" / "ops.py"
    script = """
import pathlib, sys
sys.path.insert(0, sys.argv[1])
import torch, piper_kernels
root = pathlib.Path(sys.argv[1]).resolve()
assert pathlib.Path(piper_kernels.__file__).resolve().is_relative_to(root)
from piper_kernels.weights import ConvRotInt8Tensor as I8, ConvRotTrellisTensor as TR
ws = (
    I8.from_quantized(
        torch.zeros(32, 64, dtype=torch.int8), torch.ones(32, 1),
        group_size=16, logical_dtype=torch.bfloat16,
    ),
    TR.from_quantized(
        torch.zeros(256, dtype=torch.uint8), torch.full((8, 4), 0x80, dtype=torch.uint8),
        torch.ones(8, 1), torch.arange(9, dtype=torch.int32) * 8,
        block_size=16, group_size=16, logical_dtype=torch.bfloat16,
    ),
)
before = [w._stable_hash_for_caching() for w in ws]
p = pathlib.Path(sys.argv[2])
p.write_text(p.read_text(encoding="utf-8") + "\\n", encoding="utf-8")
sys.modules["piper_kernels.weights._dispatch"]._package_source_hash.cache_clear()
after = [w._stable_hash_for_caching() for w in ws]
assert len(before) == len(after) == 2
assert all(a != b for a, b in zip(before, after, strict=True))
"""
    subprocess.run(
        [sys.executable, "-c", script, str(tmp_path), str(ops_f)],
        check=True,
        capture_output=True,
        text=True,
    )


@pytest.mark.gpu
@_gpu
def test_storage_boundary_round_trip_and_offload_cuda() -> None:
    torch.manual_seed(29)
    ws: list[QuantizedWeight] = [
        _i8_2d(device="cuda", static_act=True),
        _t_uni().to("cuda"),
        _t_var().to("cuda"),
    ]
    if trellis_encoder_available():
        dense = torch.randn(64, 128, device="cuda", dtype=_BF16) * 0.2
        rates = torch.tensor([3.0 if i % 2 == 0 else 4.5 for i in range(64)], dtype=_FP32)
        ws.extend(
            (
                _TR.from_hp(dense, group_size=64, code_bits=4.0),
                _TR.from_hp(dense, group_size=64, code_bits=rates),
            )
        )
    for w in ws:
        rebuilt = _round_trip(w)
        ts, meta = w.as_storage()
        off = type(w).from_storage({k: torch.empty_like(v).copy_(v) for k, v in ts.items()}, meta)
        x = torch.randn(4, w.shape[1], device="cuda", dtype=w.dtype)
        b = torch.randn(w.shape[0], device="cuda", dtype=w.dtype)
        exp = F.linear(x, w, b)
        torch.testing.assert_close(F.linear(x, rebuilt, b), exp, rtol=0, atol=0)
        torch.testing.assert_close(F.linear(x, off, b), exp, rtol=0, atol=0)

    cw = _i8_conv3d(device="cuda")
    rc = _round_trip(cw)
    ct, cm = cw.as_storage()
    oc = _I8.from_storage({k: torch.empty_like(v).copy_(v) for k, v in ct.items()}, cm)
    vol = torch.randn(1, 64, 5, 5, 5, device="cuda", dtype=_FP16)
    ec = F.conv3d(vol, cw)
    torch.testing.assert_close(F.conv3d(vol, rc), ec, rtol=0, atol=0)
    torch.testing.assert_close(F.conv3d(vol, oc), ec, rtol=0, atol=0)


@pytest.mark.gpu
@_gpu
@pytest.mark.parametrize(
    ("req", "builder"),
    [
        ("cuda", partial(_i8_2d, device="cuda", static_act=False)),
        ("cuda", partial(_i8_2d, device="cuda", static_act=True)),
        ("cuda", lambda: _t_uni().to("cuda")),
        ("cuda", lambda: _t_var().to("cuda")),
        (
            "trellis_encode",
            lambda: _TR.from_hp(
                torch.randn(64, 128, device="cuda", dtype=_BF16) * 0.2, group_size=64, code_bits=4.0
            ),
        ),
    ],
)
def test_nonfoldable_3d_activation_views_cuda(
    req: str, builder: Callable[[], QuantizedWeight]
) -> None:
    if req == "trellis_encode" and not trellis_encoder_available():
        pytest.skip("requires NVIDIA SM80+ Trellis encoding support")
    torch.manual_seed(31)
    w = builder()
    dev, dt, in_f = w.device, w.dtype, w.shape[1]
    bias = torch.randn(w.shape[0], device=dev, dtype=dt)
    layer = nn.Linear(in_f, w.shape[0], bias=True, device="meta").eval()
    layer.weight, layer.bias = (
        nn.Parameter(w, requires_grad=False),
        nn.Parameter(bias, requires_grad=False),
    )

    for x in (
        torch.randn(2, 10, in_f, device=dev, dtype=dt)[:, 1:6, :],
        torch.randn(2, in_f, 5, device=dev, dtype=dt).transpose(1, 2),
    ):
        assert not x.is_contiguous()
        _err(None, partial(x.view, -1, in_f), RuntimeError)
        exp = F.linear(x.contiguous(), w, bias)
        for mode in (torch.no_grad, torch.inference_mode):
            with mode():
                torch.testing.assert_close(F.linear(x, w, bias), exp, rtol=0, atol=0)
                torch.testing.assert_close(layer(x), exp, rtol=0, atol=0)
                torch.testing.assert_close(x @ w.t(), F.linear(x.contiguous(), w), rtol=0, atol=0)
                torch._dynamo.reset()
                torch.testing.assert_close(
                    torch.compile(F.linear, fullgraph=True)(x, w, bias), exp, rtol=0, atol=0
                )


# ---------------------------------------------------------------------------
# Public exports, capabilities, CPU slot validation, empty_active, slice plans
# ---------------------------------------------------------------------------


def test_weights_public_contract_exports_and_capabilities() -> None:
    expected_exports = (
        "ConcatSlotSpan ConvRotInt8Tensor ConvRotTrellisTensor Fp8Tensor GatherSlotSpan "
        "Mxfp4Tensor Mxfp8Tensor QuantizedWeight SUPPORTED_GROUP_SIZES SUPPORTED_WEIGHT_FORMATS "
        "SliceSpan SlotSpan StoragePlan StorageSlotSpec StridedSlotSpan WeightCapabilities "
        "WeightFormatId WeightMetadataSpec decode_weight_metadata encode_weight_metadata "
        "resolve_weight_format shard_quantized_weight trellis"
    )
    assert set(weights_pkg.__all__) == set(expected_exports.split())

    tr, off = _meta_trellis(rows=4, blocks=4, widths=(12,), act=True)
    assert _dec(json.loads(json.dumps(_enc(tr)))).weight_type is _TR
    tr.validate_cpu_slots(_cs(off))
    assert tr.row_slice_plan(1, 3, cpu_slots=_cs(off)).slots["act_per_tensor_scale"] is None
    act = tr.empty_active(_I8, device="meta")
    assert isinstance(act, _I8)
    assert act.act_per_tensor_scale is not None

    def _wc(
        d: bool = False, mm: bool = False, add: bool = False, col: bool = False
    ) -> WeightCapabilities:
        return WeightCapabilities(
            direct_execution=d, addmm_update=mm, add_update=add, column_sharding=col
        )

    for dev in ("meta", "cpu"):
        i8 = _empty_i8((8, 64), gs=64, dev=dev)
        assert i8.capabilities == _wc(True, True, True, True)
        assert i8.t().capabilities == _wc()
        for dt, has_s, exp in (
            (_FP16, True, True),
            (_FP32, True, True),
            (_BF16, True, False),
            (_FP16, False, False),
        ):
            c3 = _empty_i8((4, 3, 3, 3, 64), gs=64, dtype=dt, dev=dev, act=has_s)
            assert c3.capabilities == _wc(exp)

    for widths in ((12,), (4, 8, 12, 8)):
        for has_act in (False, True):
            tw, _ = _meta_trellis(widths=widths, act=has_act)
            assert tw.capabilities == _wc(True, col=True)
            assert tw.t().capabilities == _wc()


def test_trellis_cpu_slot_validation_2d_and_3d() -> None:
    var, off = _meta_trellis(tail=36, act=True, dtype=_FP16)
    assert var.cpu_validated_slots == ("row_offsets", "slot_offsets")
    assert var.act_per_tensor_scale is not None
    var.validate_cpu_slots(_cs(off))
    e2, e2_off = _meta_trellis(rows=0)
    e2.validate_cpu_slots(_cs(e2_off))

    with FakeTensorMode():
        fake_off = torch.empty((9,), dtype=torch.int32)
    b_low, b_al = off.clone(), off.clone()
    b_low[1:] -= 4
    b_al[1:] += 2
    short_v, _ = _meta_trellis(tail=0)
    m_off = torch.empty((9,), dtype=torch.int32, device="meta")
    ov_off = torch.arange(0, 108, 12, dtype=torch.int32)
    _err("mapping", partial(var.validate_cpu_slots, []), TypeError)  # type: ignore[arg-type]
    for match, w, slots in (
        ("unexpected CPU slots", var, {"row_offsets": off, "extra": off}),
        ("missing CPU slots", var, {}),
        ("materialized CPU", var, _cs(m_off)),
        ("materialized CPU", var, _cs(fake_off)),
        ("1-D int32 with shape", var, _cs(off.to(torch.uint8))),
        ("1-D int32 with shape", var, _cs(off[:4])),
        ("multiples of 4", var, _cs(b_low)),
        ("multiples of 4", var, _cs(b_al)),
        ("shorter than row_offsets requires", short_v, _cs(ov_off)),
    ):
        _err(match, partial(w.validate_cpu_slots, slots))

    t3 = _t3d()
    assert t3.slot_offsets is not None
    m3, ro, so = t3.to("meta"), t3.row_offsets, t3.slot_offsets
    for w, sl in ((t3, _cs(ro)), (t3, _cs(ro, so)), (m3, _cs(ro, so)), (m3, _cs(ro))):
        w.validate_cpu_slots(sl)
    s1, e3 = _t3d(slots=1), _t3d(slots=0)
    assert e3.slot_offsets is not None
    s1.to("meta").validate_cpu_slots(_cs(s1.row_offsets))
    e3.to("meta").validate_cpu_slots(_cs(e3.row_offsets, e3.slot_offsets))

    short_m3 = _TR.from_storage(
        {**m3.as_storage()[0], "bitstreams": torch.empty((4,), dtype=torch.uint8, device="meta")},
        m3.as_storage()[1],
    )
    bs256 = _t3d(
        slots=2, rows=4, blocks=2, bs=256, gs=256, widths=((64, 96, 128, 192), (32, 48, 112, 160))
    )
    assert bs256.slot_offsets is not None
    bs256.validate_cpu_slots(_cs(bs256.row_offsets, bs256.slot_offsets))

    b_st, b_w = ro.clone(), ro.clone()
    b_st[1, :] += 4
    b_w[0, 1:] += 2
    b_neg, b_a3, b_ov = so.clone(), so.clone(), so.clone()
    b_neg[0], b_a3[1], b_ov[-1] = -4, int(b_a3[1].item()) + 2, t3.bitstreams.numel()
    b_256 = bs256.slot_offsets.clone()
    b_256[1] -= 4
    for match, w, sl in (
        ("shorter than row_offsets requires", short_m3, _cs(ro)),
        ("start at 0", m3, _cs(b_st, so)),
        ("multiples of 4", m3, _cs(b_w, so)),
        ("slot_offsets", m3, _cs(ro, b_neg)),
        ("multiples of 4", m3, _cs(ro, b_a3)),
        ("multiples of 8", bs256, _cs(bs256.row_offsets, b_256)),
        ("shorter than", m3, _cs(ro, b_ov)),
        ("2-D int32", m3, _cs(ro.to(torch.int64), so)),
        ("1-D int64", m3, _cs(ro, so.to(torch.int32))),
        ("materialized CPU", m3, _cs(ro.to("meta"), so)),
    ):
        _err(match, partial(w.validate_cpu_slots, sl))


def test_trellis_act_scale_and_empty_active_meta() -> None:
    uw, _ = _meta_trellis(widths=(12,), act=True)
    un, _ = _meta_trellis(widths=(12,), act=False)
    vw, _ = _meta_trellis(act=True, dtype=_FP16)
    for src, has_act in ((uw, True), (vw, True), (un, False)):
        a = src.empty_active(_I8, device="meta")
        assert isinstance(a, _I8)
        assert (a.shape, a.group_size, a.dtype, a.act_per_tensor_scale is not None) == (
            src.shape,
            src.group_size,
            src.dtype,
            has_act,
        )
        if has_act:
            assert a.act_per_tensor_scale is not None
            assert (a.act_per_tensor_scale.shape, a.act_per_tensor_scale.dtype) == ((), _FP32)
        dense_meta = src.empty_active(torch.Tensor, device="meta")
        assert type(dense_meta) is torch.Tensor
        assert (dense_meta.shape, dense_meta.dtype, dense_meta.device.type) == (
            src.shape,
            src.dtype,
            "meta",
        )
        assert src.transcode(out=dense_meta) is dense_meta
        assert src.transcode(torch.Tensor).shape == src.shape
        assert src.transcode(_I8).shape == src.shape
        _err(None, partial(src.empty_active, _TR, device="meta"), NotImplementedError)

    assert vw.t().act_per_tensor_scale is vw.act_per_tensor_scale
    assert _round_trip(vw).act_per_tensor_scale is vw.act_per_tensor_scale

    i8 = _i8_2d()
    _err(None, partial(uw.empty_active, int, device="meta"), TypeError)  # type: ignore[arg-type]
    _err(None, partial(uw.empty_active, _I8, device=123), TypeError)  # type: ignore[arg-type]
    _err("invalid device", partial(uw.empty_active, _I8, device="not_a_real_device"))
    _err(None, uw.transcode, TypeError)  # type: ignore[call-overload]
    _err(
        "not both",
        partial(uw.transcode, torch.Tensor, out=uw.empty_active(torch.Tensor, device="meta")),
    )
    _err(None, partial(uw.transcode, out="bad"), TypeError)  # type: ignore[call-overload]
    _err(None, partial(i8.empty_active, _I8, device="meta"), NotImplementedError)
    _err(None, partial(i8.transcode, _I8), NotImplementedError)
    _err(
        None, partial(_StubWeight().empty_active, torch.Tensor, device="meta"), NotImplementedError
    )
    _err(
        None,
        partial(_StubWeight().transcode, out=torch.empty((8, 64), dtype=_BF16, device="meta")),
        NotImplementedError,
    )


def _check_slice_ranges(
    w: QuantizedWeight,
    dim: int,
    ranges: Sequence[tuple[int, int]],
    *,
    cpu_slots: Mapping[str, torch.Tensor] | None = None,
    shared_keys: Sequence[str] = (),
    col_span_check: tuple[str, type[StridedSlotSpan] | type[GatherSlotSpan]] | None = None,
) -> None:
    mw = w.to("meta")
    for s, e in ranges:
        plan = (
            mw.row_slice_plan(s, e, cpu_slots=cpu_slots)
            if dim == 0
            else mw.col_slice_plan(s, e, cpu_slots=cpu_slots)
        )
        assert plan == (w.row_slice_plan(s, e) if dim == 0 else w.col_slice_plan(s, e))
        for k in shared_keys:
            assert plan.slots[k] is None
        if col_span_check is not None:
            key, partial_cls = col_span_check
            exp_cls = SlotSpan if (s == e or (s == 0 and e == w.shape[1])) else partial_cls
            assert isinstance(plan.slots[key], exp_cls)
        sliced = _apply_plan(w, plan, exact_keys=True)
        assert sliced.shape == ((e - s, w.shape[1]) if dim == 0 else (w.shape[0], e - s))
        for k in shared_keys:
            assert getattr(sliced, k) is getattr(w, k)
        if e > s:
            _deq_eq(sliced, _shard(w, dim=dim, start=s, length=e - s))


def test_row_and_col_slice_plan_int8_and_trellis_meta_and_cpu() -> None:
    c16_ranges = ((0, 0), (16, 16), (64, 64), (0, 32), (16, 48), (32, 64), (0, 64))
    for act in (False, True):
        w = _i8_2d(static_act=act)
        act_k = ("act_per_tensor_scale",) if act else ()
        _check_slice_ranges(
            w, 0, ((0, 0), (5, 5), (32, 32), (0, 12), (7, 25), (0, 32)), shared_keys=act_k
        )
        _check_slice_ranges(
            w,
            1,
            c16_ranges,
            shared_keys=("scale", *act_k),
            col_span_check=("qdata", StridedSlotSpan),
        )
        assert w.to("meta").col_slice_plan(16, 48).slots["qdata"] == StridedSlotSpan(
            16, 32, 64, 32, (32, 32)
        )

    one = _shard(_i8_2d(), dim=0, start=0, length=1)
    p1 = one.to("meta").col_slice_plan(16, 48)
    assert p1.slots["qdata"] == SlotSpan(16, (1, 32))
    _deq_eq(_apply_plan(one, p1, exact_keys=True), _shard(one, dim=1, start=16, length=32))
    assert _empty_i8((0, 64)).to("meta").col_slice_plan(16, 48).slots["qdata"] == SlotSpan(
        0, (0, 32)
    )

    vb, vt, _ = _t_var_padded()
    vm, cro = vt.to("meta"), _cs(vb.row_offsets)
    _check_slice_ranges(
        vt,
        0,
        ((0, 0), (3, 3), (8, 8), (2, 6), (0, 8)),
        cpu_slots=cro,
        shared_keys=("act_per_tensor_scale",),
    )
    _check_slice_ranges(
        vt,
        1,
        c16_ranges,
        cpu_slots=cro,
        shared_keys=("scale", "row_offsets", "act_per_tensor_scale"),
        col_span_check=("bitstreams", GatherSlotSpan),
    )
    n_bs = (vb.bitstreams.numel(),)
    assert vm.row_slice_plan(0, 8, cpu_slots=cro).slots["bitstreams"] == SlotSpan(0, n_bs)
    assert vm.col_slice_plan(0, 64, cpu_slots=cro).slots["bitstreams"] == SlotSpan(0, n_bs)

    uoff = torch.arange(0, 108, 12, dtype=torch.int32)
    uv = _TR.from_quantized(
        torch.randint(0, 256, (384,), dtype=torch.uint8),
        vb.block_scales,
        vb.scale,
        uoff,
        block_size=16,
        group_size=16,
    )
    sh = _TR.from_quantized(
        vb.bitstreams, vb.block_scales, vb.scale, vb.row_offsets + 40, block_size=16, group_size=16
    )
    ov = _shard(vb, dim=0, start=0, length=1)
    for w_c, ref_c, ro_c, exp_span in (
        (uv, uv, uoff, StridedSlotSpan(12, 24, 48, 8, (192,))),
        (sh, vb, vb.row_offsets + 40, None),
        (ov, ov, ov.row_offsets, SlotSpan),
    ):
        cp = w_c.to("meta").col_slice_plan(16, 48, cpu_slots=_cs(ro_c))
        if isinstance(exp_span, type):
            assert isinstance(cp.slots["bitstreams"], exp_span)
        elif exp_span is not None:
            assert cp.slots["bitstreams"] == exp_span
        _deq_eq(_apply_plan(w_c, cp, exact_keys=True), _shard(ref_c, dim=1, start=16, length=32))


def test_row_and_col_slice_plan_rejections() -> None:
    i8_m, conv, i8_t = _i8_2d().to("meta"), _i8_conv3d(), _i8_2d().t()
    b32_off = torch.arange(5, dtype=torch.int32) * 16
    t_b32 = _TR.from_quantized(
        torch.randint(0, 256, (256,), dtype=torch.uint8),
        torch.full((4, 4), 0x80, dtype=torch.uint8),
        torch.ones((4, 1)) * 0.05,
        b32_off,
        block_size=32,
        group_size=16,
    ).to("meta")
    for match, exc, w, s, e in (
        ("2-D", NotImplementedError, conv, 0, 4),
        ("transposed", NotImplementedError, i8_t, 0, 4),
        ("0 <= start <= end", ValueError, i8_m, -1, 2),
        ("0 <= start <= end", ValueError, i8_m, 5, 3),
        ("0 <= start <= end", ValueError, i8_m, 0, 33),
        ("concrete integers", TypeError, i8_m, True, 2),
    ):
        _err(match, partial(w.row_slice_plan, s, e), exc)
    for match, exc, w, s, e in (
        ("column slicing", NotImplementedError, _StubWeight((10, 256)), 0, 128),
        ("2-D", NotImplementedError, conv, 0, 64),
        ("transposed", NotImplementedError, i8_t, 0, 16),
        ("0 <= start <= end", ValueError, i8_m, -16, 16),
        ("0 <= start <= end", ValueError, i8_m, 32, 16),
        ("0 <= start <= end", ValueError, i8_m, 0, 80),
        ("concrete integers", TypeError, i8_m, True, 16),
        ("align to 16", ValueError, i8_m, 8, 24),
        ("align to 16", ValueError, i8_m, 0, 24),
        ("missing CPU slots", ValueError, _t_var().to("meta"), 16, 48),
    ):
        _err(match, partial(w.col_slice_plan, s, e), exc)
    for s, e in ((16, 48), (0, 48)):
        _err(
            "block_size 32", partial(t_b32.col_slice_plan, s, e, cpu_slots={"row_offsets": b32_off})
        )


@pytest.mark.gpu
@_gpu
@pytest.mark.parametrize("widths", [(12,), (4, 8, 12, 8)])
@pytest.mark.parametrize("with_act_scale", [False, True])
def test_trellis_transcode_cuda_parity_act_scale_and_stream_lifetime(
    widths: tuple[int, ...], with_act_scale: bool
) -> None:
    def _build(seed: int, val: float) -> ConvRotTrellisTensor:
        return make_trellis_2d(
            16,
            64,
            block_size=16,
            group_size=16,
            widths=widths,
            device="cuda",
            act_per_tensor_scale=torch.tensor(val, dtype=_FP32) if with_act_scale else None,
            seed=seed,
        )

    src1, src2 = _build(301, 0.25), _build(302, 0.75)
    x = torch.randn(3, src1.shape[1], device="cuda", dtype=src1.dtype)
    with torch.inference_mode():
        assert F.linear(x, src1).shape == (3, src1.shape[0])

    tgt = src1.to("meta").empty_active(_I8, device="cuda")
    assert isinstance(tgt, _I8)
    ptrs = (
        tgt.qdata.data_ptr(),
        tgt.scale.data_ptr(),
        None if tgt.act_per_tensor_scale is None else tgt.act_per_tensor_scale.data_ptr(),
    )

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        scratch = _build(301, 0.25)
        ref_w = weakref.ref(scratch.bitstreams)
        assert scratch.transcode(out=tgt) is tgt
        del scratch
    gc.collect()
    assert ref_w() is None
    stream.synchronize()

    for src, exp_act in ((src1, 0.25), (src2, 0.75)):
        if src is src2:
            assert src.transcode(out=tgt) is tgt
        ref = src.transcode(_I8)
        assert isinstance(ref, _I8)
        assert (tgt.qdata.data_ptr(), tgt.scale.data_ptr()) == ptrs[:2]
        assert torch.equal(tgt.qdata, ref.qdata)
        assert torch.equal(tgt.scale, ref.scale)
        if with_act_scale:
            assert tgt.act_per_tensor_scale is not None
            assert tgt.act_per_tensor_scale.data_ptr() == ptrs[2]
            assert tgt.act_per_tensor_scale.item() == pytest.approx(exp_act)

    for gs, dt, has_act, pat in (
        (64, src1.dtype, with_act_scale, "group_size mismatch"),
        (src1.group_size, _FP16, with_act_scale, "dtype mismatch"),
        (src1.group_size, src1.dtype, not with_act_scale, "act_per_tensor_scale"),
    ):
        bad = _I8(
            torch.full_like(tgt.qdata, 9),
            torch.full_like(tgt.scale, 2.0),
            gs,
            dt,
            act_per_tensor_scale=torch.tensor(1.5, dtype=_FP32, device="cuda") if has_act else None,
        )
        _err(pat, partial(src1.transcode, out=bad))
        assert torch.equal(bad.qdata, torch.full_like(bad.qdata, 9))

    cslots = {"row_offsets": src1.row_offsets.cpu()} if src1.row_offsets is not None else None
    esrc = _apply_plan(src1, src1.row_slice_plan(0, 0, cpu_slots=cslots), exact_keys=True)
    etgt = esrc.transcode(_I8)
    assert isinstance(etgt, _I8)
    assert etgt.shape == (0, src1.shape[1])
    if with_act_scale:
        assert etgt.act_per_tensor_scale is not None
        assert etgt.act_per_tensor_scale.item() == pytest.approx(0.25)


# ---------------------------------------------------------------------------
# 3-D stacked QuantizedWeight, slabs, split arenas, and metadata codec
# ---------------------------------------------------------------------------


def test_stacked_3d_int8_and_trellis_storage_round_trip_and_capabilities() -> None:
    i8_3, t3 = _i8_3d(), _t3d()
    for w in (i8_3, t3):
        assert w.ndim == 3
        assert (
            w.capabilities == w.to("meta").capabilities == WeightCapabilities(direct_execution=True)
        )
        _deq_eq(_round_trip(w), w)
        _round_trip(w.to("meta"))

    hp = torch.randn((3, 16, 64), generator=torch.Generator().manual_seed(412), dtype=_BF16) * 0.25
    st_hp = _I8.from_hp(hp, group_size=16)
    per = [_I8.from_hp(hp[s], group_size=16) for s in range(3)]
    assert torch.equal(st_hp.qdata, torch.stack([w.qdata for w in per]))
    assert torch.equal(st_hp.scale, torch.stack([w.scale for w in per]))
    _deq_eq(st_hp, torch.stack([w.dequantize() for w in per]))

    assert t3.slot_offsets is not None
    blocks = t3.shape[2] // t3.block_size
    exp_s = [
        _TR.from_quantized(
            t3.bitstreams[
                int(t3.slot_offsets[s].item()) : int(t3.slot_offsets[s].item())
                + int(t3.row_offsets[s, -1].item()) * blocks
            ],
            t3.block_scales[s],
            t3.scale[s],
            t3.row_offsets[s],
            block_size=16,
            group_size=16,
            logical_dtype=t3.dtype,
        ).dequantize()
        for s in range(3)
    ]
    _deq_eq(t3, torch.stack(exp_s))
    assert "slot_offsets" not in _t_uni().as_storage()[0]
    assert "slot_offsets" in t3.as_storage()[0]

    for ew, shape in (
        (_I8.from_hp(torch.empty((0, 16, 64), dtype=_BF16), group_size=16), (0, 16, 64)),
        (_t3d(slots=0), (0, 8, 64)),
    ):
        assert ew.shape == ew.dequantize().shape == shape
        _round_trip(ew)


def test_stacked_3d_slab_and_split_arena_from_storage_and_in_place_mutation() -> None:
    assert (_QW.variable_storage_slots, _I8.variable_storage_slots, _TR.variable_storage_slots) == (
        (),
        (),
        (("bitstreams", "slot_offsets"),),
    )

    i8_3 = _i8_3d()
    slab, i8_v = _pack_i8_slab(i8_3, lead_rows=2)
    assert slab.storage_offset() > 0
    wi8 = _I8.from_storage(i8_v, {"group_size": 16, "dtype": _BF16})
    assert (
        wi8.qdata.untyped_storage().data_ptr()
        == slab.untyped_storage().data_ptr()
        == wi8.scale.untyped_storage().data_ptr()
    )
    assert not wi8.qdata.is_contiguous()
    _deq_eq(wi8, i8_3)
    _round_trip(wi8)

    t3 = _t3d(widths=((4,), (8,), (12,)))
    tm = {"block_size": 16, "group_size": 16, "dtype": _BF16}
    m_slab, arena, so, tv = _pack_split_arena(t3, lead_rows=2, arena_lead=16, reverse=True)
    assert (m_slab.storage_offset() > 0, arena.storage_offset()) == (True, 16)
    wt = _TR.from_storage(tv, tm)
    assert wt.bitstreams is arena
    assert wt.slot_offsets is so
    assert all(
        b.untyped_storage().data_ptr() == m_slab.untyped_storage().data_ptr()
        for b in (wt.block_scales, wt.scale, wt.row_offsets)
    )
    orig = t3.dequantize()
    _deq_eq(wt, orig)
    _round_trip(wt)
    wt.validate_cpu_slots({"row_offsets": wt.row_offsets, "slot_offsets": so})

    _swap_slots(m_slab, 0, 2, so)
    sw = wt.dequantize()
    torch.testing.assert_close(sw[0], orig[2], rtol=0, atol=0)
    torch.testing.assert_close(sw[1], orig[1], rtol=0, atol=0)
    torch.testing.assert_close(sw[2], orig[0], rtol=0, atol=0)

    mw = _TR.from_storage({k: v.to("meta") for k, v in tv.items()}, tm)
    assert (mw.device.type, mw.shape) == ("meta", t3.shape)
    ew = _TR.from_storage({k: v[:0] for k, v in tv.items()}, tm)
    assert ew.shape == ew.dequantize().shape == (0, 8, 64)
    with torch.inference_mode():
        inf_w = _TR.from_storage(tv, tm)
    assert inf_w.slot_offsets is so
    assert not inf_w.slot_offsets.is_inference()


def test_stacked_3d_rejects_2d_only_operations_and_invalid_options() -> None:
    i8_3, t3 = _i8_3d(), _t3d()
    x, idx = torch.randn((2, 64), dtype=_BF16), torch.tensor([0, 1])
    for w in (i8_3, t3):
        _err(None, lambda w=w: w.t(), NotImplementedError)
        _err(None, lambda w=w: w.mT, NotImplementedError)
        _err(None, partial(F.linear, x, w), (NotImplementedError, ValueError))
        _err(None, partial(F.embedding, idx, w), (NotImplementedError, ValueError))
        _err("2-D", partial(w.row_slice_plan, 0, 2), NotImplementedError)
        _err("2-D", partial(w.col_slice_plan, 0, 32), NotImplementedError)
        _err(None, partial(w.empty_active, _I8, device="meta"), NotImplementedError)
        _err(None, partial(w.transcode, _I8), NotImplementedError)
        _err("2-D", partial(piper_kernels.ops.ffn, x, w, w))

    act, t2, hp3 = torch.tensor(0.25, dtype=_FP32), _t_uni(), torch.randn((2, 16, 64), dtype=_BF16)
    _err("act_per_tensor_scale", lambda: _I8.from_hp(hp3, group_size=16, act_per_tensor_scale=act))
    t3s, t3m = t3.as_storage()
    _err(
        "act_per_tensor_scale", lambda: _TR.from_storage({**t3s, "act_per_tensor_scale": act}, t3m)
    )
    _err(
        "slot_offsets",
        lambda: _TR.from_quantized(
            t2.bitstreams,
            t2.block_scales,
            t2.scale,
            t2.row_offsets,
            block_size=16,
            group_size=16,
            logical_dtype=_BF16,
            slot_offsets=_z(1, dt=torch.int64),
        ),
    )


@pytest.mark.gpu
@_gpu
def test_stacked_3d_slab_and_split_arena_gpu_parity() -> None:
    i8_c = _i8_3d()
    slab_g, vg = _pack_i8_slab(i8_c.to("cuda"))
    i8_g = _I8.from_storage(vg, {"group_size": 16, "dtype": _BF16})
    assert (
        i8_g.qdata.untyped_storage().data_ptr()
        == slab_g.untyped_storage().data_ptr()
        == i8_g.scale.untyped_storage().data_ptr()
    )
    torch.testing.assert_close(i8_g.dequantize().cpu(), i8_c.dequantize(), rtol=0, atol=0)

    mc = _t3d(widths=((4,), (8,), (12,)))
    mg, ag, sog, tvg = _pack_split_arena(mc.to("cuda"), reverse=True)
    sg = _TR.from_storage(tvg, {"block_size": 16, "group_size": 16, "dtype": _BF16})
    assert sg.bitstreams is ag
    assert sg.slot_offsets is sog
    orig = mc.dequantize()
    torch.testing.assert_close(sg.dequantize().cpu(), orig, rtol=0, atol=0)
    sg.validate_cpu_slots({"row_offsets": mc.row_offsets, "slot_offsets": sog.cpu()})

    _swap_slots(mg, 0, 2, sog)
    sw = sg.dequantize().cpu()
    torch.testing.assert_close(sw[0], orig[2], rtol=0, atol=0)
    torch.testing.assert_close(sw[2], orig[0], rtol=0, atol=0)


def test_weight_metadata_codec_round_trip_hash_and_rejections() -> None:
    assert SUPPORTED_WEIGHT_FORMATS == ("convrot_int8", "convrot_trellis")
    assert (_QW.format_id, _I8.format_id, _TR.format_id) == ("", "convrot_int8", "convrot_trellis")
    assert (resolve_weight_format("convrot_int8"), resolve_weight_format("convrot_trellis")) == (
        _I8,
        _TR,
    )

    for w in (
        _i8_2d(),
        _i8_2d(static_act=True),
        _i8_conv3d(),
        _i8_3d(dtype=_FP32),
        _t_uni(),
        _t_var(),
        _t3d(dtype=_FP16),
    ):
        enc = _enc(w)
        assert enc == _enc(w.to("meta"))
        sp = _dec(json.loads(json.dumps(enc, sort_keys=True)))
        assert (sp.format, sp.weight_type) == (type(w).format_id, type(w))
        assert sp.to_json_dict() == _enc(sp) == _enc(sp.weight_type, sp.metadata) == enc
        assert (
            sp.required_slots,
            sp.optional_slots,
            sp.cpu_validated_slots,
            sp.variable_storage_slots,
        ) == (
            tuple(type(w).tensor_data_names),
            tuple(type(w).optional_tensor_data_names),
            tuple(type(w).cpu_validated_slots),
            tuple(type(w).variable_storage_slots),
        )
        ts, om = w.as_storage()
        assert dict(sp.metadata) == om
        rb = sp.weight_type.from_storage(ts, sp.metadata)
        assert (type(rb), rb.shape, rb.dtype) == (type(w), w.shape, w.dtype)
        assert all(getattr(rb, k).data_ptr() == v.data_ptr() for k, v in ts.items())

    for w3, exp_var, pack in (
        (_i8_3d(), (), lambda w: _pack_i8_slab(w)[1]),
        (_t3d(), (("bitstreams", "slot_offsets"),), lambda w: _pack_split_arena(w)[3]),
    ):
        sp = _dec(_enc(w3))
        assert sp.variable_storage_slots == exp_var
        _deq_eq(sp.weight_type.from_storage(pack(w3), sp.metadata), w3)

    b_i8: dict[str, object] = {"format": "convrot_int8", "group_size": 64, "dtype": "bfloat16"}
    b_tr: dict[str, object] = {**b_i8, "format": "convrot_trellis", "block_size": 256}
    s1, s3 = _dec(b_i8), _dec(b_tr)
    s2 = WeightMetadataSpec("convrot_int8", _I8, {"group_size": 64, "dtype": _BF16})
    assert (s1 == s2, hash(s1) == hash(s2), s1 != s3, {s1: "i8", s3: "tr"}[s2]) == (
        True,
        True,
        True,
        "i8",
    )
    with pytest.raises(TypeError):
        s1.metadata["group_size"] = 16  # type: ignore[index]

    for match, payload in (
        ("missing required field 'format'", {"group_size": 64, "dtype": "bfloat16"}),
        ("field 'format' must be a str", {**b_i8, "format": 3}),
        ("unsupported quantized weight format", {**b_i8, "format": "int8_tensorwise"}),
        ("missing required fields", {"format": "convrot_int8", "group_size": 64}),
        ("unexpected fields", {**b_i8, "extra": 1}),
        ("must be an int", {**b_i8, "group_size": True}),
        ("group size", {**b_i8, "group_size": 32}),
        ("block_size", {**b_tr, "block_size": 48}),
        ("field 'dtype' must be one of", {**b_i8, "dtype": "float64"}),
    ):
        _err(match, partial(_dec, payload))

    i8, m64 = _i8_2d(), {"group_size": 64, "dtype": _BF16}
    _err("format_id must be a str", partial(resolve_weight_format, 123), TypeError)  # type: ignore[arg-type]
    _err("unsupported quantized weight format", partial(resolve_weight_format, "nvfp4"))
    _err("mapping", partial(_dec, "not-a-dict"), TypeError)  # type: ignore[arg-type]
    _err("does not match", partial(WeightMetadataSpec, "convrot_trellis", _I8, m64))
    for match, exc, args in (
        ("transposed", NotImplementedError, (i8.t(),)),
        ("does not accept metadata alongside a QuantizedWeight", ValueError, (i8, m64)),
        ("does not accept metadata alongside a WeightMetadataSpec", ValueError, (s1, m64)),
        ("requires metadata", ValueError, (_I8,)),
        ("not a registered", ValueError, (_QW, {})),
        (
            "field 'dtype' must be one of",
            ValueError,
            (_I8, {"group_size": 64, "dtype": "bfloat16"}),
        ),
        ("encode_weight_metadata expects", TypeError, (torch.empty(2, 2),)),
    ):
        _err(match, partial(_enc, *args), exc)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Uniform Trellis 2-D & 3-D storage, cat/copy/flatten, and GPU parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("bs", "bpb"), [(64, 28), (64, 32), (256, 80), (256, 112)])
def test_trellis_uniform_2d_storage_round_trip_and_slicing_cpu(bs: int, bpb: int) -> None:
    u, v = _u2d(rows=16, bpr=2, bs=bs, gs=64, bpb=bpb, act=True)
    ts, meta = u.as_storage()
    assert set(ts) == {"bitstreams", "block_scales", "scale", "act_per_tensor_scale"}
    assert (ts["bitstreams"].shape, meta, u.row_offsets) == (
        (16, 2 * bpb),
        {"block_size": bs, "group_size": 64, "dtype": _BF16},
        None,
    )
    _assert_uniform(_round_trip(u))
    _deq_eq(u, v)

    idx = torch.tensor([[0, 7, 15, 3]], dtype=torch.int64)
    torch.testing.assert_close(F.embedding(idx, u), F.embedding(idx, v), rtol=0, atol=0)

    s_bs = torch.empty((16, 4 * bpb), dtype=torch.uint8)[:, ::2]
    s_bs.copy_(ts["bitstreams"])
    wrapped = _TR.from_quantized(
        s_bs,
        ts["block_scales"],
        ts["scale"].squeeze(1),
        block_size=bs,
        group_size=64,
        logical_dtype=_BF16,
        act_per_tensor_scale=ts["act_per_tensor_scale"],
    )
    _assert_uniform(wrapped)
    _deq_eq(wrapped, v)

    u.validate_cpu_slots({})
    _err(
        "unexpected CPU slots",
        partial(u.validate_cpu_slots, {"row_offsets": torch.zeros(1, dtype=torch.int32)}),
    )

    for plan, exp in (
        (u.row_slice_plan(3, 11), v.dequantize()[3:11]),
        (u.col_slice_plan(bs, 2 * bs), v.dequantize()[:, bs : 2 * bs]),
    ):
        assert "row_offsets" not in plan.slots
        sl = _apply_plan(u, plan, exact_keys=True)
        _assert_uniform(sl)
        _deq_eq(sl, exp)

    for sh, exp in (
        (_shard(u, dim=0, start=4, length=7), v.dequantize()[4:11]),
        (_shard(u, dim=1, start=bs, length=bs), v.dequantize()[:, bs : 2 * bs]),
    ):
        _assert_uniform(sh)
        _deq_eq(sh, exp)

    ec = _apply_plan(u, u.col_slice_plan(0, 0), exact_keys=True)
    assert ec.shape == (16, 0)
    _round_trip(ec)

    mu = _TR.from_storage({k: torch.empty_like(t, device="meta") for k, t in ts.items()}, meta)
    _assert_uniform(mu)
    assert _shard(mu, dim=0, start=2, length=4).shape == (4, 2 * bs)
    with FakeTensorMode() as fm:
        fu = _TR.from_storage({k: fm.from_tensor(t) for k, t in ts.items()}, meta)
        _assert_uniform(fu)
        assert fu.dequantize().shape == u.shape
    for view in (u.to(dtype=_FP16), u.detach(), u.t().t()):
        _assert_uniform(view)


def test_trellis_uniform_cat_copy_empty_and_flatten_cpu() -> None:
    ua, va = _u2d(rows=8, bpr=2, bpb=32, seed=201)
    ub, vb = _u2d(rows=12, bpr=2, bpb=32, seed=202)
    uc, vc = _u2d(rows=6, bpr=2, bpb=24, seed=203)

    for pair, exp_var, ref_p in (
        ([ua, ub], False, [va, vb]),
        ([ua, uc], True, [va, vc]),
        ([ua, vb], True, [va, vb]),
    ):
        cat = torch.cat(pair, dim=0)
        assert isinstance(cat, _TR)
        assert ("row_offsets" in cat.as_storage()[0]) == exp_var
        _deq_eq(cat, torch.cat([w.dequantize() for w in ref_p], dim=0))

    dst = ua.to(copy=True)
    alias, dt_v, orig = dst.detach(), dst.to(dtype=_FP16), dst.dequantize()
    voff = torch.zeros(9, dtype=torch.int32)
    voff[1:] = torch.tensor([24, 40] * 4, dtype=torch.int32).cumsum(0)
    vsame = _TR.from_storage(
        {
            "bitstreams": torch.randint(0, 256, (int(dst.bitstreams.numel()),), dtype=torch.uint8),
            "block_scales": torch.randint(1, 64, (8, 2), dtype=torch.uint8),
            "scale": torch.full((8, 1), 0.02),
            "row_offsets": voff,
        },
        {"block_size": 64, "group_size": 64, "dtype": _BF16},
    )
    _err("storage tensors do not match", partial(dst.copy_, vsame))
    _err("storage tensors do not match", partial(vsame.copy_, dst))
    for w in (dst, alias, dt_v):
        _assert_uniform(w)
    _deq_eq(alias, orig)
    ua2, _ = _u2d(rows=8, bpr=2, bpb=32, seed=204)
    dst.copy_(ua2)
    _assert_uniform(alias)
    _deq_eq(alias, ua2)

    for rows, bpr, bpb, exp_bs in ((0, 2, 32, (0, 64)), (8, 0, 0, (8, 0))):
        ew, _ = _u2d(rows=rows, bpr=bpr, bpb=bpb)
        assert ew.as_storage()[0]["bitstreams"].shape == exp_bs
        _round_trip(ew)
        ew.validate_cpu_slots({})

    u2, _ = _u2d(rows=16, bpr=2, bs=256, bpb=112, act=True)
    gen = torch.Generator().manual_seed(305)
    _, v3d = _pack_u3d_slab(
        torch.randint(0, 256, (3, 8, 224), dtype=torch.uint8, generator=gen),
        torch.randint(1, 64, (3, 8, 2), dtype=torch.uint8, generator=gen),
        torch.rand((3, 8, 1), generator=gen) * 0.05 + 0.01,
    )
    u3 = _TR.from_storage(v3d, {"block_size": 256, "group_size": 64, "dtype": _BF16})
    for w in (u2, u3):
        meta = w.as_storage()[1]
        with FakeTensorMode() as fm:
            fw = fm.from_tensor(w)
            _assert_uniform(fw)
            assert fw.as_storage()[1] == meta
            if w.ndim == 2:
                assert "row_offsets" not in fw.row_slice_plan(2, 6).slots
                assert "row_offsets" not in fw.col_slice_plan(0, 256).slots
        names, attrs = w.__tensor_flatten__()
        rb = _TR.__tensor_unflatten__({n: getattr(w, n) for n in names}, attrs)
        rst = _assert_uniform(rb)
        assert rb.as_storage()[1] == meta
        assert rst["bitstreams"].stride() == w.as_storage()[0]["bitstreams"].stride()
        _deq_eq(rb, w)


@pytest.mark.parametrize(("bs", "bpb"), [(64, 28), (256, 112)])
def test_trellis_uniform_3d_contiguous_and_strided_slab_cpu(bs: int, bpb: int) -> None:
    gen = torch.Generator().manual_seed(301)
    slots, rows, bpr = 4, 8, 2
    rb = bpr * bpb
    bs3 = torch.randint(0, 256, (slots, rows, rb), dtype=torch.uint8, generator=gen)
    bsc3 = torch.randint(1, 64, (slots, rows, bpr), dtype=torch.uint8, generator=gen)
    sc3 = torch.rand((slots, rows, 1), generator=gen) * 0.05 + 0.01
    meta = {"block_size": bs, "group_size": 64, "dtype": _BF16}

    contig = _TR.from_storage({"bitstreams": bs3, "block_scales": bsc3, "scale": sc3}, meta)
    ref = uniform_to_variable(contig).dequantize()
    slab, views = _pack_u3d_slab(bs3, bsc3, sc3)
    strided = _TR.from_storage(views, meta)

    for w in (contig, strided):
        st = _assert_uniform(w)
        assert st["bitstreams"].shape == (slots, rows, rb)
        _round_trip(w)
        w.validate_cpu_slots({})
        _deq_eq(w, ref)
    assert strided.bitstreams.data_ptr() == views["bitstreams"].data_ptr()
    assert strided.as_storage()[0]["bitstreams"].stride() == views["bitstreams"].stride()

    _swap_slots(slab, 0, 2)
    sw = strided.dequantize()
    torch.testing.assert_close(sw[0], ref[2], rtol=0, atol=0)
    torch.testing.assert_close(sw[2], ref[0], rtol=0, atol=0)
    strided.copy_(contig)
    _deq_eq(strided, ref)

    _assert_uniform(_empty_u((slots, rows), bpr, bpb, bs=bs, dev="meta"))
    _round_trip(_empty_u((0, rows), bpr, bpb, bs=bs))


@pytest.mark.gpu
@_gpu
def test_trellis_uniform_gpu_2d_and_3d_slab_moe_compile() -> None:
    u2, v2 = _u2d(rows=64, bpr=2, bs=256, gs=64, bpb=112, device="cuda", seed=401)
    x = torch.randn(5, 512, device="cuda", dtype=_BF16) * 0.2
    with torch.inference_mode():
        assert torch.equal(F.linear(x, u2), F.linear(x, v2))
        idx = torch.tensor([[0, 17, 63]], device="cuda", dtype=torch.int64)
        assert torch.equal(F.embedding(idx, u2), F.embedding(idx, v2))
        tu, tv = u2.empty_active(_I8, device="cuda"), v2.empty_active(_I8, device="cuda")
        u2.transcode(out=tu)
        v2.transcode(out=tv)
        assert torch.equal(tu.qdata, tv.qdata)
        assert torch.equal(tu.scale, tv.scale)
        assert torch.equal(
            torch.compile(F.linear, fullgraph=True, dynamic=True)(x, u2), F.linear(x, v2)
        )

    if trellis_encoder_available():
        hp2 = torch.randn(64, 512, device="cuda", dtype=_BF16) * 0.1
        eu = _TR.from_hp(hp2, group_size=64, code_bits=3.5)
        et, em = eu.as_storage()
        assert "row_offsets" not in et
        assert et["bitstreams"].shape == (64, 224)
        assert torch.equal(F.linear(x, _TR.from_storage(et, em)), F.linear(x, eu))

        e3 = _TR.from_hp(
            torch.randn(4, 64, 512, device="cuda", dtype=_BF16) * 0.1, group_size=64, code_bits=4.0
        )
        assert _assert_uniform(e3)["bitstreams"].shape == (4, 64, 256)
        assert (
            "row_offsets"
            in _TR.from_hp(hp2, group_size=64, code_bits=torch.full((64,), 3.5)).as_storage()[0]
        )

    gen = torch.Generator().manual_seed(402)
    meta = {"block_size": 256, "group_size": 64, "dtype": _BF16}

    def _slab3(out_d: int) -> tuple[torch.Tensor, ConvRotTrellisTensor]:
        sl, vs = _pack_u3d_slab(
            torch.randint(0, 256, (4, out_d, 112), dtype=torch.uint8, generator=gen).cuda(),
            torch.randint(1, 64, (4, out_d, 1), dtype=torch.uint8, generator=gen).cuda(),
            (torch.rand((4, out_d, 1), generator=gen) * 0.05 + 0.01).cuda(),
        )
        return sl, _TR.from_storage(vs, meta)

    gu_sl, gu_u = _slab3(512)
    dn_sl, dn_u = _slab3(256)
    assert (gu_u.row_offsets, gu_u.slot_offsets, dn_u.row_offsets, dn_u.slot_offsets) == (
        None,
        None,
        None,
        None,
    )
    gu_ref, dn_ref = uniform_to_variable(gu_u), uniform_to_variable(dn_u)
    h = torch.randn(2, 256, device="cuda", dtype=_BF16) * 0.1
    ids = torch.tensor([[0, 2], [1, 3]], device="cuda", dtype=torch.int64)
    wt = torch.tensor([[0.6, 0.4], [0.5, 0.5]], device="cuda", dtype=_BF16)
    moe = piper_kernels.ops.moe_ffn
    with torch.inference_mode():
        ref = moe(h, gu_ref, dn_ref, ids, wt)
        assert torch.equal(moe(h, gu_u, dn_u, ids, wt), ref)
        assert torch.equal(
            torch.compile(moe, fullgraph=True, dynamic=True)(h, gu_u, dn_u, ids, wt), ref
        )
        _swap_slots(gu_sl, 0, 2)
        _swap_slots(dn_sl, 0, 2)
        assert torch.equal(
            moe(h, gu_u, dn_u, torch.tensor([[2, 0], [1, 3]], device="cuda"), wt), ref
        )


# ---------------------------------------------------------------------------
# 3-D slot slicing, storage layout alignment, cat_plan, stack_plan, >int32 meta
# ---------------------------------------------------------------------------


def _verify_unbind(
    w: QuantizedWeight, *, keys: set[str], cslots: Mapping[str, torch.Tensor] | None = None
) -> tuple[StoragePlan, ...]:
    mw, ref = w.to("meta"), w.dequantize()
    plans = mw.slot_slice_plans(cpu_slots=cslots)
    assert plans == w.slot_slice_plans()
    assert len(plans) == w.shape[0]
    assert mw.slot_slice_plans((), cpu_slots=cslots) == ()
    for i, p in enumerate(plans):
        assert (p,) == mw.slot_slice_plans((i,), cpu_slots=cslots) == w.slot_slice_plans((i,))
        assert set(p.slots) == keys
        sw = _apply_plan(w, p)
        assert (type(sw), sw.shape, set(sw.as_storage()[0])) == (type(w), tuple(w.shape[1:]), keys)
        _deq_eq(sw, ref[i])
        _round_trip(sw)
    return plans


def test_slot_slice_plan_and_unbind_int8_and_trellis_meta_cpu_fake() -> None:
    for dt, gs in ((_BF16, 16), (_FP16, 64)):
        w = _i8_3d(slots=4, gs=gs, dtype=dt)
        ps = _verify_unbind(w, keys={"qdata", "scale"})
        assert w.to("meta").slot_slice_plans(range(1, 3)) == ps[1:3]
        assert w.to("meta").slot_slice_plans([3, 0, 3]) == (ps[3], ps[0], ps[3])
        assert ps[1].slots == {"qdata": SlotSpan(1024, (16, 64)), "scale": SlotSpan(16, (16, 1))}
        ps[0].metadata["group_size"] = -1  # type: ignore[index]
        assert ps[1].metadata["group_size"] == gs

    ei8 = _I8.from_hp(torch.empty((0, 8, 64), dtype=_BF16), group_size=16)
    assert (
        ei8.slot_slice_plans()
        == ei8.to("meta").slot_slice_plans()
        == ei8.slot_slice_plans(range(0))
        == ()
    )
    _err("0 <= index < 0", partial(ei8.slot_slice_plans, (0,)))
    for r, c in ((0, 64), (8, 0)):
        ei = _empty_i8((3, r, c))
        assert all(_apply_plan(ei, p).shape == (r, c) for p in ei.to("meta").slot_slice_plans())

    for bs, gs, bpb in ((16, 16, 8), (256, 64, 112)):
        u3 = _u3d(slots=3, rows=8, bpr=2, bs=bs, gs=gs, bpb=bpb)
        ps = _verify_unbind(u3, keys={"bitstreams", "block_scales", "scale"})
        assert ps == u3.to("meta").slot_slice_plans(cpu_slots={})
        assert u3.to("meta").slot_slice_plans(range(2, -1, -1)) == ps[::-1]

    assert _u3d(slots=0).to("meta").slot_slice_plans() == ()
    zc = _u3d(slots=2, rows=4, bpr=0, bpb=0)
    assert all(_apply_plan(zc, p).shape == (4, 0) for p in zc.to("meta").slot_slice_plans())

    for bs, gs, widths, gap in (
        (16, 16, ((4, 8, 12, 8), (12, 4, 8, 4), (8, 8, 12, 12)), 12),
        (256, 256, ((64, 96, 128, 192), (32, 48, 112, 160)), 24),
    ):
        base = _t3d(slots=len(widths), rows=4, blocks=2, bs=bs, gs=gs, widths=widths)
        arena, so = _repack_arena(base, gap=gap, reverse=True, fill=0xA5, tail=gap)
        rep = _TR.from_storage(
            {**base.as_storage()[0], "bitstreams": arena, "slot_offsets": so}, base.as_storage()[1]
        )
        st = rep.as_storage()[0]
        g_sl = {k: st[k] for k in type(rep).cpu_validated_slots if k in st}
        assert set(g_sl) == {"row_offsets", "slot_offsets"}
        for p in _verify_unbind(
            rep, keys={"bitstreams", "block_scales", "scale", "row_offsets"}, cslots=g_sl
        ):
            sw = _apply_plan(rep, p)
            assert isinstance(sw, _TR)
            sw.validate_cpu_slots({"row_offsets": sw.row_offsets})

    ev = _t3d(slots=0)
    assert ev.slot_offsets is not None
    assert (
        ev.slot_slice_plans()
        == ev.to("meta").slot_slice_plans(cpu_slots=_cs(ev.row_offsets, ev.slot_offsets))
        == ()
    )
    zr = _empty_v(
        (2, 0),
        2,
        16,
        bs=16,
        gs=16,
        row_offsets=_z(2, 1, dt=torch.int32),
        slot_offsets=torch.tensor([16, 16], dtype=torch.int64),
    )
    zr.bitstreams.zero_()
    for p in zr.slot_slice_plans():
        assert p.slots["bitstreams"] == SlotSpan(0, (0,))
        assert _apply_plan(zr, p).shape == (0, 32)

    with FakeTensorMode():
        fi8 = _empty_i8((3, 8, 64))
        assert len(fi8.slot_slice_plans()) == 3
        assert (fi8.slot_slice_plans()[2],) == fi8.slot_slice_plans((2,))
        assert len(_empty_u((2, 4), 2, 28).slot_slice_plans()) == 2


def test_slot_slice_plan_rejections() -> None:
    stub = _StubWeight((2, 8, 64))
    _err("3-D slot slicing", stub.slot_slice_plans, NotImplementedError)
    _err("3-D slot slicing", partial(stub.slot_slice_plans, (0,)), NotImplementedError)
    for w in (_i8_2d(), _i8_conv3d(), _t_var(), _u2d()[0]):
        _err("3-D", w.slot_slice_plans, NotImplementedError)
        _err("3-D", partial(w.slot_slice_plans, (0,)), NotImplementedError)

    i8_3, u3, t3 = _i8_3d(), _u3d(slots=2, rows=4, bpr=2), _t3d()
    ust, um = u3.as_storage()
    u3_v = _pack_u3d_slab(ust["bitstreams"], ust["block_scales"], ust["scale"])[1]
    for strided in (
        _I8.from_storage(_pack_i8_slab(i8_3)[1], i8_3.as_storage()[1]),
        _TR.from_storage(u3_v, um),
        _TR.from_storage(_pack_split_arena(t3)[3], t3.as_storage()[1]),
    ):
        _err("contiguous 3-D storage", strided.slot_slice_plans)
        _err("contiguous 3-D storage", partial(strided.slot_slice_plans, (0,)))

    i8_m, t3_m = i8_3.to("meta"), t3.to("meta")
    assert t3.slot_offsets is not None
    for bad_seq in (0, "0", b"0", {0}, torch.tensor([0])):
        _err("sequence of concrete integers", partial(i8_m.slot_slice_plans, bad_seq), TypeError)  # type: ignore[arg-type]
    for bad_idx in (True, False, 1.0, None, "0"):
        _err("concrete integers", partial(i8_m.slot_slice_plans, (bad_idx,)), TypeError)  # type: ignore[arg-type]
    for bad_b in ((-1,), (3,), (0, 10), range(-1, 2), range(1, 4)):
        _err("0 <= index < 3", partial(i8_m.slot_slice_plans, bad_b))

    ro, so, ev = t3.row_offsets, t3.slot_offsets, _t3d(slots=0)
    b_st, b_so = ro.clone(), so.clone()
    b_st[1, :] += 4
    b_so[0] = t3.bitstreams.numel()
    for match, w, idx, cs in (
        ("unexpected CPU slots", i8_m, (0,), _cs(None, _z(3, dt=torch.int64))),
        ("unexpected CPU slots", u3.to("meta"), None, _cs(_z(2, 5, dt=torch.int32))),
        ("missing CPU slots", t3_m, (0,), None),
        ("missing CPU slots", t3_m, None, _cs(ro)),
        ("missing CPU slots", t3_m, (0,), _cs(None, so)),
        ("start at 0", t3_m, (), _cs(b_st, so)),
        ("shorter than", t3_m, (0,), _cs(ro, b_so)),
        ("1-D int64", ev.to("meta"), None, _cs(ev.row_offsets, _z(1, dt=torch.int64))),
    ):
        _err(match, partial(w.slot_slice_plans, idx, cpu_slots=cs))  # type: ignore[arg-type]


def test_align_storage_layout_contracts_and_shared_expert_fusion() -> None:
    _err(
        "storage layout alignment",
        partial(_StubWeight().align_storage_layout, _StubWeight()),
        NotImplementedError,
    )

    i8_2, i8_act, i8_3, i8_c = _i8_2d(), _i8_2d(static_act=True), _i8_3d(), _i8_conv3d()
    u2, v2 = _u2d(rows=8, bpr=2, bpb=28, seed=601)
    u2_w, _ = _u2d(rows=8, bpr=2, bpb=32, seed=602)
    u2_act, v2_act = _u2d(rows=8, bpr=2, bpb=28, act=True, seed=603)
    u3 = _u3d(slots=3, rows=16, bpr=2, bpb=28)
    ws3 = ((16, 28, 32, 24), (24, 32, 16, 28), (28, 24, 32, 16))
    v3 = _t3d(slots=3, rows=16, blocks=2, bs=64, gs=64, widths=ws3)
    v3m, u3m = v3.to("meta"), u3.to("meta")

    for src, tgt in (
        (i8_2, i8_2),
        (i8_2, i8_3),
        (i8_3, i8_2),
        (i8_act, i8_act),
        (i8_c, i8_c),
        (u2, u3),
        (u2, u2),
        (v2, v3),
        (v3, v2),
    ):
        assert src.align_storage_layout(tgt.to("meta")) is src

    with torch.inference_mode():
        p2 = u2.align_storage_layout(v3m)
    assert p2 is not u2
    assert p2.bitstreams.ndim == 1
    assert p2.bitstreams.data_ptr() == u2.bitstreams.data_ptr()
    assert p2.bitstreams.untyped_storage().data_ptr() == u2.bitstreams.untyped_storage().data_ptr()
    assert p2.block_scales is u2.block_scales
    assert p2.scale is u2.scale
    assert set(p2.as_storage()[0]) == {"bitstreams", "block_scales", "scale", "row_offsets"}
    assert p2.as_storage()[1] == u2.as_storage()[1]
    p2.validate_cpu_slots(_cs(p2.row_offsets))
    _round_trip(p2)
    _deq_eq(p2, u2)

    p_act = u2_act.align_storage_layout(v2_act.to("meta"))
    assert p_act.act_per_tensor_scale is u2_act.act_per_tensor_scale
    assert {"act_per_tensor_scale", "row_offsets"}.issubset(p_act.as_storage()[0])

    p3 = u3.align_storage_layout(v3m)
    assert p3 is not u3
    assert (p3.bitstreams.ndim, p3.bitstreams.data_ptr()) == (1, u3.bitstreams.data_ptr())
    assert set(p3.as_storage()[0]) == {
        "bitstreams",
        "block_scales",
        "scale",
        "row_offsets",
        "slot_offsets",
    }
    p3.validate_cpu_slots(_cs(p3.row_offsets, p3.slot_offsets))
    _deq_eq(p3, u3)

    for ew in (_u2d(rows=4, bpr=0, bpb=0)[0], _u2d(rows=0, bpr=2, bpb=28)[0]):
        ep = ew.align_storage_layout(v2.to("meta"))
        ep.validate_cpu_slots(_cs(ep.row_offsets))
        assert "row_offsets" in ep.as_storage()[0]

    with FakeTensorMode():
        f_st = _empty_u((8,), 2, 28).align_storage_layout(_empty_v((8,), 2, 448)).as_storage()[0]
        assert set(f_st) == {"bitstreams", "block_scales", "scale", "row_offsets"}

    sh_g, _ = _u2d(rows=8, bpr=2, bpb=28, seed=610)
    sh_u, _ = _u2d(rows=8, bpr=2, bpb=28, seed=611)
    v3_sl = v3.slot_slice_plans()
    mcat = torch.cat([sh_g.to("meta"), sh_u.to("meta")], dim=0).align_storage_layout(v3m)
    assert (mcat.shape, set(mcat.as_storage()[0])) == (v3.shape[1:], set(v3_sl[0].slots))
    ccat = torch.cat([sh_g, sh_u], dim=0).align_storage_layout(v3m)
    assert set(ccat.as_storage()[0]) == set(_apply_plan(v3, v3_sl[0]).as_storage()[0])
    _deq_eq(ccat, torch.cat([sh_g.dequantize(), sh_u.dequantize()], dim=0))
    _assert_uniform(torch.cat([sh_g, sh_u], dim=0).align_storage_layout(u3m))

    i8_3m = i8_3.to("meta")
    for match, exc, src, tgt in (
        ("QuantizedWeight", TypeError, i8_2, torch.empty((8, 64))),
        ("transposed", NotImplementedError, i8_2.t(), i8_2),
        ("transposed", NotImplementedError, i8_2, i8_2.t()),
        ("act_per_tensor_scale", ValueError, i8_act, i8_3m),
        ("act_per_tensor_scale", ValueError, i8_2, i8_act),
        ("cannot align 2-D weight to 5-D", ValueError, i8_act.to(_FP16), i8_c),
        ("matching quantization metadata", ValueError, i8_2, _i8_3d(gs=64)),
        ("matching quantization metadata", ValueError, i8_2, _i8_3d(dtype=_FP16)),
        ("uniform target", ValueError, u2_w, u3m),
        ("variable-row weight to uniform target", ValueError, v2, u3m),
        ("matching weight format", ValueError, u2, i8_3m),
        ("act_per_tensor_scale", ValueError, u2_act, v3m),
        ("matching quantization metadata", ValueError, u2, _t3d(bs=16, gs=16)),
        ("transposed", NotImplementedError, u2.t(), v3),
        ("uniform target", ValueError, torch.cat([sh_g, u2_w], dim=0), u3m),
    ):
        _err(match, partial(src.align_storage_layout, tgt), exc)  # type: ignore[arg-type]


@pytest.mark.gpu
@_gpu
def test_slot_slice_plan_and_align_storage_layout_gpu() -> None:
    x = torch.randn(3, 256, device="cuda", dtype=_BF16) * 0.2
    i8_3 = _i8_3d(slots=3, rows=64, cols=256, gs=64, device="cuda")
    for idx, p in enumerate(i8_3.to("meta").slot_slice_plans()):
        sw = _apply_plan(i8_3, p)
        ref = _I8.from_quantized(
            i8_3.qdata[idx], i8_3.scale[idx], group_size=64, logical_dtype=_BF16
        )
        with torch.inference_mode():
            assert torch.equal(F.linear(x, sw), F.linear(x, ref))

    tv3 = _t3d(
        slots=3,
        rows=64,
        blocks=1,
        bs=256,
        gs=64,
        widths=((64, 96, 112, 128), (96, 112, 64, 80), (112, 80, 96, 64)),
        device="cuda",
    )
    assert tv3.slot_offsets is not None
    cs = {"row_offsets": tv3.row_offsets.cpu(), "slot_offsets": tv3.slot_offsets.cpu()}
    vps = tv3.to("meta").slot_slice_plans(cpu_slots=cs)
    assert vps == tv3.slot_slice_plans(cpu_slots=cs)
    for idx, p in enumerate(vps):
        sw = _apply_plan(tv3, p)
        with torch.inference_mode():
            _deq_eq(sw, tv3.dequantize()[idx])
            assert torch.isfinite(F.linear(x, sw)).all()

    u2, _ = _u2d(rows=64, bpr=1, bs=256, bpb=112, device="cuda")
    a2 = u2.align_storage_layout(tv3.to("meta"))
    assert a2.bitstreams.data_ptr() == u2.bitstreams.data_ptr()
    assert "row_offsets" in a2.as_storage()[0]
    with torch.inference_mode():
        assert torch.equal(F.linear(x, a2), F.linear(x, u2))

    gu_u = _u3d(slots=2, rows=512, bpr=1, bs=256, bpb=112, device="cuda", seed=703)
    dn_u = _u3d(slots=2, rows=256, bpr=1, bs=256, bpb=112, device="cuda", seed=702)
    gu_v, dn_v = (
        gu_u.align_storage_layout(tv3.to("meta")),
        dn_u.align_storage_layout(tv3.to("meta")),
    )
    assert gu_v.bitstreams.data_ptr() == gu_u.bitstreams.data_ptr()
    assert dn_v.bitstreams.data_ptr() == dn_u.bitstreams.data_ptr()
    h = torch.randn(2, 256, device="cuda", dtype=_BF16) * 0.1
    ids = torch.tensor([[0, 1], [1, 0]], device="cuda", dtype=torch.int64)
    wt = torch.tensor([[0.6, 0.4], [0.5, 0.5]], device="cuda", dtype=_BF16)
    with torch.inference_mode():
        assert torch.equal(
            piper_kernels.ops.moe_ffn(h, gu_v, dn_v, ids, wt),
            piper_kernels.ops.moe_ffn(h, gu_u, dn_u, ids, wt),
        )


def test_cat_plan_int8_and_trellis() -> None:
    i8_a = _i8_2d()
    i8_b = _I8.from_hp(torch.randn(16, 64, dtype=_BF16) * 0.2, group_size=16)
    p_i8 = _QW.cat_plan([i8_a.to("meta"), i8_b.to("meta")], dim=0)
    assert p_i8 == _I8.cat_plan([i8_a, i8_b], dim=0)
    assert p_i8.slots == {
        "qdata": ConcatSlotSpan(((0, None), (1, None)), (48, 64)),
        "scale": ConcatSlotSpan(((0, None), (1, None)), (48, 1)),
    }
    _deq_eq(_apply_plan([i8_a, i8_b], p_i8), torch.cat([i8_a, i8_b], dim=0))

    i8_st = _i8_2d(static_act=True)
    assert i8_st.act_per_tensor_scale is not None
    s0 = _apply_plan(i8_st, i8_st.row_slice_plan(0, 16), exact_keys=True)
    s1 = _apply_plan(i8_st, i8_st.row_slice_plan(16, 32), exact_keys=True)
    sh_act = torch.empty_like(i8_st.act_per_tensor_scale, device="meta")
    s0m, s1m = (
        _I8.from_storage(
            {**w.to("meta").as_storage()[0], "act_per_tensor_scale": sh_act}, w.as_storage()[1]
        )
        for w in (s0, s1)
    )
    sp = _QW.cat_plan([s0m, s1m], dim=0)
    assert sp.slots["act_per_tensor_scale"] is None
    _deq_eq(_apply_plan([s0, s1], sp), i8_st)

    ua, ub, uw = (
        _u2d(rows=8, bpr=1, bs=256, bpb=112)[0],
        _u2d(rows=12, bpr=1, bs=256, bpb=112)[0],
        _u2d(rows=8, bpr=1, bs=256, bpb=128)[0],
    )
    ws2 = ((64, 96, 112, 128), (96, 112, 64, 80))
    v3 = _t3d(slots=2, rows=8, blocks=1, bs=256, gs=64, widths=ws2)
    va = _apply_plan(v3, v3.slot_slice_plans([0])[0])
    assert isinstance(va, _TR)
    uam, ubm, uwm, vam = ua.to("meta"), ub.to("meta"), uw.to("meta"), va.to("meta")

    up = _QW.cat_plan([uam, ubm], dim=0)
    assert "row_offsets" not in up.slots
    _assert_uniform(_apply_plan([ua, ub], up))
    _deq_eq(_apply_plan([ua, ub], up), torch.cat([ua, ub], dim=0))

    mp = _QW.cat_plan([uam, uwm], dim=0)
    assert isinstance(mp.slots["row_offsets"], torch.Tensor)
    assert mp.slots["row_offsets"].device.type == "cpu"
    _deq_eq(_apply_plan([ua, uw], mp), torch.cat([ua, uw], dim=0))

    uvp = _QW.cat_plan([uam, vam], dim=0, cpu_slots=[None, _cs(va.row_offsets.cpu())])
    assert uvp == _QW.cat_plan([ua, va], dim=0)
    _deq_eq(_apply_plan([ua, va], uvp), torch.cat([ua, va], dim=0))

    uz = _empty_u((4,), 0, 0, bs=256)
    vz = _empty_v((4,), 0, 0, bs=256, row_offsets=torch.arange(0, 129, 32, dtype=torch.int32))
    uz.scale.fill_(1.0)
    vz.scale.fill_(1.0)
    mz, rz = torch.cat([uz, vz], dim=0), _apply_plan([uz, vz], _QW.cat_plan([uz, vz], dim=0))
    assert isinstance(mz, _TR)
    assert isinstance(rz, _TR)
    assert torch.equal(mz.row_offsets, rz.row_offsets)
    mz.validate_cpu_slots(_cs(mz.row_offsets))
    assert mz.row_slice_plan(0, 8) == rz.row_slice_plan(0, 8)

    with FakeTensorMode() as fm:
        vf = fm.from_tensor(va)
        _err("row_offsets", partial(_QW.cat_plan, [vf, vf], dim=0))
    _err("dim=0", partial(_QW.cat_plan, [uam, ubm], dim=1), NotImplementedError)
    _err("cannot concatenate", partial(_QW.cat_plan, [uam, i8_a.to("meta")]), NotImplementedError)
    _err("cpu_slots length", partial(_QW.cat_plan, [uam, vam], cpu_slots=[None]))
    _err("row_offsets", partial(_QW.cat_plan, [uam, vam]))


def test_align_storage_layout_plan_int8_and_trellis() -> None:
    i8_a, i8_3 = _i8_2d(), _i8_3d(slots=2, rows=48, cols=64, gs=16)
    assert i8_a.to("meta").align_storage_layout_plan(i8_3.to("meta")) is None

    ua, uw = _u2d(rows=8, bpr=1, bs=256, bpb=112)[0], _u2d(rows=8, bpr=1, bs=256, bpb=128)[0]
    ws2 = ((64, 96, 112, 128), (96, 112, 64, 80))
    v3 = _t3d(slots=2, rows=8, blocks=1, bs=256, gs=64, widths=ws2)
    va = _apply_plan(v3, v3.slot_slice_plans([0])[0])
    u3 = _u3d(slots=2, rows=20, bpr=1, bs=256, bpb=112)
    uam, u3m, v3m = ua.to("meta"), u3.to("meta"), v3.to("meta")

    assert uam.align_storage_layout_plan(u3m) is None
    assert va.to("meta").align_storage_layout_plan(v3m) is None
    al2 = uam.align_storage_layout_plan(v3m)
    assert al2 is not None
    assert isinstance(al2.slots["row_offsets"], torch.Tensor)
    assert al2.slots["bitstreams"] == SlotSpan(0, (int(ua.bitstreams.numel()),))
    r2 = _apply_plan([ua], al2)
    assert "row_offsets" in r2.as_storage()[0]
    _deq_eq(r2, ua)
    al3 = u3m.align_storage_layout_plan(v3m)
    assert al3 is not None
    assert isinstance(al3.slots["row_offsets"], torch.Tensor)
    assert isinstance(al3.slots["slot_offsets"], torch.Tensor)
    r3 = _apply_plan([u3], al3)
    assert "slot_offsets" in r3.as_storage()[0]
    _deq_eq(r3, u3)

    for match, src, tgt in (
        ("uniform target", uw, u3),
        ("variable-row weight", va, u3),
        ("matching weight format", ua, i8_3),
    ):
        _err(match, partial(src.to("meta").align_storage_layout_plan, tgt.to("meta")))


def test_stack_plan_and_3d_cat_plan_int8_and_trellis() -> None:
    i8_a = _i8_2d()
    i8_b = _I8.from_hp(torch.randn(32, 64, dtype=_BF16) * 0.2, group_size=16)
    i8_3 = _i8_3d(slots=2, rows=32, cols=64, gs=16)
    sp = _QW.stack_plan([i8_a.to("meta"), i8_b.to("meta")], dim=0)
    assert sp == _I8.stack_plan([i8_a, i8_b], dim=-3)
    _deq_eq(_apply_plan([i8_a, i8_b], sp), torch.stack([i8_a, i8_b], dim=0))
    single = _apply_plan([i8_a], _QW.stack_plan([i8_a.to("meta")], dim=0))
    assert single.shape == (1, 32, 64)
    _deq_eq(single, i8_a.unsqueeze(0))
    c3 = _QW.cat_plan([i8_3.to("meta"), single.to("meta")], dim=-3)
    assert c3 == _I8.cat_plan([i8_3, single], dim=0)
    _deq_eq(_apply_plan([i8_3, single], c3), torch.cat([i8_3, i8_a.unsqueeze(0)], dim=0))
    _err("act_per_tensor_scale", partial(_QW.stack_plan, [_i8_2d(static_act=True).to("meta")]))

    ua = _u2d(rows=8, bpr=1, bs=256, bpb=64, seed=601)[0]
    ub = _u2d(rows=8, bpr=1, bs=256, bpb=64, seed=602)[0]
    uw = _u2d(rows=8, bpr=1, bs=256, bpb=96, seed=603)[0]
    uam, ubm, uwm = ua.to("meta"), ub.to("meta"), uw.to("meta")
    us = _QW.stack_plan([uam, ubm], dim=0)
    assert "row_offsets" not in us.slots
    assert "slot_offsets" not in us.slots
    _deq_eq(_apply_plan([ua, ub], us), torch.stack([ua, ub], dim=0))
    ms = _QW.stack_plan([uam, uwm], dim=-3)
    assert isinstance(ms.slots["row_offsets"], torch.Tensor)
    assert isinstance(ms.slots["slot_offsets"], torch.Tensor)
    _deq_eq(_apply_plan([ua, uw], ms), torch.stack([ua, uw], dim=0))

    vf = make_trellis_3d(
        1, 16, 256, block_size=256, group_size=64, widths_per_slot=((48, 80),), seed=604
    )
    v2 = _apply_plan(vf, vf.slot_slice_plans([0])[0])
    v2s = _apply_plan(v2, v2.row_slice_plan(4, 12))
    assert isinstance(v2s, _TR)
    assert int(v2s.row_offsets[0].item()) > 0
    st_uv = _QW.stack_plan([uam, v2s.to("meta")], dim=0, cpu_slots=[None, _cs(v2s.row_offsets)])
    ruv = _apply_plan([ua, v2s], st_uv)
    assert isinstance(ruv, _TR)
    assert ruv.slot_offsets is not None
    assert int(ruv.row_offsets[1, 0].item()) == 0
    ruv.validate_cpu_slots(_cs(ruv.row_offsets, ruv.slot_offsets))
    _deq_eq(ruv, torch.stack([ua, v2s], dim=0))


def test_3d_cat_plan_trellis_alignment_coalescing_zero_dims_and_errors() -> None:
    uw = _u2d(rows=8, bpr=1, bs=256, bpb=96, seed=603)[0]
    vb = make_trellis_3d(
        2, 8, 256, block_size=256, group_size=64, widths_per_slot=((48, 80), (64, 96)), seed=605
    )
    assert vb.slot_offsets is not None
    sh1 = _apply_plan([uw], _QW.stack_plan([uw.to("meta")]))
    sh1m = sh1.to("meta")

    tight = _QW.cat_plan(
        [vb.to("meta"), sh1m], dim=0, cpu_slots=[_cs(vb.row_offsets, vb.slot_offsets), None]
    )
    assert isinstance(tight.slots["bitstreams"], ConcatSlotSpan)
    assert len(tight.slots["bitstreams"].parts) == 2

    s0, s1 = int(vb.row_offsets[0, -1].item()), int(vb.row_offsets[1, -1].item())
    pad_bs = torch.full((s1 + 64 + s0 + 4,), 0xCD, dtype=torch.uint8)
    pad_bs[:s1].copy_(vb.bitstreams[s0 : s0 + s1])
    pad_bs[s1 + 64 : s1 + 64 + s0].copy_(vb.bitstreams[:s0])
    re_so = torch.tensor([s1 + 64, 0], dtype=torch.int64)
    vp = _TR.from_storage(
        {**vb.as_storage()[0], "bitstreams": pad_bs, "slot_offsets": re_so}, vb.as_storage()[1]
    )
    c3 = _QW.cat_plan([vp.to("meta"), sh1m], dim=0, cpu_slots=[_cs(vp.row_offsets, re_so), None])
    assert c3 == _QW.cat_plan([vp, sh1], dim=0)
    assert isinstance(c3.slots["bitstreams"], ConcatSlotSpan)
    assert len(c3.slots["bitstreams"].parts) == 3
    r3 = _apply_plan([vp, sh1], c3)
    assert isinstance(r3, _TR)
    assert r3.slot_offsets is not None
    assert (r3.shape, int(r3.bitstreams.numel())) == ((3, 8, 256), s0 + s1 + 768)
    assert bool((r3.slot_offsets % 8 == 0).all())
    cs3 = _cs(r3.row_offsets, r3.slot_offsets)
    r3.validate_cpu_slots(cs3)
    _deq_eq(r3, torch.cat([vb, uw.unsqueeze(0)], dim=0))
    for i, sp in enumerate(r3.to("meta").slot_slice_plans(cpu_slots=cs3)):
        _deq_eq(_apply_plan(r3, sp), r3.dequantize()[i])

    u0, v0 = _empty_u((0, 4), 1, 64, bs=256), _empty_v((0, 4), 1, 0, bs=256)
    ep = _QW.cat_plan([u0, v0], dim=0)
    assert isinstance(ep.slots["bitstreams"], ConcatSlotSpan)
    assert len(ep.slots["bitstreams"].parts) == 1
    re = _apply_plan([u0, v0], ep)
    assert re.shape == (0, 4, 256)
    _deq_eq(re, torch.cat([u0, v0], dim=0))

    v3 = make_trellis_3d(
        2, 4, 256, block_size=256, group_size=64, widths_per_slot=((64, 96), (48, 80)), seed=608
    )
    v3m, u2m = v3.to("meta"), _u2d(rows=4, bpr=1, bs=256, bpb=64, seed=609)[0].to("meta")
    _err("slot_offsets", partial(_QW.cat_plan, [v3m, v3m], dim=0))
    _err("same ndim", partial(_QW.cat_plan, [v3m, u2m], dim=0))
    _err("2-D", partial(_QW.stack_plan, [v3m], dim=0), NotImplementedError)
    _err("dim=0", partial(_QW.stack_plan, [u2m], dim=1), NotImplementedError)
    _err("cpu_slots length", partial(_QW.stack_plan, [u2m, u2m], cpu_slots=[None]))
    with FakeTensorMode() as fm:
        v3f = fm.from_tensor(v3)
        _err("slot_offsets", partial(_QW.cat_plan, [v3f, v3f], dim=0))


def test_trellis_uniform_large_meta_table_and_int32_guard() -> None:
    """Large uniform meta tables (>int32) support planning/slicing; int32 paths fail closed."""
    bpb, shard_rows, ple_rows = 80, 20_000_000, 160_003_584
    total_rows = 2 * shard_rows
    assert shard_rows * bpb < (1 << 31) - 1 < total_rows * bpb

    def _mu(r: int, blk: int = 1, w: int = bpb, dev: str = "meta") -> ConvRotTrellisTensor:
        return _empty_u((r,), blk, w, bs=128, dev=dev)

    sa, sb = _mu(shard_rows), _mu(shard_rows)
    cp = _QW.cat_plan([sa, sb], dim=0)
    assert "row_offsets" not in cp.slots
    assert cp.slots["bitstreams"] == ConcatSlotSpan(((0, None), (1, None)), (total_rows, bpb))
    merged = torch.cat([sa, sb], dim=0)
    assert isinstance(merged, _TR)
    assert merged.shape == (total_rows, 128)
    _assert_uniform(merged)

    huge = _mu(ple_rows)
    assert (huge.shape, _assert_uniform(huge)["bitstreams"].shape, huge.as_storage()[1]) == (
        (ple_rows, 128),
        (ple_rows, bpb),
        {"block_size": 128, "group_size": 64, "dtype": _BF16},
    )
    huge.validate_cpu_slots({})
    assert huge.row_slice_plan(0, 1).slots["bitstreams"] == SlotSpan(0, (1, bpb))
    assert huge.row_slice_plan(1, 2).slots["bitstreams"] == SlotSpan(bpb, (1, bpb))
    pt = huge.row_slice_plan(ple_rows - 16, ple_rows)
    assert pt.slots["bitstreams"] == SlotSpan((ple_rows - 16) * bpb, (16, bpb))
    assert "row_offsets" not in pt.slots
    assert _mu(total_rows, 2).col_slice_plan(0, 128).slots["bitstreams"] == StridedSlotSpan(
        0, bpb, 2 * bpb, total_rows, (total_rows, bpb)
    )
    ts = _shard(huge, dim=0, start=ple_rows - 16, length=16)
    assert ts.shape == (16, 128)
    _assert_uniform(ts)

    with FakeTensorMode():
        fa, fb = _mu(shard_rows, dev="cpu"), _mu(shard_rows, dev="cpu")
        assert "row_offsets" not in _QW.cat_plan([fa, fb], dim=0).slots
        assert torch.cat([fa, fb], dim=0).shape == (total_rows, 128)

    vs = make_trellis_2d(4, 128, block_size=128, group_size=64, widths=(64, 80))
    vm = vs.to("meta")
    for fn in (
        partial(huge.align_storage_layout_plan, vm),
        partial(huge.align_storage_layout, vm),
        partial(_QW.cat_plan, [sa, _mu(shard_rows, w=64)], dim=0),
        partial(_QW.cat_plan, [huge, vm], dim=0, cpu_slots=[None, _cs(vs.row_offsets)]),
        partial(_QW.stack_plan, [merged, _mu(total_rows, w=64)], dim=0),
    ):
        _err("exceed int32 range", fn)


# ---------------------------------------------------------------------------
# Dense transcode(torch.Tensor) & transcode(out=...) on ConvRot INT8 / Trellis
# ---------------------------------------------------------------------------


def _strided_i8_3d(slots: int = 3, rows: int = 12, cols: int = 64, *, device: str = "cpu") -> _I8:
    base = _i8_3d(slots=slots, rows=rows, cols=cols, gs=16, dtype=_BF16, device=device)
    q_slab = torch.zeros((slots, rows * cols + 32), dtype=torch.int8, device=device)
    s_slab = torch.zeros((slots, rows + 8), dtype=_FP32, device=device)
    q_slab[:, : rows * cols].copy_(base.qdata.reshape(slots, -1))
    s_slab[:, :rows].copy_(base.scale.reshape(slots, -1))
    q_view = torch.as_strided(q_slab, (slots, rows, cols), (q_slab.stride(0), cols, 1))
    s_view = torch.as_strided(s_slab, (slots, rows, 1), (s_slab.stride(0), 1, 1))
    return _I8.from_storage({"qdata": q_view, "scale": s_view}, {"group_size": 16, "dtype": _BF16})


def _strided_u3d(slots: int = 3, rows: int = 8, *, device: str = "cpu") -> _TR:
    base = _u3d(slots=slots, rows=rows, bpr=2, bs=64, gs=64, bpb=28, dtype=_BF16, device=device)
    row_bytes = int(base.bitstreams.shape[2])
    bpr = int(base.block_scales.shape[2])
    bs_slab = torch.zeros((slots, rows * row_bytes + 64), dtype=torch.uint8, device=device)
    sc_slab = torch.zeros((slots, rows * bpr + 16), dtype=torch.uint8, device=device)
    s_slab = torch.zeros((slots, rows + 8), dtype=_FP32, device=device)
    bs_slab[:, : rows * row_bytes].copy_(base.bitstreams.reshape(slots, -1))
    sc_slab[:, : rows * bpr].copy_(base.block_scales.reshape(slots, -1))
    s_slab[:, :rows].copy_(base.scale.reshape(slots, -1))
    bs_view = torch.as_strided(bs_slab, (slots, rows, row_bytes), (bs_slab.stride(0), row_bytes, 1))
    sc_view = torch.as_strided(sc_slab, (slots, rows, bpr), (sc_slab.stride(0), bpr, 1))
    s_view = torch.as_strided(s_slab, (slots, rows, 1), (s_slab.stride(0), 1, 1))
    return _TR.from_storage(
        {"bitstreams": bs_view, "block_scales": sc_view, "scale": s_view},
        {"block_size": 64, "group_size": 64, "dtype": _BF16},
    )


def test_dense_transcode_cpu_meta_fake_and_compile() -> None:
    u2, v2 = _u2d(rows=12, bpr=2, bs=64, gs=64, bpb=28, dtype=_FP16)
    u3 = _u3d(slots=3, rows=8, bpr=2, bs=64, gs=64, bpb=28, dtype=_BF16)
    v3 = _t3d(slots=3, rows=8, blocks=4, bs=16, gs=16, dtype=_FP32)
    i8_48 = _I8.from_hp(torch.randn(10, 48, dtype=_FP32) * 0.25, group_size=16)
    i8_256 = _I8.from_hp(torch.randn(8, 256, dtype=_FP16) * 0.25, group_size=256)
    weights: tuple[QuantizedWeight, ...] = (
        _i8_2d(),
        i8_48,
        i8_256,
        _i8_3d(),
        _strided_i8_3d(),
        _i8_conv3d(),
        u2,
        v2,
        u3,
        _strided_u3d(),
        v3,
        _empty_i8((0, 64)),
        _empty_i8((0, 8, 64)),
        _empty_u((0,), 2, 28),
        _empty_u((0, 8), 2, 28),
    )
    for w in weights:
        ref = w.dequantize()
        for dev in ("meta", "cpu"):
            act = w.empty_active(torch.Tensor, device=dev)
            assert type(act) is torch.Tensor
            assert act.is_contiguous()
            assert (act.shape, act.dtype, act.device.type) == (w.shape, w.dtype, dev)

        mw = w.to("meta")
        m_out = mw.empty_active(torch.Tensor, device="meta")
        assert mw.transcode(out=m_out) is m_out
        assert mw.transcode(torch.Tensor).device.type == "meta"

        alloc = w.transcode(torch.Tensor)
        assert type(alloc) is torch.Tensor
        assert alloc.is_contiguous()
        torch.testing.assert_close(alloc, ref, rtol=0, atol=0)

        out = w.empty_active(torch.Tensor, device="cpu")
        ptr = out.data_ptr()
        assert w.transcode(out=out) is out
        assert out.data_ptr() == ptr
        torch.testing.assert_close(out, ref, rtol=0, atol=0)

        with FakeTensorMode():
            fw = w.to("cpu")
            fout = fw.empty_active(torch.Tensor, device="cpu")
            assert fw.transcode(out=fout) is fout
            assert fw.transcode(torch.Tensor).shape == w.shape

    c_i8 = _I8.from_hp(torch.randn(16, 64, dtype=_FP32) * 0.25, group_size=16)

    def _compile_fn(weight: ConvRotInt8Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        buf = torch.empty(weight.shape, dtype=weight.dtype, device=weight.device)
        weight.transcode(out=buf)
        return buf, weight.dequantize()

    c_out, c_deq = torch.compile(_compile_fn, fullgraph=True, dynamic=True)(c_i8)
    torch.testing.assert_close(c_out, c_i8.dequantize(), rtol=0, atol=0)
    torch.testing.assert_close(c_deq, c_i8.dequantize(), rtol=0, atol=0)

    # Row-sliced 2-D variable-row Trellis (row_offsets[0] > 0) on CPU.
    v_full = make_trellis_2d(12, 64, block_size=16, group_size=16, widths=(4, 8, 12, 8), seed=711)
    v_slice = _apply_plan(
        v_full,
        v_full.row_slice_plan(3, 9, cpu_slots=_cs(v_full.row_offsets)),
        exact_keys=True,
    )
    assert v_slice.row_offsets is not None
    assert int(v_slice.row_offsets[0].item()) > 0
    torch.testing.assert_close(
        v_slice.transcode(torch.Tensor), v_full.dequantize()[3:9], rtol=0, atol=0
    )


def test_dense_transcode_validation_and_aliasing() -> None:
    i8 = _i8_2d()
    sentinel = torch.full(i8.shape, 7.5, dtype=i8.dtype)
    _err("contiguous", partial(i8.transcode, out=sentinel.t().contiguous().t()))
    bad_shape = torch.full((i8.shape[0] + 1, i8.shape[1]), 7.5, dtype=i8.dtype)
    _err("shape mismatch", partial(i8.transcode, out=bad_shape))
    assert torch.equal(bad_shape, torch.full_like(bad_shape, 7.5))
    bad_dtype = torch.full(i8.shape, 7.5, dtype=_FP32)
    _err("dtype mismatch", partial(i8.transcode, out=bad_dtype))
    assert torch.equal(bad_dtype, torch.full_like(bad_dtype, 7.5))
    meta_out = torch.empty(i8.shape, dtype=i8.dtype, device="meta")
    _err("same device", partial(i8.transcode, out=meta_out))
    _err("negated", partial(i8.transcode, out=torch._neg_view(sentinel)))
    _err(
        "inference-only",
        partial(i8.transcode, out=sentinel.clone().requires_grad_(True)),
        RuntimeError,
    )
    grad_i8 = _I8.from_storage(
        {"qdata": i8.qdata, "scale": i8.scale.clone().requires_grad_(True)},
        {"group_size": i8.group_size, "dtype": i8.dtype},
    )
    _err("inference-only", partial(grad_i8.dequantize), RuntimeError)
    _err("inference-only", partial(grad_i8.transcode, torch.Tensor), RuntimeError)
    _err("inference-only", partial(grad_i8.transcode, out=sentinel.clone()), RuntimeError)
    with forward_ad.dual_level():
        dual_scale = forward_ad.make_dual(i8.scale.clone(), torch.ones_like(i8.scale))
        dual_i8 = _I8.from_storage(
            {"qdata": i8.qdata, "scale": dual_scale},
            {"group_size": i8.group_size, "dtype": i8.dtype},
        )
        _err("inference-only", partial(dual_i8.dequantize), RuntimeError)
        _err("inference-only", partial(dual_i8.transcode, torch.Tensor), RuntimeError)
    _err("transposed", partial(i8.t().transcode, torch.Tensor), NotImplementedError)
    _err(
        "transposed", partial(i8.t().transcode, out=sentinel.t().contiguous()), NotImplementedError
    )
    with torch.inference_mode():
        inf_out = torch.full(i8.shape, 7.5, dtype=i8.dtype)
    _err("inference", partial(i8.transcode, out=inf_out), RuntimeError)
    assert torch.equal(inf_out, torch.full_like(inf_out, 7.5))
    raw_buf = torch.empty((i8.shape[0] * i8.shape[1] * 2,), dtype=torch.uint8)
    q_shared = raw_buf[: i8.shape[0] * i8.shape[1]].view(torch.int8).view(i8.shape)
    out_shared = raw_buf.view(i8.dtype).view(i8.shape)
    alias_w = _I8.from_storage(
        {"qdata": q_shared, "scale": i8.scale},
        {"group_size": i8.group_size, "dtype": i8.dtype},
    )
    _err("alias", partial(alias_w.transcode, out=out_shared))
    _err(
        "alias",
        lambda: torch.compile(lambda wt, buf: wt.transcode(out=buf), fullgraph=True, dynamic=True)(
            alias_w, out_shared
        ),
        (ValueError, RuntimeError),
    )

    # Dynamo tracing of tensors_may_overlap itself must not fail on unwrap_functional.
    def _overlap_disjoint_fn(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return a + b if not tensors_may_overlap(a, b, conservative_under_compile=True) else a - b

    def _overlap_alias_fn(a: torch.Tensor) -> torch.Tensor:
        b = a.view(a.shape)
        return a - b if tensors_may_overlap(a, b, conservative_under_compile=True) else a + b

    x_a = torch.ones((4, 8), dtype=_FP32)
    x_b = torch.full((4, 8), 2.0, dtype=_FP32)
    torch.testing.assert_close(
        torch.compile(_overlap_disjoint_fn, fullgraph=True, dynamic=True)(x_a, x_b),
        x_a + x_b,
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        torch.compile(_overlap_alias_fn, fullgraph=True, dynamic=True)(x_a),
        x_a - x_a,
        rtol=0,
        atol=0,
    )


def test_trellis_int8_transcode_aliasing_and_autograd_guards() -> None:
    rows, cols = 8, 64
    tr = make_trellis_2d(
        rows,
        cols,
        block_size=16,
        group_size=16,
        widths=(4, 8),
        act_per_tensor_scale=torch.tensor(0.5, dtype=_FP32),
        seed=720,
    )
    # Source scale requiring grad fails closed.
    grad_tr = _TR.from_storage(
        {
            "bitstreams": tr.bitstreams,
            "block_scales": tr.block_scales,
            "scale": tr.scale.clone().requires_grad_(True),
            "row_offsets": tr.row_offsets,
            "act_per_tensor_scale": tr.act_per_tensor_scale,
        },
        {"block_size": tr.block_size, "group_size": tr.group_size, "dtype": tr.dtype},
    )
    _err("inference-only", partial(grad_tr.dequantize), RuntimeError)
    _err(
        "inference-only",
        partial(grad_tr.transcode, out=tr.empty_active(_I8, device="cpu")),
        RuntimeError,
    )
    _err("inference-only", partial(grad_tr.transcode, _I8), RuntimeError)
    _err("inference-only", partial(grad_tr.transcode, torch.Tensor), RuntimeError)

    # Negated 2-D/5-D INT8 storage & activation scales fail closed at the storage boundary.
    _err(
        "negated",
        partial(
            _I8,
            torch._neg_view(torch.zeros((rows, cols), dtype=torch.int8)),
            torch.ones((rows, 1), dtype=_FP32),
            16,
            tr.dtype,
        ),
    )
    _err(
        "negated",
        partial(
            _I8,
            torch.zeros((rows, cols), dtype=torch.int8),
            torch._neg_view(torch.ones((rows, 1), dtype=_FP32)),
            16,
            tr.dtype,
        ),
    )
    _err(
        "negated",
        partial(
            _I8,
            torch.zeros((rows, cols), dtype=torch.int8),
            torch.ones((rows, 1), dtype=_FP32),
            16,
            tr.dtype,
            act_per_tensor_scale=torch._neg_view(torch.tensor(1.0)),
        ),
    )
    _err(
        "negated",
        partial(
            _I8,
            torch._neg_view(torch.zeros((4, 3, 3, 3, 64), dtype=torch.int8)),
            torch.ones((4, 1), dtype=_FP32),
            16,
            _FP16,
        ),
    )
    # Even post-construction storage mutation fails closed on dequantize / transcode.
    mut_i8 = _I8(
        torch.zeros((rows, cols), dtype=torch.int8),
        torch.ones((rows, 1), dtype=_FP32),
        16,
        tr.dtype,
        act_per_tensor_scale=torch.tensor(1.0),
    )
    mut_i8.qdata = torch._neg_view(mut_i8.qdata)
    _err("negated", partial(mut_i8.dequantize))
    _err("negated", partial(tr.transcode, out=mut_i8))

    # Target qdata/scale self-overlap, source bitstreams overlap, and partial scale overlap.
    buf = torch.full((rows * cols,), 7, dtype=torch.int8)
    s_in_q = buf[: rows * 4].view(_FP32).view(rows, 1)
    bad_self = _I8(
        buf.view(rows, cols), s_in_q, 16, tr.dtype, act_per_tensor_scale=torch.tensor(1.0)
    )
    _err("alias", partial(tr.transcode, out=bad_self))
    assert torch.equal(buf, torch.full_like(buf, 7))

    bs_buf = torch.zeros((max(int(tr.bitstreams.numel()), rows * 4),), dtype=torch.uint8)
    bs_buf[: tr.bitstreams.numel()].copy_(tr.bitstreams)
    tr_bs = _TR.from_storage(
        {
            "bitstreams": bs_buf[: tr.bitstreams.numel()],
            "block_scales": tr.block_scales,
            "scale": tr.scale,
            "row_offsets": tr.row_offsets,
        },
        {"block_size": tr.block_size, "group_size": tr.group_size, "dtype": tr.dtype},
    )
    q_sent = torch.full((rows, cols), 9, dtype=torch.int8)
    bad_bs_alias = _I8(q_sent, bs_buf[: rows * 4].view(_FP32).view(rows, 1), 16, tr.dtype)
    _err("alias", partial(tr_bs.transcode, out=bad_bs_alias))
    assert torch.equal(q_sent, torch.full_like(q_sent, 9))

    scale_slab = torch.linspace(0.1, 1.0, rows + 2, dtype=_FP32)
    tr_partial = _TR.from_storage(
        {
            "bitstreams": tr.bitstreams,
            "block_scales": tr.block_scales,
            "scale": scale_slab[:rows].view(rows, 1),
            "row_offsets": tr.row_offsets,
        },
        {"block_size": tr.block_size, "group_size": tr.group_size, "dtype": tr.dtype},
    )
    bad_partial = _I8(q_sent, scale_slab[1 : rows + 1].view(rows, 1), 16, tr.dtype)
    _err("alias", partial(tr_partial.transcode, out=bad_partial))
    assert torch.equal(q_sent, torch.full_like(q_sent, 9))


@pytest.mark.gpu
@_gpu
def test_dense_transcode_gpu_parity_kernels_and_cuda_graph() -> None:
    u2, v2 = _u2d(rows=16, bpr=2, bs=64, gs=64, bpb=28, dtype=_BF16, device="cuda", seed=611)
    u3 = _u3d(slots=3, rows=8, bpr=2, bs=64, gs=64, bpb=28, dtype=_FP16, device="cuda", seed=612)
    v3 = _t3d(slots=3, rows=8, blocks=4, bs=16, gs=16, dtype=_FP32, device="cuda")
    i8_48 = _I8.from_hp(torch.randn(12, 48, device="cuda", dtype=_FP16) * 0.25, group_size=16)
    i8_256 = _I8.from_hp(torch.randn(8, 256, device="cuda", dtype=_FP32) * 0.25, group_size=256)
    v_full_gpu = make_trellis_2d(
        16, 64, block_size=16, group_size=16, widths=(4, 8, 12, 8), device="cuda", seed=712
    )
    v_sliced_gpu = _apply_plan(
        v_full_gpu,
        v_full_gpu.row_slice_plan(3, 11, cpu_slots=_cs(v_full_gpu.row_offsets.cpu())),
        exact_keys=True,
    )
    assert v_sliced_gpu.row_offsets is not None
    assert int(v_sliced_gpu.row_offsets[0].item()) > 0
    cases: tuple[QuantizedWeight, ...] = (
        _i8_2d(device="cuda"),
        i8_48,
        i8_256,
        _i8_3d(device="cuda"),
        _strided_i8_3d(device="cuda"),
        _i8_conv3d(device="cuda"),
        u2,
        v2,
        v_sliced_gpu,
        u3,
        _strided_u3d(device="cuda"),
        v3,
    )
    for w in cases:
        cpu_ref = w.to("cpu").dequantize()
        out = w.empty_active(torch.Tensor, device="cuda")
        ptr = out.data_ptr()
        with capture_triton_launches() as launched:
            assert w.transcode(out=out) is out
        assert out.data_ptr() == ptr
        assert any("convrot_int8_dequantize_groups_kernel" in name for name in launched), launched
        torch.testing.assert_close(out.cpu(), cpu_ref, rtol=0, atol=0)
        torch.testing.assert_close(w.transcode(torch.Tensor).cpu(), cpu_ref, rtol=0, atol=0)
        torch.testing.assert_close(w.dequantize().cpu(), cpu_ref, rtol=0, atol=0)
        alt_dtype = _FP32 if w.dtype is not _FP32 else _BF16
        torch.testing.assert_close(
            w.dequantize(alt_dtype).cpu(), w.to("cpu").dequantize(alt_dtype), rtol=0, atol=0
        )

    # Guard-region check: writing into a contiguous slice leaves surrounding rows untouched.
    guard_buf = torch.full((48, 128), -13.5, dtype=u2.dtype, device="cuda")
    u2.transcode(out=guard_buf[16:32])
    assert torch.equal(guard_buf[:16], torch.full((16, 128), -13.5, dtype=u2.dtype, device="cuda"))
    assert torch.equal(guard_buf[32:], torch.full((16, 128), -13.5, dtype=u2.dtype, device="cuda"))
    torch.testing.assert_close(guard_buf[16:32].cpu(), u2.to("cpu").dequantize(), rtol=0, atol=0)

    i8_3d_b = _I8.from_hp(
        torch.randn((3, 16, 64), generator=torch.Generator().manual_seed(703), dtype=_BF16).cuda()
        * 0.25,
        group_size=16,
    )
    i8_c3d_b = _I8.from_quantized(
        torch.randint(-50, 50, (16, 3, 3, 3, 64), device="cuda", dtype=torch.int8),
        torch.full((16, 1), 0.08, device="cuda", dtype=_FP32),
        group_size=16,
        logical_dtype=_FP16,
        act_per_tensor_scale=torch.tensor(0.25, device="cuda", dtype=_FP32),
    )
    u3_b = _u3d(slots=3, rows=8, bpr=2, bs=64, gs=64, bpb=28, dtype=_FP16, device="cuda", seed=701)
    for w_a, w_b in (
        (
            _i8_2d(device="cuda"),
            _I8.from_hp(torch.randn(32, 64, device="cuda", dtype=_BF16), group_size=16),
        ),
        (_i8_3d(device="cuda"), i8_3d_b),
        (_i8_conv3d(device="cuda"), i8_c3d_b),
        (
            u2,
            make_trellis_2d(
                16,
                128,
                block_size=64,
                group_size=64,
                bytes_per_block=28,
                uniform_2d=True,
                device="cuda",
                seed=699,
            ),
        ),
        (
            v2,
            make_trellis_2d(
                16, 128, block_size=64, group_size=64, widths=(24, 32), device="cuda", seed=700
            ),
        ),
        (u3, u3_b),
        (
            v3,
            make_trellis_3d(
                3,
                8,
                64,
                block_size=16,
                group_size=16,
                widths_per_slot=((8, 8, 8, 8), (12, 4, 8, 8), (12, 8, 8, 8)),
                dtype=_FP32,
                device="cuda",
                seed=702,
            ),
        ),
    ):
        staged = w_a.clone()
        out = staged.empty_active(torch.Tensor, device="cuda")
        staged.transcode(out=out)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            staged.transcode(out=out)
        staged.copy_(w_b)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(out.cpu(), w_b.to("cpu").dequantize(), rtol=0, atol=0)


def _measure_transcode_scratch(weight: QuantizedWeight) -> tuple[int, torch.Tensor]:
    out = weight.empty_active(torch.Tensor, device="cuda")
    weight.transcode(out=out)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    weight.transcode(out=out)
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - before, out


@pytest.mark.gpu
@_gpu
def test_dense_transcode_gpu_bounded_vram() -> None:
    large_i8 = _I8.from_storage(
        {
            "qdata": torch.randint(-100, 100, (32, 1024, 4096), dtype=torch.int8, device="cuda"),
            "scale": torch.full((32, 1024, 1), 0.01, dtype=_FP32, device="cuda"),
        },
        {"group_size": 256, "dtype": _BF16},
    )
    i8_scratch, large_out = _measure_transcode_scratch(large_i8)
    assert i8_scratch == 0, f"expected 0 scratch for INT8, got {i8_scratch}"
    del large_i8, large_out
    torch.cuda.empty_cache()

    for tr_shape in ((16384, 4096), (32, 1024, 4096), (2, 8192, 2560)):
        cols, prefix = tr_shape[-1], tr_shape[:-1]
        bpr = cols // 256
        tr_w = _TR.from_storage(
            {
                "bitstreams": torch.randint(
                    0, 256, (*prefix, bpr * 96), dtype=torch.uint8, device="cuda"
                ),
                "block_scales": torch.full((*prefix, bpr), 16, dtype=torch.uint8, device="cuda"),
                "scale": torch.full((*prefix, 1), 0.01, dtype=_FP32, device="cuda"),
            },
            {"block_size": 256, "group_size": 256, "dtype": _BF16},
        )
        tr_scratch, tr_out = _measure_transcode_scratch(tr_w)
        assert tr_scratch <= 20 * 1024 * 1024, (
            f"expected <= 20 MiB scratch for Trellis {tr_shape}, got {tr_scratch}"
        )
        if tr_shape == (2, 8192, 2560):
            # Verify 3-D multi-row chunking parity across the 16 MiB row-chunk boundary (row 6553).
            slot1_ref = _TR.from_storage(
                {
                    "bitstreams": tr_w.bitstreams[1],
                    "block_scales": tr_w.block_scales[1],
                    "scale": tr_w.scale[1],
                },
                {"block_size": 256, "group_size": 256, "dtype": _BF16},
            ).transcode(_I8)
            slot1_dense = slot1_ref.dequantize()
            torch.testing.assert_close(tr_out[1, :4], slot1_dense[:4], rtol=0, atol=0)
            torch.testing.assert_close(tr_out[1, 6550:6558], slot1_dense[6550:6558], rtol=0, atol=0)
            torch.testing.assert_close(tr_out[1, -4:], slot1_dense[-4:], rtol=0, atol=0)
            del slot1_ref, slot1_dense
        del tr_w, tr_out
        torch.cuda.empty_cache()

    # Multi-chunk variable-row 2-D and 3-D Trellis (>16 MiB/slot) parity and bounded scratch.
    vr_rows, vr_cols = 8192, 4096
    vr_bpr = vr_cols // 256
    vr_widths = torch.where(torch.arange(vr_rows, dtype=torch.int32) % 2 == 0, 64, 96).to(
        torch.int32
    )
    vr_roff = torch.zeros((vr_rows + 1,), dtype=torch.int32)
    vr_roff[1:] = vr_widths.cumsum(0)
    vr_total_bytes = int(vr_roff[-1].item()) * vr_bpr
    vr_w = _TR.from_storage(
        {
            "bitstreams": torch.randint(
                0, 256, (vr_total_bytes,), dtype=torch.uint8, device="cuda"
            ),
            "block_scales": torch.full((vr_rows, vr_bpr), 16, dtype=torch.uint8, device="cuda"),
            "scale": torch.full((vr_rows, 1), 0.01, dtype=_FP32, device="cuda"),
            "row_offsets": vr_roff.cuda(),
        },
        {"block_size": 256, "group_size": 256, "dtype": _BF16},
    )
    vr_scratch, vr_out = _measure_transcode_scratch(vr_w)
    assert vr_scratch <= 20 * 1024 * 1024, f"expected <= 20 MiB scratch, got {vr_scratch}"
    vr_i8 = vr_w.transcode(_I8)
    torch.testing.assert_close(vr_out[:8].cpu(), vr_i8.dequantize()[:8].cpu(), rtol=0, atol=0)
    torch.testing.assert_close(
        vr_out[4092:4100].cpu(), vr_i8.dequantize()[4092:4100].cpu(), rtol=0, atol=0
    )
    del vr_w, vr_out, vr_i8
    torch.cuda.empty_cache()

    # Multi-row chunked variable-row 3-D (>16 MiB/slot) parity across row-chunk boundary.
    v3_rows, v3_cols = 6600, 2560
    v3_bpr = v3_cols // 256
    v3_widths = torch.where(torch.arange(v3_rows, dtype=torch.int32) % 2 == 0, 64, 96).to(
        torch.int32
    )
    v3_roff_row = torch.zeros((v3_rows + 1,), dtype=torch.int32)
    v3_roff_row[1:] = v3_widths.cumsum(0)
    slot_bytes = int(v3_roff_row[-1].item()) * v3_bpr
    v3_bs = torch.randint(0, 256, (2 * slot_bytes,), dtype=torch.uint8, device="cuda")
    v3_w = _TR.from_storage(
        {
            "bitstreams": v3_bs,
            "block_scales": torch.full((2, v3_rows, v3_bpr), 16, dtype=torch.uint8, device="cuda"),
            "scale": torch.full((2, v3_rows, 1), 0.01, dtype=_FP32, device="cuda"),
            "row_offsets": torch.stack([v3_roff_row, v3_roff_row], dim=0).cuda(),
            "slot_offsets": torch.tensor([0, slot_bytes], dtype=torch.int64, device="cuda"),
        },
        {"block_size": 256, "group_size": 256, "dtype": _BF16},
    )
    v3_scratch, v3_out = _measure_transcode_scratch(v3_w)
    assert v3_scratch <= 20 * 1024 * 1024, f"expected <= 20 MiB scratch, got {v3_scratch}"
    v3_s1_ref = _TR.from_storage(
        {
            "bitstreams": v3_bs[slot_bytes:],
            "block_scales": v3_w.block_scales[1],
            "scale": v3_w.scale[1],
            "row_offsets": v3_roff_row.cuda(),
        },
        {"block_size": 256, "group_size": 256, "dtype": _BF16},
    ).transcode(_I8)
    v3_s1_dense = v3_s1_ref.dequantize()
    torch.testing.assert_close(v3_out[1, 6550:6558], v3_s1_dense[6550:6558], rtol=0, atol=0)
    torch.testing.assert_close(v3_out[1, -4:], v3_s1_dense[-4:], rtol=0, atol=0)
    del v3_w, v3_out, v3_s1_ref, v3_s1_dense
    torch.cuda.empty_cache()


@pytest.mark.gpu
@_gpu
def test_transcode_gpu_compile_fullgraph_dynamic() -> None:
    def _dense_fn(weight: QuantizedWeight, buf: torch.Tensor) -> None:
        weight.transcode(out=buf)

    i8_ctr = CompileCounterWithBackend("inductor")
    compiled_i8 = torch.compile(_dense_fn, backend=i8_ctr, fullgraph=True, dynamic=True)
    i8_a = _I8.from_hp(torch.randn(16, 64, device="cuda", dtype=_BF16) * 0.25, group_size=16)
    i8_b = _I8.from_hp(torch.randn(24, 64, device="cuda", dtype=_BF16) * 0.25, group_size=16)
    for w in (i8_a, i8_b):
        buf = w.empty_active(torch.Tensor, device="cuda")
        compiled_i8(w, buf)
        torch.testing.assert_close(buf.cpu(), w.to("cpu").dequantize(), rtol=0, atol=0)
    assert i8_ctr.frame_count == 1

    compiled_dense = torch.compile(_dense_fn, fullgraph=True, dynamic=True)
    for w in (_i8_3d(device="cuda"), _i8_conv3d(device="cuda")):
        buf = w.empty_active(torch.Tensor, device="cuda")
        compiled_dense(w, buf)
        torch.testing.assert_close(buf.cpu(), w.to("cpu").dequantize(), rtol=0, atol=0)

    # Dynamic row count must reuse a single compiled frame for uniform & variable-row Trellis.
    u2_a, v2_a = _u2d(rows=16, bpr=2, bs=64, gs=64, bpb=28, dtype=_BF16, device="cuda", seed=730)
    u2_b, v2_b = _u2d(rows=24, bpr=2, bs=64, gs=64, bpb=28, dtype=_BF16, device="cuda", seed=732)
    for pair in ((u2_a, u2_b), (v2_a, v2_b)):
        ctr = CompileCounterWithBackend("inductor")
        fn = torch.compile(_dense_fn, backend=ctr, fullgraph=True, dynamic=True)
        for w in pair:
            buf = w.empty_active(torch.Tensor, device="cuda")
            fn(w, buf)
            torch.testing.assert_close(buf.cpu(), w.to("cpu").dequantize(), rtol=0, atol=0)
        assert ctr.frame_count == 1

    u3 = _u3d(slots=3, rows=8, bpr=2, bs=64, gs=64, bpb=28, dtype=_BF16, device="cuda", seed=731)
    v3 = _t3d(slots=3, rows=8, blocks=4, bs=16, gs=16, dtype=_BF16, device="cuda")
    for w in (u3, v3):
        buf = w.empty_active(torch.Tensor, device="cuda")
        compiled_dense(w, buf)
        torch.testing.assert_close(buf.cpu(), w.to("cpu").dequantize(), rtol=0, atol=0)

    def _int8_fn(weight: ConvRotTrellisTensor, dst: ConvRotInt8Tensor) -> None:
        weight.transcode(out=dst)

    for pair in ((u2_a, u2_b), (v2_a, v2_b)):
        ctr = CompileCounterWithBackend("inductor")
        fn = torch.compile(_int8_fn, backend=ctr, fullgraph=True, dynamic=True)
        for tw in pair:
            dst = tw.empty_active(_I8, device="cuda")
            fn(tw, dst)
            ref = tw.transcode(_I8)
            assert torch.equal(dst.qdata, ref.qdata)
            assert torch.equal(dst.scale, ref.scale)
        assert ctr.frame_count == 1

    # Shared scale & act_per_tensor_scale must survive AOTAutograd functionalization.
    u_act, _ = _u2d(
        rows=16, bpr=2, bs=64, gs=64, bpb=28, act=True, dtype=_BF16, device="cuda", seed=735
    )
    shared_dst = _I8(
        torch.empty(u_act.shape, dtype=torch.int8, device="cuda"),
        u_act.scale,
        u_act.group_size,
        u_act.dtype,
        act_per_tensor_scale=u_act.act_per_tensor_scale,
    )
    compiled_shared = torch.compile(_int8_fn, fullgraph=True, dynamic=True)
    compiled_shared(u_act, shared_dst)
    ref_act = u_act.transcode(_I8)
    assert torch.equal(shared_dst.qdata, ref_act.qdata)
    assert shared_dst.scale is u_act.scale
    assert shared_dst.act_per_tensor_scale is u_act.act_per_tensor_scale
