"""Contract, numerical, storage-plan, GPU, VRAM, and compile tests for MXFP4 and MXFP8."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path

import pytest
import torch
import triton
from _triton_inspection import capture_triton_launches
from torch._dynamo.testing import CompileCounterWithBackend
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.autograd import forward_ad
from torch.nn import functional as F  # noqa: N812

from piper_kernels.weights import (
    ConcatSlotSpan,
    ConvRotInt8Tensor,
    ConvRotTrellisTensor,
    Mxfp4Tensor,
    Mxfp8Tensor,
    QuantizedWeight,
    SliceSpan,
    SlotSpan,
    StoragePlan,
    StridedSlotSpan,
    WeightCapabilities,
    encode_weight_metadata,
    shard_quantized_weight,
)

_BF16, _FP16, _FP32 = torch.bfloat16, torch.float16, torch.float32
_E4M3, _E5M2 = torch.float8_e4m3fn, torch.float8_e5m2
_E8M0 = torch.float8_e8m0fnu
_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")

_E2M1_TABLE = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=_FP32,
)


def _err(
    match: str | None,
    fn: Callable[[], object],
    exc: type[BaseException] | tuple[type[BaseException], ...] = ValueError,
) -> None:
    with pytest.raises(exc, match=match):
        fn()


def _ue8m0_block_scales(
    blocks: torch.Tensor, max_val: float, scale_dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    needed = (blocks.abs().amax(dim=-1) / max_val).clamp_min(math.ldexp(1.0, -126))
    exponents = (torch.ceil(torch.log2(needed)).to(torch.int32) + 127).clamp(1, 250)
    scales = torch.ldexp(torch.ones_like(needed), exponents - 127)
    scale_u8 = exponents.to(torch.uint8).contiguous()
    if scale_dtype is _E8M0:
        return scales, scale_u8.view(_E8M0)
    return scales, scale_u8


def _make_mxfp4(
    shape: tuple[int, ...],
    *,
    dtype: torch.dtype = _BF16,
    scale_dtype: torch.dtype = torch.uint8,
    device: str = "cpu",
    seed: int = 11,
) -> Mxfp4Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    hp = torch.randn(shape, generator=gen, dtype=_FP32) * 0.5
    blocks = hp.reshape(*shape[:-1], shape[-1] // 32, 32)
    scales, encoded_scale = _ue8m0_block_scales(blocks, 6.0, scale_dtype)
    codes = (
        ((blocks / scales.unsqueeze(-1)).unsqueeze(-1) - _E2M1_TABLE)
        .abs()
        .argmin(dim=-1)
        .to(torch.uint8)
        .reshape(*shape[:-1], shape[-1] // 2, 2)
    )
    packed = (codes[..., 0] | (codes[..., 1] << 4)).contiguous()
    return Mxfp4Tensor(packed.to(device), encoded_scale.to(device), dtype)


def _make_mxfp8(
    shape: tuple[int, ...],
    *,
    fp8_dtype: torch.dtype = _E4M3,
    dtype: torch.dtype = _BF16,
    scale_dtype: torch.dtype = torch.uint8,
    device: str = "cpu",
    seed: int = 23,
) -> Mxfp8Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    hp = torch.randn(shape, generator=gen, dtype=_FP32) * 0.5
    max_val = 448.0 if fp8_dtype is _E4M3 else 57344.0
    blocks = hp.reshape(*shape[:-1], shape[-1] // 32, 32)
    scales, encoded_scale = _ue8m0_block_scales(blocks, max_val, scale_dtype)
    qdata = (blocks / scales.unsqueeze(-1)).clamp(-max_val, max_val).to(fp8_dtype).reshape(shape)
    return Mxfp8Tensor(qdata.contiguous().to(device), encoded_scale.to(device), dtype)


def _strided_3d(weight: Mxfp4Tensor | Mxfp8Tensor) -> Mxfp4Tensor | Mxfp8Tensor:
    """Wrap a 3-D MXFP weight into an outer-strided interleaved slab view."""
    slots = int(weight.shape[0])
    q_flat = weight.qdata.reshape(slots, -1)
    s_flat = weight.scale.reshape(slots, -1)
    q_pad, s_pad = 64, 16
    q_slab = torch.empty(
        (slots, q_flat.shape[1] + q_pad), dtype=weight.qdata.dtype, device=weight.device
    )
    s_slab = torch.empty(
        (slots, s_flat.shape[1] + s_pad), dtype=weight.scale.dtype, device=weight.device
    )
    q_slab[:, : q_flat.shape[1]].copy_(q_flat)
    s_slab[:, : s_flat.shape[1]].copy_(s_flat)
    q_view = torch.as_strided(
        q_slab,
        tuple(weight.qdata.shape),
        (q_slab.stride(0), int(weight.qdata.shape[2]), 1),
    )
    s_view = torch.as_strided(
        s_slab,
        tuple(weight.scale.shape),
        (s_slab.stride(0), int(weight.scale.shape[2]), 1),
    )
    return type(weight).from_storage({"qdata": q_view, "scale": s_view}, {"dtype": weight.dtype})


def _apply_span(src: torch.Tensor, span: SliceSpan) -> torch.Tensor:
    if span is None:
        return src.clone()
    flat = src.reshape(-1)
    if isinstance(span, SlotSpan):
        end = span.offset + math.prod(span.shape)
        return flat[span.offset : end].clone().reshape(span.shape)
    assert isinstance(span, StridedSlotSpan)
    parts = [
        flat[span.offset + i * span.stride : span.offset + i * span.stride + span.chunk]
        for i in range(span.num_chunks)
    ]
    return torch.cat(parts, dim=0).reshape(span.shape) if parts else flat[:0].reshape(span.shape)


def _apply_plan[W: (Mxfp4Tensor, Mxfp8Tensor)](sources: W | Sequence[W], plan: StoragePlan) -> W:
    src_list = [sources] if isinstance(sources, QuantizedWeight) else list(sources)
    cls = type(src_list[0])
    exported = [w.as_storage()[0] for w in src_list]
    tensors: dict[str, torch.Tensor] = {}
    for name, spec in plan.slots.items():
        if isinstance(spec, torch.Tensor):
            tensors[name] = spec.clone()
        elif isinstance(spec, ConcatSlotSpan):
            parts = [_apply_span(exported[idx][name], sub) for idx, sub in spec.parts]
            tensors[name] = torch.cat(parts, dim=0).reshape(spec.shape)
        else:
            tensors[name] = _apply_span(exported[0][name], spec)
    return cls.from_storage(tensors, dict(plan.metadata))


# ---------------------------------------------------------------------------
# Exact OCP decoding & finiteness contracts (CPU)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scale_dtype", [torch.uint8, _E8M0])
@pytest.mark.parametrize("out_dtype", [_BF16, _FP16, _FP32])
def test_mxfp4_exact_e2m1_ue8m0_and_dtypes_cpu(
    scale_dtype: torch.dtype, out_dtype: torch.dtype
) -> None:
    codes = torch.arange(32, dtype=torch.uint8) % 16
    packed = (codes[0::2] | (codes[1::2] << 4)).unsqueeze(0).repeat(4, 1)
    exponents = torch.tensor([[0], [1], [127], [130]], dtype=torch.uint8)
    scale = exponents.view(_E8M0) if scale_dtype is _E8M0 else exponents
    w = Mxfp4Tensor(packed, scale, dtype=out_dtype)

    expected_f32 = _E2M1_TABLE[codes.long()] * torch.tensor(
        [math.ldexp(1.0, e - 127) for e in (0, 1, 127, 130)], dtype=_FP32
    ).unsqueeze(-1)
    expected = expected_f32.to(out_dtype)

    deq = w.dequantize()
    torch.testing.assert_close(deq, expected, rtol=0, atol=0)
    if out_dtype is _FP32:
        assert torch.equal(deq.view(torch.int32), expected.view(torch.int32))
    torch.testing.assert_close(w.transcode(torch.Tensor), expected, rtol=0, atol=0)
    buf = w.empty_active(torch.Tensor, device="cpu")
    assert w.transcode(out=buf) is buf
    torch.testing.assert_close(buf, expected, rtol=0, atol=0)
    torch.testing.assert_close(w.t().dequantize(_FP32), expected_f32.t(), rtol=0, atol=0)


@pytest.mark.parametrize("fp8_dtype", [_E4M3, _E5M2])
@pytest.mark.parametrize("scale_dtype", [torch.uint8, _E8M0])
@pytest.mark.parametrize("out_dtype", [_BF16, _FP16, _FP32])
def test_mxfp8_exact_decoding_and_dtypes_cpu(
    fp8_dtype: torch.dtype, scale_dtype: torch.dtype, out_dtype: torch.dtype
) -> None:
    w = _make_mxfp8((6, 96), fp8_dtype=fp8_dtype, dtype=out_dtype, scale_dtype=scale_dtype, seed=31)
    s_u8 = w.scale.view(torch.uint8) if scale_dtype is _E8M0 else w.scale
    expected_f32 = (
        w.qdata.float().reshape(6, 3, 32)
        * torch.ldexp(torch.ones((6, 3)), s_u8.to(torch.int32) - 127).unsqueeze(-1)
    ).reshape(6, 96)
    expected = expected_f32.to(out_dtype)

    torch.testing.assert_close(w.dequantize(), expected, rtol=0, atol=0)
    torch.testing.assert_close(w.transcode(torch.Tensor), expected, rtol=0, atol=0)
    buf = w.empty_active(torch.Tensor, device="cpu")
    assert w.transcode(out=buf) is buf
    torch.testing.assert_close(buf, expected, rtol=0, atol=0)
    torch.testing.assert_close(w.t().dequantize(_FP32), expected_f32.t(), rtol=0, atol=0)


def test_mxfp_finiteness_validation_cpu() -> None:
    packed = torch.zeros((4, 16), dtype=torch.uint8)
    valid_scale = torch.full((4, 1), 127, dtype=torch.uint8)
    nan_scale = valid_scale.clone()
    nan_scale[2, 0] = 0xFF

    for s_dt in (torch.uint8, _E8M0):
        sc_nan = nan_scale.view(_E8M0) if s_dt is _E8M0 else nan_scale
        _err("UE8M0 NaN", Mxfp4Tensor(packed, sc_nan).dequantize)
        _err("UE8M0 NaN", Mxfp8Tensor(torch.zeros((4, 32), dtype=_E4M3), sc_nan).dequantize)
        # Zero-sync transcode materializes IEEE-754 NaN without raising.
        out4 = Mxfp4Tensor(packed, sc_nan).transcode(torch.Tensor)
        assert torch.isnan(out4[2]).all()
        assert torch.isfinite(out4[0]).all()

    # MXFP4 overflow into BF16/FP32 and FP16 edge.
    max_nibbles = torch.full((2, 16), 0x77, dtype=torch.uint8)
    _err(
        "non-finite",
        Mxfp4Tensor(max_nibbles, torch.full((2, 1), 254, dtype=torch.uint8)).dequantize,
    )
    fp16_edge = Mxfp4Tensor(max_nibbles, torch.full((2, 1), 142, dtype=torch.uint8))
    assert torch.isfinite(fp16_edge.dequantize(_BF16)).all()
    assert torch.isfinite(fp16_edge.dequantize(_FP32)).all()
    _err("non-finite", partial(fp16_edge.dequantize, _FP16))

    # MXFP8 NaN and Inf payloads fail closed on dequantize even at exp=0.
    w_nan = torch.zeros((2, 32), dtype=_E4M3)
    w_nan[1, 3] = float("nan")
    w_inf = torch.zeros((2, 32), dtype=_E5M2)
    w_inf[0, 5] = float("inf")
    for bad_q in (w_nan, w_inf):
        for exp_val in (0, 127):
            w_bad = Mxfp8Tensor(bad_q, torch.full((2, 1), exp_val, dtype=torch.uint8))
            _err("non-finite", w_bad.dequantize)


# ---------------------------------------------------------------------------
# Storage boundary, views, validation, sharding, and zero-I/O StoragePlans
# ---------------------------------------------------------------------------


def test_mxfp_storage_boundary_and_empty_shapes() -> None:
    w4_2 = _make_mxfp4((8, 96), dtype=_BF16, seed=41)
    w4_3 = _make_mxfp4((3, 8, 96), dtype=_BF16, scale_dtype=_E8M0, seed=42)
    w8_2 = _make_mxfp8((8, 96), fp8_dtype=_E4M3, dtype=_BF16, seed=43)
    w8_3 = _make_mxfp8((3, 8, 96), fp8_dtype=_E5M2, dtype=_FP16, scale_dtype=_E8M0, seed=44)

    for w in (w4_2, w4_3, w8_2, w8_3, _strided_3d(w4_3), _strided_3d(w8_3)):
        tensors, meta = w.as_storage()
        rt = type(w).from_storage(tensors, meta)
        assert rt.qdata.data_ptr() == w.qdata.data_ptr()
        assert rt.scale.data_ptr() == w.scale.data_ptr()
        assert (rt.shape, rt.dtype) == (w.shape, w.dtype)
        torch.testing.assert_close(rt.dequantize(), w.dequantize(), rtol=0, atol=0)
        w.validate_cpu_slots({})
        _err("unexpected CPU slots", partial(w.validate_cpu_slots, {"extra": torch.zeros(1)}))

        mw = w.to("meta")
        assert (mw.shape, mw.dtype, mw.device.type) == (w.shape, w.dtype, "meta")
        m_act = mw.empty_active(torch.Tensor, device="meta")
        assert (m_act.shape, m_act.dtype, m_act.device.type) == (w.shape, w.dtype, "meta")
        assert mw.transcode(out=m_act) is m_act
        assert mw.transcode(torch.Tensor).shape == w.shape
        assert mw.dequantize(_FP32).dtype is _FP32

        expected_caps = WeightCapabilities(direct_execution=False, column_sharding=(w.ndim == 2))
        assert w.capabilities == expected_caps
        assert mw.capabilities == expected_caps

    for shape in ((0, 32), (4, 0), (0, 4, 32), (2, 0, 32), (2, 4, 0)):
        e4 = Mxfp4Tensor(
            torch.empty((*shape[:-1], shape[-1] // 2), dtype=torch.uint8),
            torch.empty((*shape[:-1], shape[-1] // 32), dtype=torch.uint8),
        )
        e8 = Mxfp8Tensor(
            torch.empty(shape, dtype=_E4M3),
            torch.empty((*shape[:-1], shape[-1] // 32), dtype=torch.uint8),
        )
        for ew in (e4, e8):
            assert ew.shape == shape
            assert ew.dequantize().shape == shape
            assert ew.transcode(torch.Tensor).shape == shape

    q4_nc = w4_2.qdata.t().contiguous().t()
    assert not q4_nc.is_contiguous()
    w4_canon = Mxfp4Tensor.from_quantized(q4_nc, w4_2.scale, logical_dtype=_FP16)
    assert w4_canon.qdata.is_contiguous()
    assert w4_canon.dtype is _FP16
    s3 = _strided_3d(w4_3)
    s3_fq = Mxfp4Tensor.from_quantized(s3.qdata, s3.scale, logical_dtype=s3.dtype)
    assert s3_fq.qdata.data_ptr() == s3.qdata.data_ptr()


def test_mxfp_views_unsupported_ops_and_validation() -> None:
    w4_2 = _make_mxfp4((8, 96), dtype=_BF16, seed=41)
    w4_3 = _make_mxfp4((3, 8, 96), dtype=_BF16, scale_dtype=_E8M0, seed=42)
    w8_2 = _make_mxfp8((8, 96), fp8_dtype=_E4M3, dtype=_BF16, seed=43)

    for w in (w4_2, w8_2):
        assert w.t().capabilities == WeightCapabilities(direct_execution=False)
        assert w.to(_FP16).dtype is _FP16
        assert w.to(_FP16).qdata.data_ptr() == w.qdata.data_ptr()
        assert w.to(copy=True).qdata.data_ptr() != w.qdata.data_ptr()
        assert w.clone().qdata.data_ptr() != w.qdata.data_ptr()
        dst = type(w)(torch.zeros_like(w.qdata), torch.full_like(w.scale, 127), w.dtype)
        dst.copy_(w)
        torch.testing.assert_close(dst.dequantize(), w.dequantize(), rtol=0, atol=0)
        u0 = w.unsqueeze(0)
        assert u0.shape == (1, *w.shape)
        torch.testing.assert_close(u0.dequantize(), w.dequantize().unsqueeze(0), rtol=0, atol=0)

        x = torch.randn(2, w.shape[1], dtype=w.dtype)
        _err(None, partial(F.linear, x, w), NotImplementedError)
        _err(None, partial(F.embedding, torch.tensor([0, 1]), w), NotImplementedError)
        _err(None, partial(w.add_, torch.zeros(w.shape, dtype=w.dtype)), NotImplementedError)
        _err(None, partial(w.t().transcode, torch.Tensor), NotImplementedError)

        with FakeTensorMode():
            fw = type(w)(
                torch.empty(w.qdata.shape, dtype=w.qdata.dtype),
                torch.empty(w.scale.shape, dtype=w.scale.dtype),
                w.dtype,
            )
            fout = fw.empty_active(torch.Tensor, device="cpu")
            assert fw.transcode(out=fout) is fout
            assert fw.transcode(torch.Tensor).shape == w.shape
            assert fw.dequantize(_FP32).dtype is _FP32

    q4_nc = w4_2.qdata.t().contiguous().t()
    q8_nc = w8_2.qdata.t().contiguous().t()
    bad_cases: tuple[tuple[str, Callable[[], object], type[BaseException]], ...] = (
        (
            "uint8",
            partial(
                Mxfp4Tensor,
                torch.zeros((4, 16), dtype=torch.int8),
                torch.zeros((4, 1), dtype=torch.uint8),
            ),
            ValueError,
        ),
        (
            "float8_e4m3fn",
            partial(
                Mxfp8Tensor,
                torch.zeros((4, 32), dtype=torch.uint8),
                torch.zeros((4, 1), dtype=torch.uint8),
            ),
            ValueError,
        ),
        (
            "uint8 or float8_e8m0fnu",
            partial(
                Mxfp4Tensor,
                torch.zeros((4, 16), dtype=torch.uint8),
                torch.ones((4, 1), dtype=_FP32),
            ),
            ValueError,
        ),
        (
            "2-D or 3-D",
            partial(
                Mxfp4Tensor,
                torch.zeros((16,), dtype=torch.uint8),
                torch.zeros((1,), dtype=torch.uint8),
            ),
            ValueError,
        ),
        (
            "incompatible",
            partial(
                Mxfp4Tensor,
                torch.zeros((4, 15), dtype=torch.uint8),
                torch.zeros((4, 1), dtype=torch.uint8),
            ),
            ValueError,
        ),
        (
            "incompatible",
            partial(
                Mxfp8Tensor,
                torch.zeros((4, 30), dtype=_E4M3),
                torch.zeros((4, 1), dtype=torch.uint8),
            ),
            ValueError,
        ),
        ("contiguous", partial(Mxfp4Tensor, q4_nc, w4_2.scale), ValueError),
        ("negated", partial(Mxfp4Tensor, torch._neg_view(w4_2.qdata), w4_2.scale), ValueError),
        ("negated", partial(Mxfp8Tensor, w8_2.qdata, torch._neg_view(w8_2.scale)), ValueError),
        # from_quantized validates before canonicalizing (non-contig neg, sparse, non-tensor).
        (
            "negated",
            partial(Mxfp4Tensor.from_quantized, torch._neg_view(q4_nc), w4_2.scale),
            ValueError,
        ),
        (
            "negated",
            partial(Mxfp8Tensor.from_quantized, torch._neg_view(q8_nc), w8_2.scale),
            ValueError,
        ),
        (
            "strided layout",
            partial(Mxfp4Tensor.from_quantized, w4_2.qdata.to_sparse(), w4_2.scale),
            ValueError,
        ),
        ("torch.Tensor", partial(Mxfp4Tensor, "not_a_tensor", w4_2.scale), TypeError),  # type: ignore[arg-type]
        ("torch.Tensor", partial(Mxfp8Tensor.from_quantized, w8_2.qdata, "bad"), TypeError),  # type: ignore[arg-type]
        ("logical dtype", partial(Mxfp4Tensor, w4_2.qdata, w4_2.scale, torch.int32), ValueError),
        ("2-D", partial(Mxfp4Tensor, w4_3.qdata, w4_3.scale, _BF16, True), NotImplementedError),
        ("share a device", partial(Mxfp4Tensor, w4_2.qdata, w4_2.scale.to("meta")), ValueError),
        ("not a registered", partial(encode_weight_metadata, w4_2), ValueError),
        ("not a registered", partial(encode_weight_metadata, w8_2), ValueError),
    )
    for match, fn, exc in bad_cases:
        _err(match, fn, exc)

    sent = torch.full(w4_2.shape, 3.0, dtype=w4_2.dtype)
    _err(
        "inference-only",
        partial(w4_2.transcode, out=sent.clone().requires_grad_(True)),
        RuntimeError,
    )
    with forward_ad.dual_level():
        dual_out = forward_ad.make_dual(sent.clone(), torch.ones_like(sent))
        _err("inference-only", partial(w4_2.transcode, out=dual_out), RuntimeError)
    # Aliasing detection across qdata, scale, and Mxfp8Tensor (including dtype-reinterpreted views).
    raw = torch.empty((w4_2.shape[0] * w4_2.shape[1] * 2,), dtype=torch.uint8)
    q_al = raw[: w4_2.qdata.numel()].view(w4_2.qdata.shape)
    s_al = raw[: w4_2.scale.numel()].view(w4_2.scale.shape)
    q8_al = raw[: w8_2.qdata.numel()].view(_E4M3).view(w8_2.qdata.shape)
    out_al = raw.view(w4_2.dtype).view(w4_2.shape)
    _err("alias", partial(Mxfp4Tensor(q_al, w4_2.scale, w4_2.dtype).transcode, out=out_al))
    _err("alias", partial(Mxfp4Tensor(w4_2.qdata, s_al, w4_2.dtype).transcode, out=out_al))
    _err("alias", partial(Mxfp8Tensor(q8_al, w8_2.scale, w8_2.dtype).transcode, out=out_al))

    w4_3_u8 = _make_mxfp4((2, 8, 96), dtype=_BF16).to("meta")
    assert w4_2.align_storage_layout(w4_3_u8) is w4_2
    assert w4_2.to("meta").align_storage_layout_plan(w4_3_u8) is None
    _err("storage dtype", partial(w4_2.align_storage_layout, w4_3.to("meta")))
    _err(
        "storage dtype",
        partial(w8_2.align_storage_layout, _make_mxfp8((8, 96), fp8_dtype=_E5M2, dtype=_BF16)),
    )
    _err("matching weight format", partial(w4_2.align_storage_layout, w8_2.to("meta")))


def test_mxfp_slice_plans_and_sharding() -> None:
    for make_fn in (_make_mxfp4, _make_mxfp8):
        w_a = make_fn((10, 96), dtype=_BF16, seed=51)
        ref_a = w_a.dequantize()

        for start, end in ((0, 10), (0, 4), (3, 9), (5, 5)):
            sliced = _apply_plan(w_a, w_a.to("meta").row_slice_plan(start, end))
            torch.testing.assert_close(sliced.dequantize(), ref_a[start:end], rtol=0, atol=0)
            if end > start:
                sh = shard_quantized_weight(w_a, dim=0, start=start, length=end - start)
                torch.testing.assert_close(sh.dequantize(), ref_a[start:end], rtol=0, atol=0)
        _err("0 <= start <= end", partial(w_a.row_slice_plan, -1, 4))
        _err("0 <= start <= end", partial(w_a.row_slice_plan, 4, 11))

        for start, end in ((0, 96), (0, 32), (32, 96), (32, 64), (32, 32)):
            csliced = _apply_plan(w_a, w_a.to("meta").col_slice_plan(start, end))
            torch.testing.assert_close(csliced.dequantize(), ref_a[:, start:end], rtol=0, atol=0)
            if end > start:
                sh = shard_quantized_weight(w_a, dim=1, start=start, length=end - start)
                torch.testing.assert_close(sh.dequantize(), ref_a[:, start:end], rtol=0, atol=0)
        _err("align to 32", partial(w_a.col_slice_plan, 16, 64))
        _err("align to 32", partial(w_a.col_slice_plan, 0, 48))
        _err("block size 32", partial(shard_quantized_weight, w_a, dim=1, start=16, length=32))


def test_mxfp_cat_stack_and_slot_plans() -> None:
    for cls, make_fn in ((Mxfp4Tensor, _make_mxfp4), (Mxfp8Tensor, _make_mxfp8)):
        w_a = make_fn((10, 96), dtype=_BF16, seed=51)
        w_b = make_fn((6, 96), dtype=_BF16, seed=52)
        w_c = make_fn((10, 96), dtype=_BF16, seed=53)
        ref_a, ref_b, ref_c = w_a.dequantize(), w_b.dequantize(), w_c.dequantize()

        cat_eager = torch.cat([w_a, w_b], dim=0)
        cat_plan = _apply_plan(
            [w_a, w_b], QuantizedWeight.cat_plan([w_a.to("meta"), w_b.to("meta")])
        )
        expected_cat = torch.cat([ref_a, ref_b], dim=0)
        torch.testing.assert_close(cat_eager.dequantize(), expected_cat, rtol=0, atol=0)
        torch.testing.assert_close(cat_plan.dequantize(), expected_cat, rtol=0, atol=0)
        assert torch.equal(cat_eager.qdata, cat_plan.qdata)
        assert torch.equal(cat_eager.scale, cat_plan.scale)

        cat_one = _apply_plan([w_a], cls.cat_plan([w_a.to("meta")]))
        torch.testing.assert_close(cat_one.dequantize(), ref_a, rtol=0, atol=0)
        stack_one = _apply_plan([w_a], QuantizedWeight.stack_plan([w_a.to("meta")]))
        assert stack_one.shape == (1, *w_a.shape)
        torch.testing.assert_close(stack_one.dequantize(), ref_a.unsqueeze(0), rtol=0, atol=0)

        st_eager = torch.stack([w_a, w_c], dim=0)
        st_plan = _apply_plan([w_a, w_c], cls.stack_plan([w_a.to("meta"), w_c.to("meta")]))
        expected_st = torch.stack([ref_a, ref_c], dim=0)
        torch.testing.assert_close(st_eager.dequantize(), expected_st, rtol=0, atol=0)
        torch.testing.assert_close(st_plan.dequantize(), expected_st, rtol=0, atol=0)

        cat3_eager = torch.cat([st_eager, stack_one], dim=0)
        cat3_plan = _apply_plan(
            [st_plan, stack_one],
            QuantizedWeight.cat_plan([st_plan.to("meta"), stack_one.to("meta")]),
        )
        expected_cat3 = torch.cat([expected_st, ref_a.unsqueeze(0)], dim=0)
        torch.testing.assert_close(cat3_eager.dequantize(), expected_cat3, rtol=0, atol=0)
        torch.testing.assert_close(cat3_plan.dequantize(), expected_cat3, rtol=0, atol=0)

        slot_plans = cat3_plan.to("meta").slot_slice_plans()
        assert len(slot_plans) == 3
        for idx, sp in enumerate(slot_plans):
            torch.testing.assert_close(
                _apply_plan(cat3_plan, sp).dequantize(), expected_cat3[idx], rtol=0, atol=0
            )
        sub_plans = cat3_plan.to("meta").slot_slice_plans([2, 0])
        torch.testing.assert_close(
            _apply_plan(cat3_plan, sub_plans[0]).dequantize(), expected_cat3[2], rtol=0, atol=0
        )
        _err("contiguous 3-D storage", _strided_3d(cat3_plan).slot_slice_plans)

    w4_u8 = _make_mxfp4((4, 64), scale_dtype=torch.uint8)
    w4_e8 = _make_mxfp4((4, 64), scale_dtype=_E8M0)
    w8_e4 = _make_mxfp8((4, 64), fp8_dtype=_E4M3)
    w8_e5 = _make_mxfp8((4, 64), fp8_dtype=_E5M2)
    for pair in ((w4_u8, w4_e8), (w8_e4, w8_e5)):
        _err("storage dtype", partial(torch.cat, list(pair), dim=0))
        _err("storage dtype", partial(torch.stack, list(pair), dim=0))
        meta_pair = [p.to("meta") for p in pair]
        _err("storage dtype", partial(QuantizedWeight.cat_plan, meta_pair))
        _err("storage dtype", partial(QuantizedWeight.stack_plan, meta_pair))


# ---------------------------------------------------------------------------
# GPU Triton parity, launch verification, CUDA Graph, 0 B scratch, compile
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@_gpu
def test_mxfp_gpu_parity_kernels_finiteness_and_cuda_graph() -> None:
    cases: list[tuple[Mxfp4Tensor | Mxfp8Tensor, str]] = [
        (
            _make_mxfp4((17, 96), dtype=_BF16, scale_dtype=torch.uint8, device="cuda", seed=61),
            "mxfp_dequantize_kernel",
        ),
        (
            _make_mxfp4((9, 320), dtype=_FP16, scale_dtype=_E8M0, device="cuda", seed=62),
            "mxfp_dequantize_kernel",
        ),
        (
            _make_mxfp4((3, 12, 160), dtype=_FP32, scale_dtype=torch.uint8, device="cuda", seed=63),
            "mxfp_dequantize_kernel",
        ),
        (
            _strided_3d(
                _make_mxfp4((3, 12, 160), dtype=_BF16, scale_dtype=_E8M0, device="cuda", seed=64)
            ),
            "mxfp_dequantize_kernel",
        ),
        (
            _make_mxfp8(
                (17, 96),
                fp8_dtype=_E4M3,
                dtype=_BF16,
                scale_dtype=torch.uint8,
                device="cuda",
                seed=65,
            ),
            "mxfp_dequantize_kernel",
        ),
        (
            _make_mxfp8(
                (9, 320), fp8_dtype=_E5M2, dtype=_FP16, scale_dtype=_E8M0, device="cuda", seed=66
            ),
            "mxfp_dequantize_kernel",
        ),
        (
            _make_mxfp8(
                (3, 12, 160),
                fp8_dtype=_E4M3,
                dtype=_FP32,
                scale_dtype=_E8M0,
                device="cuda",
                seed=67,
            ),
            "mxfp_dequantize_kernel",
        ),
        (
            _strided_3d(
                _make_mxfp8(
                    (3, 12, 160),
                    fp8_dtype=_E5M2,
                    dtype=_BF16,
                    scale_dtype=torch.uint8,
                    device="cuda",
                    seed=68,
                )
            ),
            "mxfp_dequantize_kernel",
        ),
    ]
    for w, expected_kernel in cases:
        ref = w.to("cpu").dequantize()
        out = w.empty_active(torch.Tensor, device="cuda")
        with capture_triton_launches() as launches:
            assert w.transcode(out=out) is out
        assert expected_kernel in launches, f"expected {expected_kernel}, got {launches}"
        torch.testing.assert_close(out.cpu(), ref, rtol=0, atol=0)
        torch.testing.assert_close(w.dequantize().cpu(), ref, rtol=0, atol=0)
        if w.ndim == 2:
            torch.testing.assert_close(
                w.t().dequantize(_FP32).cpu(), w.to("cpu").t().dequantize(_FP32), rtol=0, atol=0
            )

    # GPU finiteness checks fail closed on dequantize.
    bad_scale = torch.full((4, 1), 127, dtype=torch.uint8, device="cuda")
    bad_scale[1, 0] = 0xFF
    _err(
        "UE8M0 NaN",
        Mxfp4Tensor(torch.zeros((4, 16), dtype=torch.uint8, device="cuda"), bad_scale).dequantize,
    )
    bad_fp8 = torch.zeros((4, 32), dtype=_E5M2, device="cuda")
    bad_fp8[2, 7] = float("inf")
    _err(
        "non-finite",
        Mxfp8Tensor(bad_fp8, torch.full((4, 1), 127, dtype=torch.uint8, device="cuda")).dequantize,
    )

    # CUDA Graph capture & replay proves zero host syncs on transcode(out=...).
    for w_a, w_b in (
        (
            _make_mxfp4((16, 160), device="cuda", seed=71),
            _make_mxfp4((16, 160), device="cuda", seed=72),
        ),
        (
            _make_mxfp8((16, 160), fp8_dtype=_E5M2, device="cuda", seed=73),
            _make_mxfp8((16, 160), fp8_dtype=_E5M2, device="cuda", seed=74),
        ),
    ):
        staged = w_a.clone()
        out_buf = staged.empty_active(torch.Tensor, device="cuda")
        staged.transcode(out=out_buf)  # warmup JIT
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            staged.transcode(out=out_buf)
        staged.copy_(w_b)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(out_buf.cpu(), w_b.to("cpu").dequantize(), rtol=0, atol=0)


@pytest.mark.gpu
@_gpu
def test_mxfp_gpu_zero_scratch_vram() -> None:
    for weight in (
        Mxfp4Tensor(
            torch.randint(0, 256, (16384, 2048), dtype=torch.uint8, device="cuda"),
            torch.full((16384, 128), 127, dtype=torch.uint8, device="cuda"),
            dtype=_BF16,
        ),
        Mxfp4Tensor(
            torch.randint(0, 256, (32, 1024, 2048), dtype=torch.uint8, device="cuda"),
            torch.full((32, 1024, 128), 127, dtype=torch.uint8, device="cuda"),
            dtype=_BF16,
        ),
        Mxfp8Tensor(
            torch.zeros((16384, 4096), dtype=_E4M3, device="cuda"),
            torch.full((16384, 128), 127, dtype=torch.uint8, device="cuda"),
            dtype=_BF16,
        ),
        Mxfp8Tensor(
            torch.zeros((32, 1024, 4096), dtype=_E5M2, device="cuda"),
            torch.full((32, 1024, 128), 127, dtype=torch.uint8, device="cuda"),
            dtype=_BF16,
        ),
    ):
        out = weight.empty_active(torch.Tensor, device="cuda")
        weight.transcode(out=out)  # warmup JIT
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        weight.transcode(out=out)
        torch.cuda.synchronize()
        scratch = torch.cuda.max_memory_allocated() - before
        assert scratch == 0, (
            f"expected 0 scratch for {type(weight).__name__} {weight.shape}, got {scratch}"
        )
        del weight, out
        torch.cuda.empty_cache()


@pytest.mark.gpu
@_gpu
def test_mxfp_gpu_exhaustive_bitexact_and_guard_regions() -> None:
    # Exhaustive 16 E2M1 nibbles (incl. -0.0) + UE8M0 exp in {0 (subnormal), 1, 127, 254}.
    codes = torch.arange(32, dtype=torch.uint8) % 16
    packed = (codes[0::2] | (codes[1::2] << 4)).unsqueeze(0).repeat(4, 1)
    exps = torch.tensor([[0], [1], [127], [254]], dtype=torch.uint8)
    expected4 = _E2M1_TABLE[codes.long()] * torch.tensor(
        [math.ldexp(1.0, e - 127) for e in (0, 1, 127, 254)], dtype=_FP32
    ).unsqueeze(-1)
    w4_gpu = Mxfp4Tensor(packed.cuda(), exps.cuda(), dtype=_FP32)
    out4 = w4_gpu.transcode(torch.Tensor).cpu()
    # Row 3 (exp=254) overflows to +/-inf for |e2m1| >= 2.0; all finite & +/-inf bits match exact.
    assert torch.equal(out4.view(torch.int32), expected4.view(torch.int32))
    # UE8M0 0xFF materializes NaN via zero-sync transcode on GPU.
    nan_s = torch.tensor([[127], [0xFF]], dtype=torch.uint8, device="cuda")
    out_nan = Mxfp4Tensor(packed[:2].cuda(), nan_s, dtype=_FP32).transcode(torch.Tensor).cpu()
    assert torch.isfinite(out_nan[0]).all()
    assert torch.isnan(out_nan[1]).all()

    # Exhaustive all 256 byte values for FP8 E4M3FN and E5M2 across UE8M0 exp in {0, 1, 127, 254}.
    fp8_exps = torch.tensor([[0], [1], [127], [254]], dtype=torch.uint8)
    fp8_scales = torch.tensor(
        [math.ldexp(1.0, e - 127) for e in (0, 1, 127, 254)], dtype=_FP32
    ).unsqueeze(-1)
    for fp8_dt in (_E4M3, _E5M2):
        all_b = torch.arange(256, dtype=torch.uint8).view(fp8_dt).reshape(1, 256).repeat(4, 1)
        sc = fp8_exps.expand(4, 8).contiguous().cuda()
        out8 = Mxfp8Tensor(all_b.cuda(), sc, dtype=_FP32).transcode(torch.Tensor).cpu()
        ref8 = all_b.float() * fp8_scales
        assert torch.equal(torch.isnan(out8), torch.isnan(ref8))
        non_nan = ~torch.isnan(ref8)
        assert torch.equal(out8[non_nan].view(torch.int32), ref8[non_nan].view(torch.int32))

    # Single-block, non-tile-aligned, and multi-tile (tiles_per_row > 1) shapes.
    for shape in ((1, 32), (1, 1, 32), (17, 288), (5, 1280)):
        for w in (
            _make_mxfp4(shape, scale_dtype=_E8M0, device="cuda", seed=93),
            _make_mxfp8(shape, fp8_dtype=_E5M2, scale_dtype=_E8M0, device="cuda", seed=94),
        ):
            torch.testing.assert_close(
                w.dequantize().cpu(), w.to("cpu").dequantize(), rtol=0, atol=0
            )

    # Non-zero storage_offset inputs + untouched guard-region output slices (2-D & 3-D,
    # including odd-element bf16 and fp32 offsets exercising MXFP4 pair_aligned=False).
    pad = 37
    for base in (
        _make_mxfp4((11, 96), device="cuda", seed=91),
        _make_mxfp4((11, 96), dtype=_FP32, device="cuda", seed=99),
        _make_mxfp8((2, 9, 160), fp8_dtype=_E5M2, scale_dtype=_E8M0, device="cuda", seed=92),
    ):
        q_buf = torch.empty(
            (pad + base.qdata.numel() + pad,), dtype=base.qdata.dtype, device="cuda"
        )
        s_buf = torch.empty(
            (pad + base.scale.numel() + pad,), dtype=base.scale.dtype, device="cuda"
        )
        q_buf[pad : pad + base.qdata.numel()].copy_(base.qdata.reshape(-1))
        s_buf[pad : pad + base.scale.numel()].copy_(base.scale.reshape(-1))
        off_w = type(base)(
            q_buf[pad : pad + base.qdata.numel()].view(base.qdata.shape),
            s_buf[pad : pad + base.scale.numel()].view(base.scale.shape),
            base.dtype,
        )
        assert off_w.qdata.storage_offset() == pad
        guard_val = 42.5
        out_guard = torch.full(
            (pad + base.numel() + pad,), guard_val, dtype=base.dtype, device="cuda"
        )
        out_slice = out_guard[pad : pad + base.numel()].view(base.shape)
        off_w.transcode(out=out_slice)
        torch.testing.assert_close(out_slice.cpu(), base.to("cpu").dequantize(), rtol=0, atol=0)
        assert (out_guard[:pad] == guard_val).all()
        assert (out_guard[pad + base.numel() :] == guard_val).all()

    # 3-D slot counts beyond 65,535 (1-D flattened grid).
    for w_big in (
        _make_mxfp4((65_536, 1, 32), device="cuda", seed=103),
        _make_mxfp8((65_536, 1, 32), fp8_dtype=_E5M2, device="cuda", seed=104),
    ):
        deq_big = w_big.dequantize().cpu()
        ref_big = w_big.to("cpu").dequantize()
        torch.testing.assert_close(deq_big, ref_big, rtol=0, atol=0)

    # Wide row exceeding 65,535 tiles (65,536 * 1024 = 67,108,864 cols) stays on 1-D gridDim.x.
    wide_cols = 65_536 * 1024
    q_wide4 = torch.full((1, wide_cols // 2), 0x21, dtype=torch.uint8, device="cuda")
    q_wide4[0, 65_535 * 512] = 0x43  # lo=1.5, hi=2.0 -> scaled by 2.0 -> [3.0, 4.0]
    s_wide4 = torch.full((1, wide_cols // 32), 128, dtype=torch.uint8, device="cuda")
    out_wide4 = Mxfp4Tensor(q_wide4, s_wide4, dtype=_BF16).transcode(torch.Tensor)
    sample_idx = torch.tensor(
        [0, 1, 65_535 * 1024, 65_535 * 1024 + 1, wide_cols - 1], device="cuda"
    )
    torch.testing.assert_close(
        out_wide4[0, sample_idx].cpu(),
        torch.tensor([1.0, 2.0, 3.0, 4.0, 2.0], dtype=_BF16),
        rtol=0,
        atol=0,
    )
    del q_wide4, s_wide4, out_wide4


@pytest.mark.gpu
@_gpu
def test_mxfp_gpu_slab_gap_isolation_and_e8m0_nan() -> None:
    # 0xFF bytes in unused outer-stride padding must neither leak into out nor fail dequantize().
    base = _make_mxfp8((3, 8, 96), fp8_dtype=_E4M3, scale_dtype=_E8M0, device="cuda", seed=95)
    q_stride = base.qdata[0].numel() + 64
    s_stride = base.scale[0].numel() + 16
    q_slab = torch.full((3, q_stride), 0xFF, dtype=torch.uint8, device="cuda").view(_E4M3)
    s_slab = torch.full((3, s_stride), 0xFF, dtype=torch.uint8, device="cuda").view(_E8M0)
    for i in range(3):
        q_slab[i, : base.qdata[0].numel()].copy_(base.qdata[i].reshape(-1))
        s_slab[i, : base.scale[0].numel()].copy_(base.scale[i].reshape(-1))
    strided = Mxfp8Tensor(
        q_slab.as_strided(base.qdata.shape, (q_stride, *base.qdata.stride()[1:])),
        s_slab.as_strided(base.scale.shape, (s_stride, *base.scale.stride()[1:])),
        base.dtype,
    )
    torch.testing.assert_close(
        strided.dequantize().cpu(), base.to("cpu").dequantize(), rtol=0, atol=0
    )

    # 0xFF inside an active float8_e8m0fnu slot must still fail closed on eager GPU dequantize().
    bad_s = base.scale.clone()
    bad_s.view(torch.uint8)[1, 3, 2] = 0xFF
    bad_w = Mxfp8Tensor(base.qdata, bad_s, base.dtype)
    _err("UE8M0 NaN", bad_w.dequantize)


def test_mxfp_multichunk_cpu_canonicalization_and_serialization(tmp_path: Path) -> None:
    # Multi-chunk CPU dequantization (> 4M elements exercises the chunk_rows loop).
    rows = 132_000  # 132_000 * 32 = 4,224,000 > 4 MiB chunk threshold
    q4 = torch.full((rows, 16), 0x21, dtype=torch.uint8)  # lo=0.5, hi=1.0
    s4 = torch.full((rows, 1), 128, dtype=torch.uint8)  # scale=2.0 -> [1.0, 2.0, ...]
    out = Mxfp4Tensor(q4, s4, dtype=_BF16).dequantize()
    assert out.shape == (rows, 32)
    assert (out[:, 0::2] == 1.0).all()
    assert (out[:, 1::2] == 2.0).all()

    # Non-contiguous float8_e4m3fn / float8_e5m2 / float8_e8m0fnu canonicalization.
    for fp8_dt in (_E4M3, _E5M2):
        w8 = _make_mxfp8((8, 64), fp8_dtype=fp8_dt, scale_dtype=_E8M0, seed=96)
        q_nc = w8.qdata.t().contiguous().t()
        s_nc = w8.scale.t().contiguous().t()
        assert not q_nc.is_contiguous()
        assert not s_nc.is_contiguous()
        rebuilt = Mxfp8Tensor.from_quantized(q_nc, s_nc, logical_dtype=w8.dtype)
        assert rebuilt.qdata.is_contiguous()
        assert rebuilt.scale.is_contiguous()
        torch.testing.assert_close(rebuilt.dequantize(), w8.dequantize(), rtol=0, atol=0)

    # torch.save / torch.load(..., weights_only=True) round-trip with safe_globals.
    path = tmp_path / "mxfp.pt"
    saved = {
        "m4": _make_mxfp4((6, 64), scale_dtype=_E8M0, seed=97),
        "m8": _make_mxfp8((6, 64), fp8_dtype=_E5M2, scale_dtype=_E8M0, seed=98),
    }
    torch.save(saved, path)
    with torch.serialization.safe_globals([Mxfp4Tensor, Mxfp8Tensor]):
        loaded = torch.load(path, weights_only=True)
    for key, ref in saved.items():
        assert type(loaded[key]) is type(ref)
        torch.testing.assert_close(loaded[key].dequantize(), ref.dequantize(), rtol=0, atol=0)


@pytest.mark.gpu
@_gpu
def test_mxfp_gpu_compile_fullgraph_dynamic() -> None:
    def _transcode_fn(weight: QuantizedWeight, buf: torch.Tensor) -> None:
        weight.transcode(out=buf)

    def _dequant_fn(weight: QuantizedWeight) -> torch.Tensor:
        return weight.dequantize()

    def _structural_fn(a: QuantizedWeight, b: QuantizedWeight) -> tuple[torch.Tensor, ...]:
        return (
            torch.cat([a, b], dim=0).dequantize(),
            torch.stack([a, b], dim=0).dequantize(),
            a.unsqueeze(0).dequantize(),
        )

    # Vary BOTH dim 0 and dim 1 across calls (with distinct dims to avoid Dynamo duck-shaping).
    pairs: tuple[tuple[QuantizedWeight, QuantizedWeight], ...] = (
        (
            _make_mxfp4((16, 96), scale_dtype=_E8M0, device="cuda", seed=81),
            _make_mxfp4((24, 160), scale_dtype=_E8M0, device="cuda", seed=82),
        ),
        (
            _make_mxfp8((16, 96), fp8_dtype=_E4M3, device="cuda", seed=83),
            _make_mxfp8((24, 160), fp8_dtype=_E4M3, device="cuda", seed=84),
        ),
        (
            _make_mxfp8((16, 96), fp8_dtype=_E5M2, scale_dtype=_E8M0, device="cuda", seed=85),
            _make_mxfp8((24, 160), fp8_dtype=_E5M2, scale_dtype=_E8M0, device="cuda", seed=86),
        ),
        (
            _strided_3d(_make_mxfp4((5, 8, 96), device="cuda", seed=87)),
            _strided_3d(_make_mxfp4((4, 12, 160), device="cuda", seed=88)),
        ),
        (
            _strided_3d(_make_mxfp8((5, 8, 96), fp8_dtype=_E5M2, scale_dtype=_E8M0, device="cuda")),
            _strided_3d(
                _make_mxfp8((4, 12, 160), fp8_dtype=_E5M2, scale_dtype=_E8M0, device="cuda")
            ),
        ),
    )
    try:
        for pair in pairs:
            torch.compiler.reset()
            tc_ctr = CompileCounterWithBackend("inductor")
            tc_fn = torch.compile(_transcode_fn, backend=tc_ctr, fullgraph=True, dynamic=True)
            dq_ctr = CompileCounterWithBackend("inductor")
            dq_fn = torch.compile(_dequant_fn, backend=dq_ctr, fullgraph=True, dynamic=True)
            for w in pair:
                ref = w.to("cpu").dequantize()
                buf = w.empty_active(torch.Tensor, device="cuda")
                tc_fn(w, buf)
                torch.testing.assert_close(buf.cpu(), ref, rtol=0, atol=0)
                torch.testing.assert_close(dq_fn(w).cpu(), ref, rtol=0, atol=0)
            assert tc_ctr.frame_count == 1
            assert dq_ctr.frame_count == 1

        # Transposed dequantize and structural cat/stack/unsqueeze compile cleanly in 1 frame.
        torch.compiler.reset()
        w4_t = _make_mxfp4((16, 96), device="cuda", seed=89).t()
        t_ctr = CompileCounterWithBackend("inductor")
        t_fn = torch.compile(_dequant_fn, backend=t_ctr, fullgraph=True, dynamic=True)
        torch.testing.assert_close(t_fn(w4_t).cpu(), w4_t.to("cpu").dequantize(), rtol=0, atol=0)
        assert t_ctr.frame_count == 1

        torch.compiler.reset()
        a = _make_mxfp4((12, 96), device="cuda", seed=90)
        b = _make_mxfp4((12, 96), device="cuda", seed=91)
        s_ctr = CompileCounterWithBackend("inductor")
        s_fn = torch.compile(_structural_fn, backend=s_ctr, fullgraph=True, dynamic=True)
        cat_d, stk_d, unsq_d = s_fn(a, b)
        torch.testing.assert_close(cat_d.cpu(), torch.cat([a, b], dim=0).to("cpu").dequantize())
        torch.testing.assert_close(stk_d.cpu(), torch.stack([a, b], dim=0).to("cpu").dequantize())
        torch.testing.assert_close(unsq_d.cpu(), a.unsqueeze(0).to("cpu").dequantize())
        assert s_ctr.frame_count == 1
    finally:
        torch.compiler.reset()


@pytest.mark.gpu
@_gpu
def test_dense_transcode_rejects_unsupported_gpu_without_mutating_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    weights: tuple[QuantizedWeight, ...] = (
        _make_mxfp4((8, 64), device="cuda", seed=101),
        _make_mxfp8((8, 64), fp8_dtype=_E4M3, device="cuda", seed=102),
        ConvRotInt8Tensor.from_hp(torch.randn(8, 64, device="cuda", dtype=_BF16), group_size=16),
        ConvRotTrellisTensor.from_quantized(
            torch.zeros((8, 32), dtype=torch.uint8, device="cuda"),
            torch.full((8, 4), 0x80, dtype=torch.uint8, device="cuda"),
            torch.ones((8, 1), dtype=_FP32, device="cuda"),
            block_size=16,
            group_size=16,
            logical_dtype=_BF16,
        ),
    )

    # Excluded GPU architecture (sm90 / gfx1100): fails closed eagerly and under compile.
    if getattr(torch.version, "hip", None) is not None:
        real_props = torch.cuda.get_device_properties(0)

        class _ExcludedHipProps:
            def __getattr__(self, name: str) -> object:
                if name == "gcnArchName":
                    return "gfx1100"
                return getattr(real_props, name)

        fake_props = _ExcludedHipProps()
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _dev=None: fake_props)
    else:
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: (9, 0))
    for w in weights:
        sentinel = torch.full(w.shape, 7.5, dtype=w.dtype, device="cuda")
        _err("supported CUDA/ROCm GPU", partial(w.transcode, out=sentinel))
        assert (sentinel == 7.5).all()
        _err("supported CUDA/ROCm GPU", w.dequantize)

    try:
        torch.compiler.reset()
        compiled_tc = torch.compile(
            lambda weight, buf: weight.transcode(out=buf), fullgraph=True, dynamic=True
        )
        sentinel = torch.full((8, 64), 7.5, dtype=_BF16, device="cuda")
        _err(
            "supported CUDA/ROCm GPU",
            partial(compiled_tc, weights[0], sentinel),
            (ValueError, RuntimeError),
        )
        assert (sentinel == 7.5).all()
    finally:
        torch.compiler.reset()

    monkeypatch.undo()

    # Active Triton driver unavailable on CUDA: fails closed eagerly without mutating out.
    monkeypatch.setattr(triton.runtime, "driver", None)
    for w in weights:
        sentinel = torch.full(w.shape, 3.25, dtype=w.dtype, device="cuda")
        _err("supported Triton accelerator", partial(w.transcode, out=sentinel))
        assert (sentinel == 3.25).all()
        _err("supported Triton accelerator", w.dequantize)
