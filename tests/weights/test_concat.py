"""Native torch.cat(..., dim=0) contracts for Piper quantized weights."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any
from unittest.mock import patch

import pytest
import torch
from _accelerators import convrot_int8_w8a8_available, trellis_encoder_available
from _trellis_fixtures import make_trellis_2d, make_trellis_3d
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.nn import functional as F  # noqa: N812
from torch.testing import assert_close

from piper_kernels.ops import linear as piper_linear
from piper_kernels.ops import moe_ffn, prepare_input
from piper_kernels.weights import (
    ConvRotInt8Tensor,
    ConvRotTrellisTensor,
    QuantizedWeight,
    shard_quantized_weight,
)

type _T = torch.Tensor
type _Q = QuantizedWeight


def _deq(w: _Q) -> _T:
    return w.dequantize(torch.float32)


def _eq(a: _T, b: _T) -> None:
    assert_close(a, b, rtol=0, atol=0)


def _int8_w(
    rows: int = 16,
    feat: int = 128,
    *,
    gs: int = 64,
    dtype: torch.dtype = torch.bfloat16,
    dev: str = "cpu",
    act_scale: _T | None = None,
    scale: float = 1.0,
    seed: int = 101,
) -> ConvRotInt8Tensor:
    src = (
        torch.randn(rows, feat, dtype=dtype, generator=torch.Generator().manual_seed(seed)) * scale
    )
    if dev != "cpu" and act_scale is None:
        return ConvRotInt8Tensor.from_hp(src.to(dev), group_size=gs)
    w = ConvRotInt8Tensor.from_hp(
        src, group_size=gs, act_per_tensor_scale=act_scale if dev == "cpu" else None
    )
    if dev == "cpu":
        return w
    w = w.to(dev)
    if act_scale is None:
        return w
    return ConvRotInt8Tensor.from_quantized(
        w.qdata, w.scale, group_size=gs, logical_dtype=dtype, act_per_tensor_scale=act_scale
    )


def _trellis_w(rows: int = 16, feat: int = 256, **kw: Any) -> ConvRotTrellisTensor:
    base: dict[str, Any] = {
        "block_size": 64,
        "group_size": 64,
        "widths": (16, 20, 24, 32, 40, 48),
        "seed": 119,
    }
    return make_trellis_2d(rows, feat, **{**base, **kw})


def _cat_pair(a: _T, b: _T) -> _T:
    return torch.cat([a, b], dim=0)


def _stack_pair(a: _T, b: _T) -> _T:
    return torch.stack([a, b], dim=0)


def _unsq0(w: _T) -> _T:
    return w.unsqueeze(0)


def _err(match: str, fn: Callable[[], object], exc: type[BaseException] = ValueError) -> None:
    with pytest.raises(exc, match=match):
        fn()


def _assert_compile_unsupported(compiled_fn: Callable[..., object], *args: object) -> None:
    with pytest.raises(
        (NotImplementedError, torch._dynamo.exc.Unsupported), match=r"torch\.compile"
    ) as exc:
        compiled_fn(*args)
    if not isinstance(exc.value, NotImplementedError):
        assert isinstance(exc.value.__cause__, NotImplementedError)


def _assert_owning_meta(result: _Q, sources: Sequence[_Q]) -> None:
    first = sources[0]
    assert (type(result), result.dtype, result.device) == (type(first), first.dtype, first.device)
    assert result.shape == (sum(w.shape[0] for w in sources), first.shape[1])
    names, _ = result.__tensor_flatten__()
    exp = set(first.__tensor_flatten__()[0])
    if any("row_offsets" in w.__tensor_flatten__()[0] for w in sources) or (
        isinstance(result, ConvRotTrellisTensor) and result.row_offsets is not None
    ):
        exp.add("row_offsets")
    assert (set(names), result.as_storage()[1]) == (exp, first.as_storage()[1])
    for name in names:
        out_t = getattr(result, name)
        assert out_t.is_contiguous()
        for src in sources:
            src_t = getattr(src, name)
            if src_t is not None:
                assert out_t.dtype is src_t.dtype
                assert not torch._C._is_alias_of(out_t, src_t)


def _assert_single_empty_and_shard(w: _Q, empty: _Q, *, shard_src: _Q, split: int) -> None:
    ref = _deq(w)
    single = torch.cat([w])
    _assert_owning_meta(single, [w])
    if isinstance(single, ConvRotTrellisTensor):
        assert single.row_offsets is not None
        assert (int(single.row_offsets[0].item()), single.bitstreams.numel()) == (
            0,
            int(single.row_offsets[-1].item()) * (w.shape[1] // single.block_size),
        )
    _eq(_deq(single), ref)
    for name in single.__tensor_flatten__()[0]:
        getattr(single, name).zero_()
    _eq(_deq(w), ref)

    for pair in ([empty, w], [w, empty]):
        merged = torch.cat(pair, dim=0)
        _assert_owning_meta(merged, pair)
        if isinstance(merged, ConvRotTrellisTensor):
            assert merged.row_offsets is not None
            assert int(merged.row_offsets[0].item()) == 0
        _eq(_deq(merged), ref)

    both = torch.cat([empty, empty], dim=0)
    assert both.shape == (0, w.shape[1])
    if isinstance(both, ConvRotTrellisTensor):
        assert both.row_offsets is not None
        assert (both.row_offsets.tolist(), both.bitstreams.numel()) == ([0], 0)
    else:
        _assert_owning_meta(both, [empty, empty])

    s0 = shard_quantized_weight(shard_src, dim=0, start=0, length=split)
    s1 = shard_quantized_weight(shard_src, dim=0, start=split, length=shard_src.shape[0] - split)
    rebuilt = torch.cat((s0, s1), dim=0)
    if isinstance(rebuilt, ConvRotInt8Tensor) and isinstance(shard_src, ConvRotInt8Tensor):
        _eq(rebuilt.qdata, shard_src.qdata)
        _eq(rebuilt.scale, shard_src.scale)
    _eq(_deq(rebuilt), _deq(shard_src))


def _assert_cuda_cat_linear_parity(ws: Sequence[_Q]) -> _Q:
    merged = torch.cat(list(ws), dim=0)
    _assert_owning_meta(merged, ws)
    biases = [torch.randn(w.shape[0], device="cuda", dtype=torch.bfloat16) for w in ws]
    bias_cat = torch.cat(biases, dim=0)
    try:
        torch.compiler.reset()
        c_lin = torch.compile(
            F.linear, fullgraph=True, dynamic=True, options={"triton.cudagraphs": False}
        )
        with torch.no_grad():
            for batch in (1, 17):
                x = torch.randn(batch, ws[0].shape[1], device="cuda", dtype=torch.bfloat16)
                prep = prepare_input(x, ws[0])
                exp = torch.cat(
                    [piper_linear(prep, w, b) for w, b in zip(ws, biases, strict=True)], dim=-1
                )
                eager = F.linear(x, merged, bias_cat)
                assert_close(eager, exp, rtol=1e-2, atol=1e-2)
                _eq(c_lin(x, merged, bias_cat), eager)
    finally:
        torch.compiler.reset()
    return merged


@pytest.mark.parametrize("dim", [0, -2])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_int8_cat_preserves_values_ownership_and_no_dequant(dim: int, dtype: torch.dtype) -> None:
    ws = [_int8_w(r, dtype=dtype, seed=i + 1) for i, r in enumerate((12, 20, 7))]
    exp = torch.cat([_deq(w) for w in ws], dim=0)
    with (
        patch.object(ConvRotInt8Tensor, "dequantize", side_effect=AssertionError("no dequantize")),
        patch.object(ConvRotInt8Tensor, "from_hp", side_effect=AssertionError("no requantize")),
    ):
        merged = torch.cat(ws, dim=dim)
    _assert_owning_meta(merged, ws)
    _eq(_deq(merged), exp)
    _eq(merged.qdata, torch.cat([w.qdata for w in ws], dim=0))
    _eq(merged.scale, torch.cat([w.scale for w in ws], dim=0))


def test_int8_cat_single_empty_shard_act_scale_meta_fake_compile() -> None:
    w = _int8_w(24, seed=11)
    _assert_single_empty_and_shard(w, _int8_w(0, seed=12), shard_src=w, split=10)

    s_a, s_sep, s_diff = torch.tensor(0.25), torch.tensor(0.25), torch.tensor(0.5)
    w0 = _int8_w(8, act_scale=s_a, seed=21)
    w1_sh, w1_al = _int8_w(12, act_scale=s_a, seed=22), _int8_w(12, act_scale=s_a.view(()), seed=22)
    w1_sep, w1_diff, w1_none = (_int8_w(12, act_scale=s, seed=22) for s in (s_sep, s_diff, None))
    for rhs in (w1_sh, w1_al):
        m = torch.cat([w0, rhs], dim=0)
        _assert_owning_meta(m, [w0, rhs])
        assert m.act_per_tensor_scale is not None
        _eq(m.act_per_tensor_scale, s_a)
    for bad in (w1_sep, w1_diff, w1_none):
        _err("act_per_tensor_scale", lambda rhs=bad: torch.cat([w0, rhs], dim=0))

    m0 = w0.to("meta")
    m1 = ConvRotInt8Tensor.from_quantized(
        w1_sh.qdata.to("meta"),
        w1_sh.scale.to("meta"),
        group_size=64,
        logical_dtype=w1_sh.dtype,
        act_per_tensor_scale=m0.act_per_tensor_scale,
    )
    meta_m = torch.cat([m0, m1], dim=0)
    assert (meta_m.device.type, meta_m.shape) == ("meta", (20, 128))
    assert meta_m.act_per_tensor_scale is not None

    with FakeTensorMode():
        fs = torch.empty((), dtype=torch.float32)
        f0, f1 = (
            ConvRotInt8Tensor.from_quantized(
                torch.empty((r, 128), dtype=torch.int8),
                torch.empty((r, 1)),
                group_size=64,
                logical_dtype=torch.bfloat16,
                act_per_tensor_scale=sc,
            )
            for r, sc in ((8, fs), (12, fs.view(())))
        )
        assert torch.cat([f0, f1], dim=0).shape == (20, 128)

    try:
        torch.compiler.reset()
        c_cat = torch.compile(_cat_pair, backend="aot_eager", fullgraph=True)
        _eq(_deq(c_cat(w0, w1_sh)), _deq(torch.cat([w0, w1_sh], dim=0)))
        for bad in (w1_sep, w1_diff):
            with pytest.raises(
                (ValueError, torch._dynamo.exc.TorchRuntimeError), match="act_per_tensor_scale"
            ):
                c_cat(w0, bad)
    finally:
        torch.compiler.reset()


@pytest.mark.parametrize("dim", [0, -2])
@pytest.mark.parametrize(
    ("tail_bytes", "base_offsets"), [((0, 0, 0), (0, 0, 0)), ((16, 28, 12), (0, 12, 36))]
)
def test_trellis_cat_mixed_bitrates_slack_and_nonzero_base(
    dim: int, tail_bytes: tuple[int, int, int], base_offsets: tuple[int, int, int]
) -> None:
    specs = ((10, (16, 20), 31), (14, (24, 32, 40), 32), (6, (48,), 33))
    ws = [
        _trellis_w(r, widths=widths, extra_tail_bytes=tb, base_offset=bo, seed=seed)
        for (r, widths, seed), tb, bo in zip(specs, tail_bytes, base_offsets, strict=True)
    ]
    exp = torch.cat([_deq(w) for w in ws], dim=0)
    with (
        patch.object(ConvRotTrellisTensor, "dequantize", side_effect=AssertionError("no decode")),
        patch.object(ConvRotTrellisTensor, "from_hp", side_effect=AssertionError("no re-encode")),
    ):
        merged = torch.cat(ws, dim=dim)
    _assert_owning_meta(merged, ws)
    assert merged.row_offsets is not None
    assert (int(merged.row_offsets[0].item()), merged.bitstreams.numel()) == (
        0,
        int(merged.row_offsets[-1].item()) * 4,
    )
    _eq(_deq(merged), exp)


def test_trellis_cat_single_empty_roundtrip_meta_fake_compile_and_corrupt() -> None:
    s_a, fq = torch.tensor(0.375), ConvRotTrellisTensor.from_quantized
    w_kw: dict[str, Any] = {
        "widths": (16, 24, 32, 48),
        "extra_tail_bytes": 24,
        "base_offset": 16,
        "seed": 41,
    }
    w = _trellis_w(12, act_per_tensor_scale=s_a, **w_kw)
    _assert_single_empty_and_shard(
        w,
        _trellis_w(0, base_offset=8, act_per_tensor_scale=s_a, seed=42),
        shard_src=_trellis_w(12, **w_kw),
        split=5,
    )
    for bad_s in (torch.tensor(0.375), torch.tensor(0.5), None):
        bad_rhs = _trellis_w(4, act_per_tensor_scale=bad_s, seed=43)
        _err("act_per_tensor_scale", lambda rhs=bad_rhs: torch.cat([w, rhs], dim=0))

    w0, w1 = _trellis_w(8, widths=(16, 24), seed=51), _trellis_w(12, widths=(32, 48), seed=52)
    meta_m = torch.cat([w0.to("meta"), w1.to("meta")], dim=0)
    assert meta_m.row_offsets is not None
    assert (
        meta_m.device.type,
        meta_m.shape,
        meta_m.row_offsets.shape,
        meta_m.bitstreams.shape,
    ) == (
        "meta",
        (20, 256),
        (21,),
        (w0.bitstreams.numel() + w1.bitstreams.numel(),),
    )

    with FakeTensorMode():
        f0, f1 = (
            fq(
                torch.empty((nb,), dtype=torch.uint8),
                torch.empty((r, 4), dtype=torch.uint8),
                torch.empty((r, 1)),
                torch.empty((r + 1,), dtype=torch.int32),
                block_size=64,
                group_size=64,
            )
            for nb, r in ((64, 4), (96, 6))
        )
        fake_m = torch.cat([f0, f1], dim=0)
        assert fake_m.row_offsets is not None
        assert (fake_m.shape, fake_m.row_offsets.shape, fake_m.bitstreams.shape) == (
            (10, 256),
            (11,),
            (160,),
        )

    try:
        torch.compiler.reset()
        _assert_compile_unsupported(
            torch.compile(_cat_pair, backend="aot_eager", fullgraph=True), w0, w1
        )
    finally:
        torch.compiler.reset()

    assert w0.row_offsets is not None
    bad_off = w0.row_offsets.clone()
    bad_off[0] = -4
    trunc = fq(
        w0.bitstreams[:-16].clone(),
        w0.block_scales,
        w0.scale,
        w0.row_offsets,
        block_size=64,
        group_size=64,
    )
    neg = fq(w0.bitstreams, w0.block_scales, w0.scale, bad_off, block_size=64, group_size=64)
    unaligned = fq(
        torch.zeros((4,), dtype=torch.uint8),
        torch.ones((2, 1), dtype=torch.uint8),
        torch.full((2, 1), 0.01),
        torch.tensor([0, 1, 3], dtype=torch.int32),
        block_size=64,
        group_size=64,
    )
    _err("shorter than row_offsets requires", lambda: torch.cat([trunc, w1], dim=0))
    _err("non-negative", lambda: torch.cat([neg, w1], dim=0))
    _err("multiple of 4", lambda: torch.cat([unaligned], dim=0))


def test_2d_and_3d_cat_stack_unsqueeze_error_contracts() -> None:
    i0, i1, t0 = _int8_w(8, seed=61), _int8_w(8, seed=62), _trellis_w(8, 128, seed=63)
    dense = torch.randn(8, 128, dtype=torch.bfloat16)
    conv_i = ConvRotInt8Tensor.from_hp(
        torch.randn(4, 64, 3, 3, 3, dtype=torch.float16),
        group_size=64,
        act_per_tensor_scale=torch.tensor(0.05),
    )
    noncontig = _int8_w(8, seed=65)
    noncontig.qdata = torch.empty((8, 256), dtype=torch.int8)[:, ::2]
    i8_3d, s_act = i0.unsqueeze(0), torch.tensor(0.2)
    i8_st, t_st = (
        _int8_w(8, act_scale=s_act, seed=211),
        _trellis_w(8, 128, act_per_tensor_scale=s_act, seed=212),
    )

    def _bad_cat(
        m: str, seq: Sequence[_T], exc: type[BaseException] = ValueError, **kw: Any
    ) -> None:
        _err(m, lambda: torch.cat(list(seq), **kw), exc)

    for d in (1, -1):
        _bad_cat("dim=0", [i0, i1], NotImplementedError, dim=d)
        _bad_cat("dim=0", [t0, t0], NotImplementedError, dim=d)
    for d in (2, -3):
        _bad_cat("out of range", [i0, i1], IndexError, dim=d)
    _bad_cat("int", [i0, i1], TypeError, dim=True)
    for out_t in (_int8_w(16, seed=64), torch.empty(16, 128, dtype=torch.bfloat16)):
        _bad_cat(r"aten\.cat\.out", [i0, i1], NotImplementedError, dim=0, out=out_t)
    for seq in ([i0.t(), i1], [i0, i1.t()], [t0.t(), t0]):
        _bad_cat("transposed", seq, NotImplementedError, dim=0)
    _bad_cat("2-D or 3-D", [conv_i, conv_i], NotImplementedError, dim=0)
    for seq in ([dense, i0], [i0, dense], [i0, t0], [t0, i0]):
        _bad_cat("cannot concatenate", seq, NotImplementedError, dim=0)
    for msg, pair in (
        ("in_features", [i0, _int8_w(8, 256)]),
        ("logical dtype", [i0, _int8_w(8, dtype=torch.float16)]),
        ("metadata", [i0, _int8_w(8, gs=16)]),
        ("metadata", [t0, _trellis_w(8, 128, block_size=32, widths=(8, 12))]),
        ("contiguous", [noncontig, i1]),
        ("same ndim", [i8_3d, i0]),
        ("per-slot shape", [i8_3d, _int8_w(16).unsqueeze(0)]),
    ):
        _bad_cat(msg, pair, dim=0)

    for d, exc, msg in (
        *((d, NotImplementedError, "dim=0") for d in (1, 2, -2, -1)),
        *((d, IndexError, "out of range") for d in (3, -4)),
    ):
        _err(msg, lambda d=d: i0.unsqueeze(d), exc)
        _err(msg, lambda d=d: torch.stack([i0, i0], dim=d), exc)
        _bad_cat(msg, [i8_3d, i8_3d], exc, dim=d)
    _err("transposed", lambda: i0.t().unsqueeze(0), NotImplementedError)
    _err("2-D", lambda: i8_3d.unsqueeze(0), NotImplementedError)
    _err("2-D", lambda: torch.stack([i8_3d, i8_3d], dim=0), NotImplementedError)
    _err(
        r"aten\.stack\.out",
        lambda: torch.stack([i0, i0], dim=0, out=torch.empty(2, 8, 128, dtype=torch.bfloat16)),
        NotImplementedError,
    )
    for sw in (i8_st, t_st):
        _err("act_per_tensor_scale", lambda w=sw: w.unsqueeze(0))
        _err("act_per_tensor_scale", lambda w=sw: torch.stack([w], dim=0))
    _err("matching shape", lambda: torch.stack([i0, _int8_w(16)], dim=0))


def test_polymorphic_shard_and_cat_base_hooks() -> None:
    """Verify QuantizedWeight base _shard and _concat_rows hooks are polymorphic."""

    class _StubWeight(QuantizedWeight):
        tensor_data_names = ("payload",)
        payload: _T

        def __new__(cls, payload: _T) -> _StubWeight:
            return torch.Tensor._make_wrapper_subclass(
                cls, payload.shape, dtype=payload.dtype, device=payload.device, requires_grad=False
            )

        def __init__(self, payload: _T) -> None:
            self.payload = payload

        def __tensor_flatten__(self) -> tuple[list[str], dict[str, Any]]:
            return ["payload"], {"dtype": self.dtype}

        def _validate_storage_for_export(self) -> None:
            return None

    stub, stub_3d = (
        _StubWeight(torch.zeros((4, 16), dtype=torch.bfloat16)),
        _StubWeight(torch.zeros((2, 4, 16), dtype=torch.bfloat16)),
    )
    for match, fn in (
        ("sharding", lambda: shard_quantized_weight(stub, dim=0, start=0, length=2)),
        ("row concatenation", lambda: torch.cat([stub, stub], dim=0)),
        ("slot stacking", lambda: torch.stack([stub, stub], dim=0)),
        ("slot stacking", lambda: QuantizedWeight.stack_plan([stub, stub], dim=0)),
        ("slot promotion", stub._unsqueeze_slot),
        ("3-D slot concatenation", lambda: torch.cat([stub_3d, stub_3d], dim=0)),
        ("3-D slot concatenation", lambda: QuantizedWeight.cat_plan([stub_3d, stub_3d], dim=0)),
    ):
        _err(match, fn, NotImplementedError)


@pytest.mark.gpu
def test_cuda_int8_cat_linear_compile_and_device_contracts() -> None:
    if not convrot_int8_w8a8_available():
        pytest.skip("requires a supported ConvRot INT8 GPU backend")
    ws = [_int8_w(r, 512, dev="cuda", seed=71 + i) for i, r in enumerate((128, 192, 64))]
    _assert_cuda_cat_linear_parity(ws)
    _err("on cuda", lambda: torch.cat([ws[0], _int8_w(64, 512, dev="cpu")], dim=0))

    s_a, s_b = torch.tensor(0.25, device="cuda"), torch.tensor(0.25, device="cuda")
    ws0 = _int8_w(64, 512, dev="cuda", act_scale=s_a, seed=74)
    ws1_same = _int8_w(64, 512, dev="cuda", act_scale=s_a, seed=75)
    ws1_sep = _int8_w(64, 512, dev="cuda", act_scale=s_b, seed=75)
    assert torch.cat([ws0, ws1_same], dim=0).act_per_tensor_scale is not None
    _err("act_per_tensor_scale", lambda: torch.cat([ws0, ws1_sep], dim=0))


@pytest.mark.gpu
@pytest.mark.parametrize("mode", ["synthetic_mixed", "from_hp_mixed"])
def test_cuda_trellis_cat_linear_and_compile_parity(mode: str) -> None:
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA or ROCm device")
    if mode == "from_hp_mixed" and not trellis_encoder_available():
        pytest.skip("requires an SM80+ NVIDIA GPU for Trellis encoding")
    if mode == "from_hp_mixed":
        torch.manual_seed(81)
        ws = [
            ConvRotTrellisTensor.from_hp(
                torch.randn(r, 512, device="cuda", dtype=torch.bfloat16) * 0.05,
                group_size=64,
                code_bits=cb,
            )
            for r, cb in ((128, 2.5), (192, 4.0), (64, 6.0))
        ]
    else:
        ws = [
            _trellis_w(
                r, 512, widths=w, extra_tail_bytes=tb, base_offset=bo, device="cuda", seed=seed
            )
            for r, w, tb, bo, seed in (
                (128, (16, 20), 16, 8, 82),
                (192, (28, 36), 24, 12, 83),
                (64, (48,), 8, 4, 84),
            )
        ]
    _eq(_deq(_assert_cuda_cat_linear_parity(ws)), torch.cat([_deq(w) for w in ws], dim=0))


@pytest.mark.parametrize("dim", [0, -3])
def test_unsqueeze_2d_to_3d_int8_and_trellis_cpu_meta_fake_and_inference_mode(dim: int) -> None:
    i8 = _int8_w(16, seed=201)
    t_u = make_trellis_2d(
        16, 128, block_size=64, group_size=64, bytes_per_block=28, uniform_2d=True, seed=202
    )
    t_v = _trellis_w(16, 128, widths=(16, 32), base_offset=12, seed=203)
    for weight in (i8, t_u, t_v):
        ref = _deq(weight).unsqueeze(0)
        for inf in (False, True):
            with torch.inference_mode(inf):
                promoted = weight.unsqueeze(dim)
                assert promoted.shape == (1, 16, 128)
                assert torch._C._is_alias_of(promoted, weight)
                _eq(_deq(promoted), ref)
        p_meta = weight.to("meta").unsqueeze(dim)
        assert (p_meta.shape, p_meta.device.type) == ((1, 16, 128), "meta")
        with FakeTensorMode() as mode:
            assert mode.from_tensor(weight).unsqueeze(dim).shape == (1, 16, 128)

    u_t_u, u_t_v = t_u.unsqueeze(dim), t_v.unsqueeze(dim)
    assert {"row_offsets", "slot_offsets"}.isdisjoint(u_t_u.as_storage()[0])
    assert u_t_v.row_offsets is not None
    assert u_t_v.slot_offsets is not None
    assert (int(u_t_v.row_offsets[0, 0].item()), u_t_v.slot_offsets.tolist()) == (0, [0])
    u_t_v.validate_cpu_slots({"row_offsets": u_t_v.row_offsets, "slot_offsets": u_t_v.slot_offsets})


@pytest.mark.parametrize("dim", [0, -3])
def test_stack_and_3d_cat_int8_and_trellis_cpu_meta_and_outer_strided_slabs(dim: int) -> None:
    i_list = [_int8_w(16, seed=220 + k) for k in range(3)]
    stacked_i = torch.stack(i_list, dim=dim)
    assert stacked_i.shape == (3, 16, 128)
    _eq(_deq(stacked_i), torch.stack([_deq(w) for w in i_list], dim=0))
    appended_i = torch.cat([stacked_i, i_list[0].unsqueeze(0)], dim=dim)
    assert appended_i.shape == (4, 16, 128)
    _eq(_deq(appended_i), torch.cat([_deq(stacked_i), _deq(i_list[0]).unsqueeze(0)], dim=0))

    # Outer-strided 1-DMA uniform 3-D Trellis slab must strip stride padding on eager torch.cat.
    u_kw: dict[str, Any] = {
        "block_size": 256,
        "group_size": 64,
        "bytes_per_block": 64,
        "uniform_3d": True,
    }
    u3d_a, u3d_b = (
        make_trellis_3d(2, 8, 256, seed=230, **u_kw),
        make_trellis_3d(2, 8, 256, seed=231, **u_kw),
    )
    st_a, meta_a = u3d_a.as_storage()
    slab = torch.full((2, 576), 0xAB, dtype=torch.uint8)
    slab[:, :512].copy_(st_a["bitstreams"].view(2, -1))
    u3d_str = ConvRotTrellisTensor.from_storage(
        {**st_a, "bitstreams": slab[:, :512].view(2, 8, 64)}, meta_a
    )
    cat_u = torch.cat([u3d_str, u3d_b], dim=dim)
    assert "row_offsets" not in cat_u.as_storage()[0]
    _eq(_deq(cat_u), torch.cat([_deq(u3d_a), _deq(u3d_b)], dim=0))

    sw = ((48, 80), (64, 96), (32, 112))
    routed_v = make_trellis_3d(
        3, 8, 256, block_size=256, group_size=64, widths_per_slot=sw, seed=235
    )
    shared_u = make_trellis_2d(
        8, 256, block_size=256, group_size=64, bytes_per_block=96, uniform_2d=True, seed=236
    )
    shared_v = _trellis_w(8, 256, block_size=256, widths=(48, 64), base_offset=16, seed=237)
    merged_mix = torch.cat([routed_v, shared_u.unsqueeze(0)], dim=dim)
    assert merged_mix.shape == (4, 8, 256)
    assert merged_mix.slot_offsets is not None
    assert merged_mix.row_offsets is not None
    assert bool((merged_mix.slot_offsets % 8 == 0).all())
    merged_mix.validate_cpu_slots(
        {"row_offsets": merged_mix.row_offsets, "slot_offsets": merged_mix.slot_offsets}
    )
    _eq(_deq(merged_mix), torch.cat([_deq(routed_v), _deq(shared_u).unsqueeze(0)], dim=0))

    stacked_mix = torch.stack([shared_u, shared_v], dim=dim)
    assert stacked_mix.shape == (2, 8, 256)
    assert stacked_mix.slot_offsets is not None
    assert bool((stacked_mix.slot_offsets % 8 == 0).all())
    _eq(_deq(stacked_mix), torch.stack([_deq(shared_u), _deq(shared_v)], dim=0))
    assert torch.cat([routed_v.to("meta"), shared_u.to("meta").unsqueeze(0)], dim=dim).shape == (
        4,
        8,
        256,
    )
    assert torch.stack([shared_u.to("meta"), shared_v.to("meta")], dim=dim).shape == (2, 8, 256)


@pytest.mark.gpu
def test_cuda_3d_cat_stack_unsqueeze_moe_ffn_and_compile_parity() -> None:
    if not convrot_int8_w8a8_available():
        pytest.skip("requires a supported ConvRot INT8 GPU backend")
    dev, h, inter, n_r = torch.device("cuda"), 256, 256, 3

    i8_gu = [_int8_w(2 * inter, h, dev="cuda", scale=0.1, seed=250 + k) for k in range(n_r + 1)]
    i8_dn = [_int8_w(h, inter, dev="cuda", scale=0.1, seed=260 + k) for k in range(n_r + 1)]
    i8_gu_r, i8_dn_r = torch.stack(i8_gu[:n_r], dim=0), torch.stack(i8_dn[:n_r], dim=0)
    i8_gu_a = torch.cat([i8_gu_r, i8_gu[-1].unsqueeze(0)], dim=0)
    i8_dn_a = torch.cat([i8_dn_r, i8_dn[-1].unsqueeze(0)], dim=0)

    t_kw: dict[str, Any] = {"block_size": 256, "group_size": 64, "device": "cuda"}
    sw = ((64, 96), (80, 112), (48, 80))
    t_gu_r = make_trellis_3d(n_r, 2 * inter, h, widths_per_slot=sw, seed=270, **t_kw)
    t_dn_r = make_trellis_3d(n_r, h, inter, widths_per_slot=sw, seed=271, **t_kw)
    t_gu_s = make_trellis_2d(2 * inter, h, bytes_per_block=96, uniform_2d=True, seed=272, **t_kw)
    t_dn_s = make_trellis_2d(h, inter, bytes_per_block=96, uniform_2d=True, seed=273, **t_kw)
    t_gu_a = torch.cat([t_gu_r, t_gu_s.unsqueeze(0)], dim=0)
    t_dn_a = torch.cat([t_dn_r, t_dn_s.unsqueeze(0)], dim=0)

    def _merge(routed: ConvRotInt8Tensor, shared: ConvRotInt8Tensor) -> _T:
        return torch.cat([routed, shared.unsqueeze(0)], dim=0)

    try:
        torch.compiler.reset()
        c_kw: dict[str, Any] = {
            "fullgraph": True,
            "dynamic": True,
            "options": {"triton.cudagraphs": False},
        }
        _eq(torch.compile(_merge, **c_kw)(i8_gu_r, i8_gu[-1]).dequantize(), i8_gu_a.dequantize())
        _eq(
            torch.compile(_stack_pair, **c_kw)(i8_gu[0], i8_gu[1]).dequantize(),
            torch.stack(i8_gu[:2], dim=0).dequantize(),
        )
        c_unsq = torch.compile(_unsq0, **c_kw)(i8_gu[-1])
        assert torch._C._is_alias_of(c_unsq, i8_gu[-1])
        _eq(c_unsq.dequantize(), i8_gu[-1].unsqueeze(0).dequantize())

        x = (
            torch.randn((4, h), dtype=torch.bfloat16, generator=torch.Generator().manual_seed(275))
            * 0.2
        ).to(dev)
        topk_ids = torch.tensor([[0, 2, 3], [1, 0, 3], [2, 1, 3], [0, 1, 3]], device=dev)
        routed_ids = torch.tensor([[0, 2, 1], [1, 0, 2], [2, 1, 0], [0, 1, 2]], device=dev)
        topk_w = torch.full((4, 3), 1.0 / 3.0, device=dev, dtype=torch.bfloat16)
        s_ids, s_w = (
            torch.full((4, 1), n_r, device=dev, dtype=torch.int64),
            torch.ones((4, 1), device=dev, dtype=torch.bfloat16),
        )
        with torch.inference_mode():
            for gu_a, dn_a, gu_r, dn_r, gu_s, dn_s in (
                (i8_gu_a, i8_dn_a, i8_gu_r, i8_dn_r, i8_gu[-1], i8_dn[-1]),
                (t_gu_a, t_dn_a, t_gu_r, t_dn_r, t_gu_s, t_dn_s),
            ):
                assert_close(
                    moe_ffn(x, gu_a, dn_a, topk_ids, topk_w),
                    moe_ffn(x, gu_a.dequantize(), dn_a.dequantize(), topk_ids, topk_w),
                    rtol=3e-2,
                    atol=3e-2,
                )
                _eq(
                    moe_ffn(x, gu_a, dn_a, routed_ids, topk_w),
                    moe_ffn(x, gu_r, dn_r, routed_ids, topk_w),
                )
                _eq(
                    moe_ffn(x, gu_a, dn_a, s_ids, s_w),
                    moe_ffn(x, gu_s.unsqueeze(0), dn_s.unsqueeze(0), torch.zeros_like(s_ids), s_w),
                )

        _assert_compile_unsupported(torch.compile(_stack_pair, fullgraph=True), t_gu_s, t_gu_s)
        _assert_compile_unsupported(
            torch.compile(_cat_pair, fullgraph=True), t_gu_r, t_gu_s.unsqueeze(0)
        )
    finally:
        torch.compiler.reset()


@pytest.mark.gpu
def test_cuda_trellis_unsqueeze_compile_parity() -> None:
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA or ROCm device")
    t_u = make_trellis_2d(
        16, 256, block_size=256, group_size=64, bytes_per_block=64, uniform_2d=True, device="cuda"
    )
    t_v = make_trellis_2d(
        16, 256, block_size=256, group_size=64, widths=(48, 64), base_offset=16, device="cuda"
    )
    try:
        torch.compiler.reset()
        c_unsq = torch.compile(
            _unsq0, fullgraph=True, dynamic=True, options={"triton.cudagraphs": False}
        )
        for weight in (t_u, t_v):
            promoted = c_unsq(weight)
            assert torch._C._is_alias_of(promoted, weight)
            _eq(promoted.dequantize(), weight.unsqueeze(0).dequantize())
    finally:
        torch.compiler.reset()
