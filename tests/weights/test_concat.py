"""Native torch.cat(..., dim=0) contracts for Piper quantized weights."""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

import pytest
import torch
from _accelerators import (
    convrot_int8_w8a8_available,
    trellis_encoder_available,
)
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.nn import functional as F  # noqa: N812

from piper_kernels.ops import linear as piper_linear
from piper_kernels.ops import prepare_input
from piper_kernels.weights import (
    ConvRotInt8Tensor,
    ConvRotTrellisTensor,
    QuantizedWeight,
    shard_quantized_weight,
)


def _int8_weight(
    *,
    rows: int = 16,
    features: int = 128,
    group_size: int = 64,
    dtype: torch.dtype = torch.bfloat16,
    device: str = "cpu",
    act_per_tensor_scale: torch.Tensor | None = None,
    seed: int = 101,
) -> ConvRotInt8Tensor:
    generator = torch.Generator().manual_seed(seed)
    source = torch.randn(rows, features, dtype=dtype, generator=generator)
    weight = ConvRotInt8Tensor.from_hp(
        source,
        group_size=group_size,
        act_per_tensor_scale=act_per_tensor_scale if device == "cpu" else None,
    )
    if device != "cpu":
        weight = weight.to(device)
        if act_per_tensor_scale is not None:
            weight = ConvRotInt8Tensor.from_quantized(
                weight.qdata,
                weight.scale,
                group_size=group_size,
                logical_dtype=dtype,
                act_per_tensor_scale=act_per_tensor_scale,
            )
    return weight


def _trellis_weight(
    *,
    rows: int = 16,
    features: int = 256,
    block_size: int = 64,
    group_size: int = 64,
    widths: tuple[int, ...] = (16, 20, 24, 32, 40, 48),
    extra_tail_bytes: int = 0,
    base_offset: int = 0,
    device: str = "cpu",
    act_per_tensor_scale: torch.Tensor | None = None,
    seed: int = 119,
) -> ConvRotTrellisTensor:
    dtype = torch.bfloat16
    generator = torch.Generator().manual_seed(seed)
    blocks_per_row = features // block_size
    block_scales = torch.randint(
        0x68, 0x98, (rows, blocks_per_row), dtype=torch.uint8, generator=generator
    )
    scale = torch.rand(rows, 1, generator=generator) * 0.02 + 0.005
    widths_t = torch.tensor(
        [widths[idx % len(widths)] for idx in range(rows)],
        dtype=torch.int32,
    )
    row_offsets = torch.full((rows + 1,), base_offset, dtype=torch.int32)
    if rows > 0:
        row_offsets[1:] = base_offset + widths_t.cumsum(0)
    active_bytes = blocks_per_row * int((row_offsets[-1] - row_offsets[0]).item())
    total_bytes = active_bytes + extra_tail_bytes
    bitstreams = torch.randint(0, 256, (total_bytes,), dtype=torch.uint8, generator=generator)
    weight = ConvRotTrellisTensor.from_quantized(
        bitstreams,
        block_scales,
        scale,
        row_offsets,
        block_size=block_size,
        group_size=group_size,
        logical_dtype=dtype,
        act_per_tensor_scale=act_per_tensor_scale if device == "cpu" else None,
    )
    if device != "cpu":
        weight = weight.to(device)
        if act_per_tensor_scale is not None:
            weight = ConvRotTrellisTensor.from_quantized(
                weight.bitstreams,
                weight.block_scales,
                weight.scale,
                weight.row_offsets,
                block_size=block_size,
                group_size=group_size,
                logical_dtype=dtype,
                act_per_tensor_scale=act_per_tensor_scale,
            )
    return weight


def _assert_owning_and_metadata(result: QuantizedWeight, sources: list[QuantizedWeight]) -> None:
    first = sources[0]
    assert type(result) is type(first)
    assert result.dtype is first.dtype
    assert result.device == first.device
    assert result.shape == (sum(w.shape[0] for w in sources), first.shape[1])
    names, _ = result.__tensor_flatten__()
    assert names == first.__tensor_flatten__()[0]
    assert result.as_storage()[1] == first.as_storage()[1]
    for name in names:
        out_tensor = getattr(result, name)
        assert out_tensor.is_contiguous()
        for src in sources:
            src_tensor = getattr(src, name)
            assert out_tensor.dtype is src_tensor.dtype
            assert not torch._C._is_alias_of(out_tensor, src_tensor)


@pytest.mark.parametrize("dim", [0, -2])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_int8_cat_preserves_values_ownership_and_no_dequant(dim: int, dtype: torch.dtype) -> None:
    w0 = _int8_weight(rows=12, features=128, dtype=dtype, seed=1)
    w1 = _int8_weight(rows=20, features=128, dtype=dtype, seed=2)
    w2 = _int8_weight(rows=7, features=128, dtype=dtype, seed=3)
    expected = torch.cat([w.dequantize(torch.float32) for w in (w0, w1, w2)], dim=0)

    with (
        patch.object(
            ConvRotInt8Tensor, "dequantize", side_effect=AssertionError("must not dequantize")
        ),
        patch.object(
            ConvRotInt8Tensor, "from_hp", side_effect=AssertionError("must not requantize")
        ),
    ):
        merged = torch.cat([w0, w1, w2], dim=dim)

    _assert_owning_and_metadata(merged, [w0, w1, w2])
    torch.testing.assert_close(merged.dequantize(torch.float32), expected, rtol=0, atol=0)
    torch.testing.assert_close(
        merged.qdata, torch.cat([w0.qdata, w1.qdata, w2.qdata], dim=0), rtol=0, atol=0
    )
    torch.testing.assert_close(
        merged.scale, torch.cat([w0.scale, w1.scale, w2.scale], dim=0), rtol=0, atol=0
    )


def test_int8_cat_default_dim_single_empty_and_shard_roundtrip() -> None:
    w = _int8_weight(rows=24, features=128, seed=11)
    ref = w.dequantize(torch.float32)

    single = torch.cat([w])
    _assert_owning_and_metadata(single, [w])
    for name in single.__tensor_flatten__()[0]:
        getattr(single, name).zero_()
    torch.testing.assert_close(w.dequantize(torch.float32), ref, rtol=0, atol=0)

    empty = _int8_weight(rows=0, features=128, seed=12)
    for pair in ([empty, w], [w, empty]):
        cat_empty = torch.cat(pair, dim=0)
        _assert_owning_and_metadata(cat_empty, pair)
        torch.testing.assert_close(cat_empty.dequantize(torch.float32), ref, rtol=0, atol=0)

    both_empty = torch.cat([empty, empty], dim=0)
    _assert_owning_and_metadata(both_empty, [empty, empty])
    assert both_empty.shape == (0, 128)

    s0 = shard_quantized_weight(w, dim=0, start=0, length=10)
    s1 = shard_quantized_weight(w, dim=0, start=10, length=14)
    rebuilt = torch.cat((s0, s1), dim=0)
    torch.testing.assert_close(rebuilt.qdata, w.qdata, rtol=0, atol=0)
    torch.testing.assert_close(rebuilt.scale, w.scale, rtol=0, atol=0)
    torch.testing.assert_close(rebuilt.dequantize(torch.float32), ref, rtol=0, atol=0)


def test_int8_cat_act_per_tensor_scale_and_meta_fake_compile() -> None:
    scale_a = torch.tensor(0.25, dtype=torch.float32)
    scale_sep = torch.tensor(0.25, dtype=torch.float32)
    scale_diff = torch.tensor(0.5, dtype=torch.float32)

    w0 = _int8_weight(rows=8, act_per_tensor_scale=scale_a, seed=21)
    w1_shared = _int8_weight(rows=12, act_per_tensor_scale=scale_a, seed=22)
    w1_alias = _int8_weight(rows=12, act_per_tensor_scale=scale_a.view(()), seed=22)
    w1_sep = _int8_weight(rows=12, act_per_tensor_scale=scale_sep, seed=22)
    w1_diff = _int8_weight(rows=12, act_per_tensor_scale=scale_diff, seed=22)
    w1_none = _int8_weight(rows=12, act_per_tensor_scale=None, seed=22)

    for rhs in (w1_shared, w1_alias):
        merged = torch.cat([w0, rhs], dim=0)
        _assert_owning_and_metadata(merged, [w0, rhs])
        assert merged.act_per_tensor_scale is not None
        torch.testing.assert_close(merged.act_per_tensor_scale, scale_a, rtol=0, atol=0)

    for bad_rhs in (w1_sep, w1_diff, w1_none):
        with pytest.raises(ValueError, match="act_per_tensor_scale"):
            torch.cat([w0, bad_rhs], dim=0)

    # Meta device & FakeTensorMode.
    m0 = w0.to("meta")
    m1 = ConvRotInt8Tensor.from_quantized(
        w1_shared.qdata.to("meta"),
        w1_shared.scale.to("meta"),
        group_size=w1_shared.group_size,
        logical_dtype=w1_shared.dtype,
        act_per_tensor_scale=m0.act_per_tensor_scale,
    )
    meta_merged = torch.cat([m0, m1], dim=0)
    assert meta_merged.device.type == "meta"
    assert meta_merged.shape == (20, 128)
    assert meta_merged.act_per_tensor_scale is not None

    with FakeTensorMode():
        fake_scale = torch.empty((), dtype=torch.float32)
        f0 = ConvRotInt8Tensor.from_quantized(
            torch.empty((8, 128), dtype=torch.int8),
            torch.empty((8, 1), dtype=torch.float32),
            group_size=64,
            logical_dtype=torch.bfloat16,
            act_per_tensor_scale=fake_scale,
        )
        f1 = ConvRotInt8Tensor.from_quantized(
            torch.empty((12, 128), dtype=torch.int8),
            torch.empty((12, 1), dtype=torch.float32),
            group_size=64,
            logical_dtype=torch.bfloat16,
            act_per_tensor_scale=fake_scale.view(()),
        )
        fake_merged = torch.cat([f0, f1], dim=0)
        assert fake_merged.shape == (20, 128)

    torch.compiler.reset()
    compiled_cat = torch.compile(
        lambda a, b: torch.cat([a, b], dim=0), backend="aot_eager", fullgraph=True
    )
    comp = compiled_cat(w0, w1_shared)
    torch.testing.assert_close(
        comp.dequantize(torch.float32),
        torch.cat([w0, w1_shared], dim=0).dequantize(torch.float32),
        rtol=0,
        atol=0,
    )
    for bad_rhs in (w1_sep, w1_diff):
        with pytest.raises(
            (ValueError, torch._dynamo.exc.TorchRuntimeError), match="act_per_tensor_scale"
        ):
            compiled_cat(w0, bad_rhs)


@pytest.mark.parametrize("dim", [0, -2])
@pytest.mark.parametrize(
    ("tail_bytes", "base_offsets"),
    [
        ((0, 0, 0), (0, 0, 0)),
        ((16, 28, 12), (0, 12, 36)),
    ],
)
def test_trellis_cat_mixed_bitrates_slack_and_nonzero_base(
    dim: int,
    tail_bytes: tuple[int, int, int],
    base_offsets: tuple[int, int, int],
) -> None:
    w0 = _trellis_weight(
        rows=10,
        features=256,
        widths=(16, 20),
        extra_tail_bytes=tail_bytes[0],
        base_offset=base_offsets[0],
        seed=31,
    )
    w1 = _trellis_weight(
        rows=14,
        features=256,
        widths=(24, 32, 40),
        extra_tail_bytes=tail_bytes[1],
        base_offset=base_offsets[1],
        seed=32,
    )
    w2 = _trellis_weight(
        rows=6,
        features=256,
        widths=(48,),
        extra_tail_bytes=tail_bytes[2],
        base_offset=base_offsets[2],
        seed=33,
    )
    expected = torch.cat([w.dequantize(torch.float32) for w in (w0, w1, w2)], dim=0)

    with (
        patch.object(
            ConvRotTrellisTensor, "dequantize", side_effect=AssertionError("must not decode")
        ),
        patch.object(
            ConvRotTrellisTensor, "from_hp", side_effect=AssertionError("must not re-encode")
        ),
    ):
        merged = torch.cat([w0, w1, w2], dim=dim)

    _assert_owning_and_metadata(merged, [w0, w1, w2])
    blocks_per_row = 256 // 64
    assert int(merged.row_offsets[0].item()) == 0
    expected_bytes = int(merged.row_offsets[-1].item()) * blocks_per_row
    assert merged.bitstreams.numel() == expected_bytes
    torch.testing.assert_close(merged.dequantize(torch.float32), expected, rtol=0, atol=0)


def test_trellis_cat_single_empty_roundtrip_and_act_scale() -> None:
    scale_a = torch.tensor(0.375, dtype=torch.float32)
    scale_sep = torch.tensor(0.375, dtype=torch.float32)
    scale_diff = torch.tensor(0.5, dtype=torch.float32)

    w = _trellis_weight(
        rows=12,
        features=256,
        widths=(16, 24, 32, 48),
        extra_tail_bytes=24,
        base_offset=16,
        act_per_tensor_scale=scale_a,
        seed=41,
    )
    ref = w.dequantize(torch.float32)

    single = torch.cat([w])
    _assert_owning_and_metadata(single, [w])
    assert int(single.row_offsets[0].item()) == 0
    assert single.bitstreams.numel() == int(single.row_offsets[-1].item()) * (256 // 64)
    torch.testing.assert_close(single.dequantize(torch.float32), ref, rtol=0, atol=0)
    for name in single.__tensor_flatten__()[0]:
        getattr(single, name).zero_()
    torch.testing.assert_close(w.dequantize(torch.float32), ref, rtol=0, atol=0)

    empty = _trellis_weight(
        rows=0,
        features=256,
        base_offset=8,
        act_per_tensor_scale=scale_a,
        seed=42,
    )
    for pair in ([empty, w], [w, empty]):
        merged = torch.cat(pair, dim=0)
        _assert_owning_and_metadata(merged, pair)
        assert int(merged.row_offsets[0].item()) == 0
        torch.testing.assert_close(merged.dequantize(torch.float32), ref, rtol=0, atol=0)

    both_empty = torch.cat([empty, empty], dim=0)
    assert both_empty.shape == (0, 256)
    assert both_empty.row_offsets.tolist() == [0]
    assert both_empty.bitstreams.numel() == 0

    w_dyn = _trellis_weight(
        rows=12,
        features=256,
        widths=(16, 24, 32, 48),
        extra_tail_bytes=24,
        base_offset=16,
        seed=41,
    )
    s0 = shard_quantized_weight(w_dyn, dim=0, start=0, length=5)
    s1 = shard_quantized_weight(w_dyn, dim=0, start=5, length=7)
    rebuilt = torch.cat([s0, s1], dim=0)
    torch.testing.assert_close(rebuilt.dequantize(torch.float32), ref, rtol=0, atol=0)

    w_sep_scale = _trellis_weight(rows=4, features=256, act_per_tensor_scale=scale_sep, seed=43)
    w_diff_scale = _trellis_weight(rows=4, features=256, act_per_tensor_scale=scale_diff, seed=43)
    w_no_scale = _trellis_weight(rows=4, features=256, act_per_tensor_scale=None, seed=43)
    for bad_rhs in (w_sep_scale, w_diff_scale, w_no_scale):
        with pytest.raises(ValueError, match="act_per_tensor_scale"):
            torch.cat([w, bad_rhs], dim=0)


def test_trellis_cat_meta_fake_compile_and_corrupt_storage() -> None:
    w0 = _trellis_weight(rows=8, features=256, widths=(16, 24), seed=51)
    w1 = _trellis_weight(rows=12, features=256, widths=(32, 48), seed=52)

    m0 = w0.to("meta")
    m1 = w1.to("meta")
    meta_merged = torch.cat([m0, m1], dim=0)
    assert meta_merged.device.type == "meta"
    assert meta_merged.shape == (20, 256)
    assert meta_merged.row_offsets.shape == (21,)
    assert meta_merged.bitstreams.shape == (w0.bitstreams.numel() + w1.bitstreams.numel(),)

    with FakeTensorMode():
        f0 = ConvRotTrellisTensor.from_quantized(
            torch.empty((64,), dtype=torch.uint8),
            torch.empty((4, 4), dtype=torch.uint8),
            torch.empty((4, 1), dtype=torch.float32),
            torch.empty((5,), dtype=torch.int32),
            block_size=64,
            group_size=64,
        )
        f1 = ConvRotTrellisTensor.from_quantized(
            torch.empty((96,), dtype=torch.uint8),
            torch.empty((6, 4), dtype=torch.uint8),
            torch.empty((6, 1), dtype=torch.float32),
            torch.empty((7,), dtype=torch.int32),
            block_size=64,
            group_size=64,
        )
        fake_merged = torch.cat([f0, f1], dim=0)
        assert fake_merged.shape == (10, 256)
        assert fake_merged.row_offsets.shape == (11,)
        assert fake_merged.bitstreams.shape == (160,)

    torch.compiler.reset()
    compiled_cat = torch.compile(
        lambda a, b: torch.cat([a, b], dim=0), backend="aot_eager", fullgraph=True
    )
    with pytest.raises(
        (NotImplementedError, torch._dynamo.exc.Unsupported), match=r"torch\.compile"
    ) as exc:
        compiled_cat(w0, w1)
    if not isinstance(exc.value, NotImplementedError):
        assert isinstance(exc.value.__cause__, NotImplementedError)

    truncated = ConvRotTrellisTensor.from_quantized(
        w0.bitstreams[:-16].clone(),
        w0.block_scales,
        w0.scale,
        w0.row_offsets,
        block_size=w0.block_size,
        group_size=w0.group_size,
    )
    with pytest.raises(ValueError, match="shorter than row_offsets requires"):
        torch.cat([truncated, w1], dim=0)

    bad_offsets = w0.row_offsets.clone()
    bad_offsets[0] = -4
    neg_weight = ConvRotTrellisTensor.from_quantized(
        w0.bitstreams,
        w0.block_scales,
        w0.scale,
        bad_offsets,
        block_size=w0.block_size,
        group_size=w0.group_size,
    )
    with pytest.raises(ValueError, match="non-negative"):
        torch.cat([neg_weight, w1], dim=0)

    unaligned = _trellis_weight(
        rows=2,
        features=64,
        block_size=64,
        group_size=64,
        widths=(1, 2),
        extra_tail_bytes=1,
        seed=53,
    )
    with pytest.raises(ValueError, match="multiple of 4"):
        torch.cat([unaligned], dim=0)


def test_cat_error_contracts() -> None:
    i0 = _int8_weight(rows=8, features=128, group_size=64, dtype=torch.bfloat16, seed=61)
    i1 = _int8_weight(rows=8, features=128, group_size=64, dtype=torch.bfloat16, seed=62)
    t0 = _trellis_weight(rows=8, features=128, block_size=64, group_size=64, seed=63)
    dense = torch.randn(8, 128, dtype=torch.bfloat16)

    for bad_dim in (1, -1):
        with pytest.raises(NotImplementedError, match="dim=0"):
            torch.cat([i0, i1], dim=bad_dim)
        with pytest.raises(NotImplementedError, match="dim=0"):
            torch.cat([t0, t0], dim=bad_dim)

    for oob_dim in (2, -3):
        with pytest.raises(IndexError, match="out of range"):
            torch.cat([i0, i1], dim=oob_dim)

    with pytest.raises(TypeError, match="int"):
        torch.cat([i0, i1], dim=True)  # type: ignore[arg-type]

    out_q = _int8_weight(rows=16, features=128, seed=64)
    with pytest.raises(NotImplementedError, match=r"aten\.cat\.out"):
        torch.cat([i0, i1], dim=0, out=out_q)
    with pytest.raises(NotImplementedError, match=r"aten\.cat\.out"):
        torch.cat([i0, i1], dim=0, out=torch.empty(16, 128, dtype=torch.bfloat16))

    with pytest.raises(NotImplementedError, match="transposed"):
        torch.cat([i0.t(), i1], dim=0)
    with pytest.raises(NotImplementedError, match="transposed"):
        torch.cat([i0, i1.t()], dim=0)
    with pytest.raises(NotImplementedError, match="transposed"):
        torch.cat([t0.t(), t0], dim=0)

    stacked_i = ConvRotInt8Tensor.from_hp(
        torch.randn(2, 8, 128, dtype=torch.bfloat16), group_size=64
    )
    with pytest.raises(NotImplementedError, match="2-D"):
        torch.cat([stacked_i, stacked_i], dim=0)

    with pytest.raises(NotImplementedError, match="cannot concatenate"):
        torch.cat([dense, i0], dim=0)
    with pytest.raises(NotImplementedError, match="cannot concatenate"):
        torch.cat([i0, dense], dim=0)
    with pytest.raises(NotImplementedError, match="cannot concatenate"):
        torch.cat([i0, t0], dim=0)
    with pytest.raises(NotImplementedError, match="cannot concatenate"):
        torch.cat([t0, i0], dim=0)

    with pytest.raises(ValueError, match="in_features"):
        torch.cat([i0, _int8_weight(rows=8, features=256)], dim=0)
    with pytest.raises(ValueError, match="logical dtype"):
        torch.cat([i0, _int8_weight(rows=8, features=128, dtype=torch.float16)], dim=0)
    with pytest.raises(ValueError, match="metadata"):
        torch.cat([i0, _int8_weight(rows=8, features=128, group_size=16)], dim=0)
    with pytest.raises(ValueError, match="metadata"):
        torch.cat(
            [
                t0,
                _trellis_weight(rows=8, features=128, block_size=32, group_size=64, widths=(8, 12)),
            ],
            dim=0,
        )

    noncontig = _int8_weight(rows=8, features=128, seed=65)
    noncontig.qdata = torch.empty((8, 256), dtype=torch.int8)[:, ::2]
    with pytest.raises(ValueError, match="contiguous"):
        torch.cat([noncontig, i1], dim=0)


def test_polymorphic_shard_and_cat_base_hooks() -> None:
    """Verify QuantizedWeight base _shard and _concat_rows hooks are polymorphic."""

    class _StubWeight(QuantizedWeight):
        tensor_data_names = ("payload",)
        payload: torch.Tensor

        def __new__(cls, payload: torch.Tensor) -> _StubWeight:
            return torch.Tensor._make_wrapper_subclass(
                cls, payload.shape, dtype=payload.dtype, device=payload.device, requires_grad=False
            )

        def __init__(self, payload: torch.Tensor) -> None:
            self.payload = payload

        def __tensor_flatten__(self) -> tuple[list[str], dict[str, Any]]:
            return ["payload"], {"dtype": self.dtype}

        def _validate_storage_for_export(self) -> None:
            return None

    stub = _StubWeight(torch.zeros((4, 16), dtype=torch.bfloat16))
    with pytest.raises(NotImplementedError, match="sharding"):
        shard_quantized_weight(stub, dim=0, start=0, length=2)
    with pytest.raises(NotImplementedError, match="row concatenation"):
        torch.cat([stub, stub], dim=0)


@pytest.mark.gpu
def test_cuda_int8_cat_linear_compile_and_device_contracts() -> None:
    if not convrot_int8_w8a8_available():
        pytest.skip("requires a supported ConvRot INT8 GPU backend")

    w0 = _int8_weight(rows=128, features=512, device="cuda", seed=71)
    w1 = _int8_weight(rows=192, features=512, device="cuda", seed=72)
    w2 = _int8_weight(rows=64, features=512, device="cuda", seed=73)
    merged = torch.cat([w0, w1, w2], dim=0)
    _assert_owning_and_metadata(merged, [w0, w1, w2])

    # Cross-device rejection and distinct CUDA act_per_tensor_scale rejection (no GPU sync).
    with pytest.raises(ValueError, match="on cuda"):
        torch.cat([w0, _int8_weight(rows=64, features=512, device="cpu")], dim=0)

    s_a = torch.tensor(0.25, device="cuda", dtype=torch.float32)
    s_b = torch.tensor(0.25, device="cuda", dtype=torch.float32)
    ws0 = _int8_weight(rows=64, features=512, device="cuda", act_per_tensor_scale=s_a, seed=74)
    ws1_same = _int8_weight(rows=64, features=512, device="cuda", act_per_tensor_scale=s_a, seed=75)
    ws1_sep = _int8_weight(rows=64, features=512, device="cuda", act_per_tensor_scale=s_b, seed=75)
    merged_static = torch.cat([ws0, ws1_same], dim=0)
    assert merged_static.act_per_tensor_scale is not None
    with pytest.raises(ValueError, match="act_per_tensor_scale"):
        torch.cat([ws0, ws1_sep], dim=0)

    bias0 = torch.randn(128, device="cuda", dtype=torch.bfloat16)
    bias1 = torch.randn(192, device="cuda", dtype=torch.bfloat16)
    bias2 = torch.randn(64, device="cuda", dtype=torch.bfloat16)
    bias_cat = torch.cat([bias0, bias1, bias2], dim=0)

    torch.compiler.reset()
    compiled_linear = torch.compile(
        F.linear, fullgraph=True, dynamic=True, options={"triton.cudagraphs": False}
    )
    with torch.no_grad():
        for batch in (1, 17):
            x = torch.randn(batch, 512, device="cuda", dtype=torch.bfloat16)
            prepared = prepare_input(x, w0)
            expected = torch.cat(
                [
                    piper_linear(prepared, w0, bias0),
                    piper_linear(prepared, w1, bias1),
                    piper_linear(prepared, w2, bias2),
                ],
                dim=-1,
            )
            eager_out = F.linear(x, merged, bias_cat)
            compiled_out = compiled_linear(x, merged, bias_cat)
            torch.testing.assert_close(eager_out, expected, rtol=1e-2, atol=1e-2)
            torch.testing.assert_close(compiled_out, eager_out, rtol=0, atol=0)


@pytest.mark.gpu
@pytest.mark.parametrize("mode", ["synthetic_mixed", "from_hp_mixed"])
def test_cuda_trellis_cat_linear_and_compile_parity(mode: str) -> None:
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA or ROCm device")
    if mode == "from_hp_mixed" and not trellis_encoder_available():
        pytest.skip("requires an SM80+ NVIDIA GPU for Trellis encoding")

    if mode == "from_hp_mixed":
        torch.manual_seed(81)
        w0 = ConvRotTrellisTensor.from_hp(
            torch.randn(128, 512, device="cuda", dtype=torch.bfloat16) * 0.05,
            group_size=64,
            code_bits=2.5,
        )
        w1 = ConvRotTrellisTensor.from_hp(
            torch.randn(192, 512, device="cuda", dtype=torch.bfloat16) * 0.05,
            group_size=64,
            code_bits=4.0,
        )
        w2 = ConvRotTrellisTensor.from_hp(
            torch.randn(64, 512, device="cuda", dtype=torch.bfloat16) * 0.05,
            group_size=64,
            code_bits=6.0,
        )
    else:
        w0 = _trellis_weight(
            rows=128,
            features=512,
            widths=(16, 20),
            extra_tail_bytes=16,
            base_offset=8,
            device="cuda",
            seed=82,
        )
        w1 = _trellis_weight(
            rows=192,
            features=512,
            widths=(28, 36),
            extra_tail_bytes=24,
            base_offset=12,
            device="cuda",
            seed=83,
        )
        w2 = _trellis_weight(
            rows=64,
            features=512,
            widths=(48,),
            extra_tail_bytes=8,
            base_offset=4,
            device="cuda",
            seed=84,
        )

    merged = torch.cat([w0, w1, w2], dim=0)
    _assert_owning_and_metadata(merged, [w0, w1, w2])
    torch.testing.assert_close(
        merged.dequantize(torch.float32),
        torch.cat([w.dequantize(torch.float32) for w in (w0, w1, w2)], dim=0),
        rtol=0,
        atol=0,
    )

    bias0 = torch.randn(128, device="cuda", dtype=torch.bfloat16)
    bias1 = torch.randn(192, device="cuda", dtype=torch.bfloat16)
    bias2 = torch.randn(64, device="cuda", dtype=torch.bfloat16)
    bias_cat = torch.cat([bias0, bias1, bias2], dim=0)

    torch.compiler.reset()
    compiled_linear = torch.compile(
        F.linear, fullgraph=True, dynamic=True, options={"triton.cudagraphs": False}
    )
    with torch.no_grad():
        for batch in (1, 17):
            x = torch.randn(batch, 512, device="cuda", dtype=torch.bfloat16)
            prepared = prepare_input(x, w0)
            expected = torch.cat(
                [
                    piper_linear(prepared, w0, bias0),
                    piper_linear(prepared, w1, bias1),
                    piper_linear(prepared, w2, bias2),
                ],
                dim=-1,
            )
            eager_out = F.linear(x, merged, bias_cat)
            compiled_out = compiled_linear(x, merged, bias_cat)
            torch.testing.assert_close(eager_out, expected, rtol=1e-2, atol=1e-2)
            torch.testing.assert_close(compiled_out, eager_out, rtol=0, atol=0)
