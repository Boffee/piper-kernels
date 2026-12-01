"""Contract tests for the QuantizedWeight storage boundary and 3-D view dispatch."""

from __future__ import annotations

import gc
import math
import shutil
import subprocess
import sys
import weakref
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
from _accelerators import (
    exact_sm120_available,
    trellis_encoder_available,
    w4a16_nvfp4_available,
)
from torch import nn
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.nn import functional as F  # noqa: N812

import piper_kernels
import piper_kernels.gguf as gguf_pkg
import piper_kernels.weights as weights_pkg
from piper_kernels.gguf import GGUF_QUANT_SIZES, GGUFQuantizationType
from piper_kernels.trellis import TrellisStorage
from piper_kernels.weights import QuantizedWeight, RowSlicePlan, SlotSpan, WeightCapabilities
from piper_kernels.weights.convrot.int8 import ConvRotInt8Tensor
from piper_kernels.weights.convrot.nvfp4 import ConvRotNVFP4Tensor
from piper_kernels.weights.convrot.trellis import ConvRotTrellisTensor
from piper_kernels.weights.gguf import GgufTensor
from piper_kernels.weights.nvfp4 import PiperNVFP4Tensor
from piper_kernels.weights.sharding import shard_quantized_weight

_NON_EMPTY_META_SWIZZLED_SCALE_SHAPE = (32, 64)


def _swap_nibbles(qdata: torch.Tensor) -> torch.Tensor:
    return (((qdata & 0x0F) << 4) | (qdata >> 4)).to(torch.uint8)


def _make_int8_2d(*, device: str = "cpu", static_act: bool = False) -> ConvRotInt8Tensor:
    torch.manual_seed(11)
    act_scale = torch.tensor(0.25, device=device, dtype=torch.float32) if static_act else None
    dense = torch.randn(32, 64, device=device, dtype=torch.bfloat16) * 0.2
    return ConvRotInt8Tensor.from_hp(dense, group_size=16, act_per_tensor_scale=act_scale)


def _make_int8_conv3d(*, device: str = "cpu") -> ConvRotInt8Tensor:
    qdata = torch.randint(-60, 60, (16, 3, 3, 3, 64), device=device, dtype=torch.int8)
    scale = torch.full((16, 1), 0.05, device=device, dtype=torch.float32)
    act_scale = torch.tensor(0.25, device=device, dtype=torch.float32)
    return ConvRotInt8Tensor.from_quantized(
        qdata,
        scale,
        group_size=16,
        logical_dtype=torch.float16,
        act_per_tensor_scale=act_scale,
    )


def _make_nvfp4_2d(
    *,
    convrot: bool = False,
    device: str = "cpu",
    act_quant: str | None = None,
    high_first: bool = False,
    swizzled: bool = True,
    flat_scale: bool = False,
) -> PiperNVFP4Tensor:
    torch.manual_seed(23)
    dense = torch.randn(128, 256, device=device, dtype=torch.bfloat16) * 0.25
    act_scale = (
        torch.tensor(0.125, device=device, dtype=torch.float32) if act_quant == "static" else None
    )
    options: dict[str, Any] = {
        "compute_per_tensor_scale": True,
        "act_per_tensor_scale": act_scale,
        "is_swizzled_scales": swizzled,
        "act_quant": act_quant,
    }
    if convrot:
        base: PiperNVFP4Tensor = ConvRotNVFP4Tensor.from_hp(dense, group_size=64, **options)
    else:
        base = PiperNVFP4Tensor.from_hp(dense, **options)
    if not high_first and not flat_scale:
        return base
    qdata = _swap_nibbles(base.qdata) if high_first else base.qdata
    scale = base.scale.reshape(-1) if flat_scale else base.scale
    if isinstance(base, ConvRotNVFP4Tensor):
        return ConvRotNVFP4Tensor.from_quantized(
            qdata,
            scale,
            group_size=base.group_size,
            logical_dtype=base.dtype,
            block_size=base.block_size,
            per_tensor_scale=base.per_tensor_scale,
            act_per_tensor_scale=base.act_per_tensor_scale,
            is_swizzled_scales=base.is_swizzled_scales,
            act_quant=base.act_quant,
            high_first=high_first,
        )
    return PiperNVFP4Tensor.from_quantized(
        qdata,
        scale,
        logical_dtype=base.dtype,
        block_size=base.block_size,
        per_tensor_scale=base.per_tensor_scale,
        act_per_tensor_scale=base.act_per_tensor_scale,
        is_swizzled_scales=base.is_swizzled_scales,
        act_quant=base.act_quant,
        high_first=high_first,
    )


def _make_nvfp4_3d_moe() -> PiperNVFP4Tensor:
    experts, rows, features = 2, 128, 256
    qdata = torch.randint(0, 256, (experts, rows, features // 2), dtype=torch.uint8)
    scale = torch.ones((experts, *_NON_EMPTY_META_SWIZZLED_SCALE_SHAPE), dtype=torch.float8_e4m3fn)
    per_tensor_scale = torch.full((experts, 1, 1), 0.125, dtype=torch.float32)
    return PiperNVFP4Tensor.from_quantized(
        qdata,
        scale,
        logical_dtype=torch.bfloat16,
        per_tensor_scale=per_tensor_scale,
        is_swizzled_scales=True,
    )


def _make_trellis_uniform() -> ConvRotTrellisTensor:
    rows, blocks, block_size = 8, 4, 16
    bitstreams = torch.randint(0, 256, (rows, blocks, 8), dtype=torch.uint8)
    block_scales = torch.full((rows, blocks), 0x80, dtype=torch.uint8)
    scale = torch.full((rows, 1), 0.25, dtype=torch.float32)
    return ConvRotTrellisTensor.from_quantized(
        bitstreams,
        block_scales,
        scale,
        block_size=block_size,
        group_size=16,
        logical_dtype=torch.bfloat16,
    )


def _make_trellis_variable_row() -> ConvRotTrellisTensor:
    rows, blocks, block_size = 8, 4, 16
    widths = torch.tensor([8, 12, 16, 12, 8, 12, 16, 12], dtype=torch.int32)
    row_offsets = torch.zeros(rows + 1, dtype=torch.int32)
    row_offsets[1:] = widths.cumsum(0)
    total_bytes = int(row_offsets[-1].item()) * blocks
    bitstreams = torch.randint(0, 256, (total_bytes,), dtype=torch.uint8)
    block_scales = torch.full((rows, blocks), 0x80, dtype=torch.uint8)
    scale = torch.full((rows, 1), 0.25, dtype=torch.float32)
    return ConvRotTrellisTensor.from_quantized(
        bitstreams,
        block_scales,
        scale,
        block_size=block_size,
        group_size=16,
        logical_dtype=torch.bfloat16,
        row_offsets=row_offsets,
    )


def _assert_zero_copy_storage_round_trip(weight: QuantizedWeight) -> QuantizedWeight:
    assert isinstance(weight, QuantizedWeight)
    tensors, metadata = weight.as_storage()
    assert isinstance(tensors, dict)
    assert isinstance(metadata, dict)
    assert "transposed" not in metadata
    assert all(isinstance(name, str) for name in tensors)
    assert all(
        isinstance(value, torch.Tensor) and not isinstance(value, QuantizedWeight)
        for value in tensors.values()
    )
    assert all(not isinstance(value, torch.Tensor) for value in metadata.values())

    rebuilt = type(weight).from_storage(tensors, metadata)
    assert type(rebuilt) is type(weight)
    assert tuple(rebuilt.shape) == tuple(weight.shape)
    assert rebuilt.stride() == weight.stride()
    assert rebuilt.dtype is weight.dtype
    for name, buf in tensors.items():
        orig = getattr(weight, name)
        assert isinstance(orig, torch.Tensor)
        assert buf is orig
        assert buf.data_ptr() == orig.data_ptr()
        restored = getattr(rebuilt, name)
        assert restored is buf
        assert restored.data_ptr() == orig.data_ptr()

    rebuilt_tensors, rebuilt_metadata = rebuilt.as_storage()
    assert list(rebuilt_tensors) == list(tensors)
    assert rebuilt_metadata == metadata
    return rebuilt


@pytest.mark.parametrize(
    "builder",
    [
        lambda: _make_int8_2d(static_act=False),
        lambda: _make_int8_2d(static_act=True),
        _make_int8_conv3d,
        lambda: _make_nvfp4_2d(act_quant=None),
        lambda: _make_nvfp4_2d(act_quant="static"),
        lambda: _make_nvfp4_2d(act_quant="dynamic"),
        lambda: _make_nvfp4_2d(act_quant=None, high_first=True),
        lambda: _make_nvfp4_2d(act_quant=None, swizzled=False),
        lambda: _make_nvfp4_2d(act_quant=None, swizzled=True, flat_scale=True),
        _make_nvfp4_3d_moe,
        lambda: _make_nvfp4_2d(convrot=True, act_quant=None),
        lambda: _make_nvfp4_2d(convrot=True, act_quant="static"),
        lambda: _make_nvfp4_2d(convrot=True, act_quant="dynamic"),
        lambda: _make_nvfp4_2d(convrot=True, act_quant=None, high_first=True),
        _make_trellis_uniform,
        _make_trellis_variable_row,
    ],
)
def test_storage_boundary_round_trip_and_offload_cpu(
    builder: Callable[[], QuantizedWeight],
) -> None:
    weight = builder()
    rebuilt = _assert_zero_copy_storage_round_trip(weight)

    if weight.ndim == 2 and not isinstance(weight, ConvRotTrellisTensor):
        torch.testing.assert_close(rebuilt.dequantize(), weight.dequantize(), rtol=0, atol=0)  # type: ignore[attr-defined]

    # Simulate offloader: export CPU buffers -> allocate independent buffers -> copy -> reconstruct.
    tensors, metadata = weight.as_storage()
    copied_buffers = {name: torch.empty_like(buf).copy_(buf) for name, buf in tensors.items()}
    offloaded = type(weight).from_storage(copied_buffers, metadata)
    assert all(
        getattr(offloaded, name).data_ptr() == copied_buffers[name].data_ptr()
        for name in copied_buffers
    )
    if isinstance(weight, ConvRotInt8Tensor) and weight.ndim == 2:
        x = torch.randn(3, weight.shape[1], dtype=weight.dtype)
        torch.testing.assert_close(F.linear(x, offloaded), F.linear(x, weight), rtol=0, atol=0)
    elif isinstance(weight, PiperNVFP4Tensor) and weight.ndim == 2 and weight.act_quant is None:
        if weight.is_swizzled_scales and weight.scale.ndim == 2:
            x = torch.randn(3, weight.shape[1], dtype=weight.dtype)
            torch.testing.assert_close(F.linear(x, offloaded), F.linear(x, weight), rtol=0, atol=0)


def test_storage_boundary_meta_template_round_trip() -> None:
    source = _make_nvfp4_2d(convrot=True, act_quant=None, high_first=True)
    cpu_tensors, metadata = source.as_storage()
    meta_tensors = {name: torch.empty_like(buf, device="meta") for name, buf in cpu_tensors.items()}
    meta_weight = ConvRotNVFP4Tensor.from_storage(meta_tensors, metadata)
    assert meta_weight.device.type == "meta"

    dest_tensors = {name: torch.empty_like(buf, device="cpu") for name, buf in meta_tensors.items()}
    for name, dst in dest_tensors.items():
        dst.copy_(cpu_tensors[name])
    materialized = ConvRotNVFP4Tensor.from_storage(dest_tensors, metadata)
    x = torch.randn(2, source.shape[1], dtype=source.dtype)
    torch.testing.assert_close(F.linear(x, materialized), F.linear(x, source), rtol=0, atol=0)


def test_storage_boundary_rejects_invalid_inputs() -> None:
    with pytest.raises(TypeError, match="concrete subclass"):
        QuantizedWeight.from_storage({}, {})

    weight = _make_nvfp4_2d(act_quant="static")
    with pytest.raises(NotImplementedError, match="transposed"):
        weight.t().as_storage()

    tensors, metadata = weight.as_storage()

    with pytest.raises(TypeError, match="mapping"):
        PiperNVFP4Tensor.from_storage(list(tensors.items()), metadata)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="mapping"):
        PiperNVFP4Tensor.from_storage(tensors, list(metadata.items()))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="transposed"):
        PiperNVFP4Tensor.from_storage(tensors, {**metadata, "transposed": False})
    with pytest.raises(ValueError, match="missing required tensors"):
        PiperNVFP4Tensor.from_storage({"qdata": tensors["qdata"]}, metadata)
    with pytest.raises(ValueError, match="unexpected tensors"):
        PiperNVFP4Tensor.from_storage({**tensors, "extra": torch.empty(1)}, metadata)
    with pytest.raises(TypeError, match=r"plain torch\.Tensor"):
        PiperNVFP4Tensor.from_storage({**tensors, "qdata": weight}, metadata)
    with pytest.raises(TypeError, match=r"plain torch\.Tensor"):
        PiperNVFP4Tensor.from_storage({**tensors, "per_tensor_scale": "bad"}, metadata)  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="missing required metadata"):
        PiperNVFP4Tensor.from_storage(tensors, {"dtype": metadata["dtype"]})
    with pytest.raises(ValueError, match="unexpected metadata"):
        PiperNVFP4Tensor.from_storage(tensors, {**metadata, "unknown": 1})
    with pytest.raises(TypeError, match="must not contain tensors"):
        PiperNVFP4Tensor.from_storage(tensors, {**metadata, "dtype": torch.empty(1)})
    with pytest.raises(ValueError, match="contiguous"):
        PiperNVFP4Tensor.from_storage(
            {**tensors, "qdata": torch.empty(128, 256, dtype=torch.uint8)[:, ::2]},
            metadata,
        )
    with pytest.raises(ValueError, match="device"):
        PiperNVFP4Tensor.from_storage(
            {**tensors, "scale": tensors["scale"].to("meta")},
            metadata,
        )
    with pytest.raises(ValueError, match="uint8"):
        PiperNVFP4Tensor.from_storage(
            {**tensors, "qdata": tensors["qdata"].to(torch.int8)},
            metadata,
        )
    with pytest.raises(ValueError, match="scale shape"):
        PiperNVFP4Tensor.from_storage(
            {**tensors, "scale": torch.ones(16, 16, dtype=torch.float8_e4m3fn)},
            metadata,
        )

    convrot_w = _make_nvfp4_2d(convrot=True, act_quant="static")
    _, conv_meta = convrot_w.as_storage()
    with pytest.raises(ValueError, match="two-dimensional"):
        ConvRotNVFP4Tensor.from_storage(
            {
                "qdata": torch.randint(0, 256, (2, 128, 128), dtype=torch.uint8),
                "scale": torch.ones((2, 32, 64), dtype=torch.float8_e4m3fn),
            },
            {**conv_meta, "act_quant": None},
        )
    with pytest.raises(ValueError, match="divisible"):
        ConvRotNVFP4Tensor.from_storage(
            {
                "qdata": torch.randint(0, 256, (128, 96), dtype=torch.uint8),
                "scale": torch.ones((32, 48), dtype=torch.float8_e4m3fn),
            },
            {**conv_meta, "group_size": 256, "act_quant": None},
        )

    trellis_var = _make_trellis_variable_row()
    t_tensors, t_meta = trellis_var.as_storage()
    strided_bits = torch.empty(t_tensors["bitstreams"].numel() * 2, dtype=torch.uint8)[::2]
    with pytest.raises(ValueError, match="contiguous"):
        ConvRotTrellisTensor.from_storage({**t_tensors, "bitstreams": strided_bits}, t_meta)
    with pytest.raises(ValueError, match="row_offsets"):
        ConvRotTrellisTensor.from_storage(
            {**t_tensors, "row_offsets": torch.ones(9, dtype=torch.uint8)},
            t_meta,
        )


def test_stable_cache_key_covers_flattened_storage_across_formats() -> None:
    int8 = _make_int8_2d(static_act=False)
    nvfp4 = _make_nvfp4_2d(act_quant="dynamic")
    convrot_nvfp4 = _make_nvfp4_2d(convrot=True, act_quant="dynamic")
    trellis_uni = _make_trellis_uniform()
    trellis_var = _make_trellis_variable_row()

    keys = {
        weight._stable_hash_for_caching()
        for weight in (int8, nvfp4, convrot_nvfp4, trellis_uni, trellis_var)
    }
    assert len(keys) == 5
    for weight in (int8, nvfp4, convrot_nvfp4, trellis_uni, trellis_var):
        assert weight._stable_hash_for_caching() != weight.t()._stable_hash_for_caching()
        assert (
            weight._stable_hash_for_caching() != weight.to(torch.float16)._stable_hash_for_caching()
        )


def test_stable_cache_key_changes_with_package_source(tmp_path: Path) -> None:
    package = tmp_path / "piper_kernels"
    assert piper_kernels.__file__ is not None
    shutil.copytree(
        Path(piper_kernels.__file__).parent,
        package,
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    script = """
import pathlib, sys
sys.path.insert(0, sys.argv[1])
import torch
import piper_kernels
assert pathlib.Path(piper_kernels.__file__).resolve().is_relative_to(
    pathlib.Path(sys.argv[1]).resolve()
)
from piper_kernels.weights.convrot.int8 import ConvRotInt8Tensor
from piper_kernels.weights.convrot.nvfp4 import ConvRotNVFP4Tensor
from piper_kernels.weights.convrot.trellis import ConvRotTrellisTensor

weights = (
    ConvRotInt8Tensor.from_quantized(
        torch.zeros(32, 64, dtype=torch.int8),
        torch.ones(32, 1, dtype=torch.float32),
        group_size=16,
        logical_dtype=torch.bfloat16,
    ),
    ConvRotTrellisTensor.from_quantized(
        torch.zeros(8, 4, 8, dtype=torch.uint8),
        torch.full((8, 4), 0x80, dtype=torch.uint8),
        torch.ones(8, 1, dtype=torch.float32),
        block_size=16,
        group_size=16,
        logical_dtype=torch.bfloat16,
    ),
    ConvRotNVFP4Tensor.from_quantized(
        torch.zeros(128, 128, dtype=torch.uint8),
        torch.ones(32, 64, dtype=torch.float8_e4m3fn),
        group_size=64,
        logical_dtype=torch.bfloat16,
        is_swizzled_scales=True,
    ),
)
for weight in weights:
    print(weight._stable_hash_for_caching())
"""
    before = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()

    ops_file = package / "linear" / "convrot" / "int8" / "_ops.py"
    ops_file.write_text(ops_file.read_text(encoding="utf-8") + "\n", encoding="utf-8")

    after = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()

    assert len(before) == len(after) == 3
    for prev, curr in zip(before, after, strict=True):
        assert curr != prev


def test_nvfp4_from_hp_scale_and_w4a16_linear_boundaries() -> None:
    with pytest.raises(ValueError, match="high-precision weight"):
        PiperNVFP4Tensor.from_hp(torch.randn(16, dtype=torch.bfloat16))

    dense = torch.randn(32, 64, dtype=torch.bfloat16)
    for cls, extra in ((PiperNVFP4Tensor, {}), (ConvRotNVFP4Tensor, {"group_size": 16})):
        with pytest.raises(ValueError, match="act_per_tensor_scale"):
            cls.from_hp(
                dense, act_per_tensor_scale=torch.tensor(0.5, dtype=torch.bfloat16), **extra
            )
        with pytest.raises(ValueError, match="act_per_tensor_scale"):
            cls.from_hp(dense, act_per_tensor_scale=torch.empty((), device="meta"), **extra)
        with pytest.raises(ValueError, match="per_tensor_scale"):
            cls.from_hp(dense, per_tensor_scale=torch.ones(2, dtype=torch.float32), **extra)
        with pytest.raises(ValueError, match="both compute and receive"):
            cls.from_hp(
                dense,
                per_tensor_scale=torch.tensor(1.0),
                compute_per_tensor_scale=True,
                **extra,
            )

    w_with_act = PiperNVFP4Tensor.from_hp(
        dense,
        compute_per_tensor_scale=True,
        act_per_tensor_scale=torch.tensor(0.5),
        is_swizzled_scales=True,
        act_quant=None,
    )
    x = torch.randn(2, 64, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="weight-only execution does not accept activation scales"):
        F.linear(x, w_with_act)

    moe = _make_nvfp4_3d_moe()
    with pytest.raises(ValueError, match="2-D"):
        F.linear(torch.randn(2, 256, dtype=torch.bfloat16), moe)

    unswizzled = PiperNVFP4Tensor.from_hp(dense, compute_per_tensor_scale=True, act_quant=None)
    torch.testing.assert_close(
        F.linear(x, unswizzled), F.linear(x, unswizzled.dequantize()), rtol=0, atol=0
    )


def test_flat_1d_swizzled_scale_linear_and_copy_cpu() -> None:
    x = torch.randn(3, 256, dtype=torch.bfloat16)
    for convrot in (False, True):
        base = _make_nvfp4_2d(convrot=convrot, act_quant=None)
        flat = type(base).from_storage(
            {**base.as_storage()[0], "scale": base.scale.reshape(-1)},
            base.as_storage()[1],
        )
        torch.testing.assert_close(F.linear(x, flat), F.linear(x, base), rtol=0, atol=0)

        dst_2d = base.clone()
        dst_flat = flat.clone()
        dst_flat.copy_(base)
        dst_2d.copy_(flat)
        torch.testing.assert_close(F.linear(x, dst_flat), F.linear(x, base), rtol=0, atol=0)
        torch.testing.assert_close(F.linear(x, dst_2d), F.linear(x, base), rtol=0, atol=0)


def test_nvfp4_from_quantized_contract() -> None:
    qdata = torch.randint(0, 256, (128, 128), dtype=torch.uint8)
    scale = torch.ones(_NON_EMPTY_META_SWIZZLED_SCALE_SHAPE, dtype=torch.float8_e4m3fn)
    plain = PiperNVFP4Tensor.from_quantized(
        qdata,
        scale,
        is_swizzled_scales=True,
        high_first=True,
        act_quant="dynamic",
    )
    assert plain.qdata is qdata
    assert plain.scale is scale
    assert plain.high_first is True
    assert plain.act_quant == "dynamic"

    strided = torch.arange(128 * 256, dtype=torch.uint8).reshape(128, 256)[:, ::2]
    assert not strided.is_contiguous()
    canonical = ConvRotNVFP4Tensor.from_quantized(
        strided,
        scale,
        group_size=64,
        is_swizzled_scales=True,
        act_quant=None,
    )
    assert canonical.qdata.is_contiguous()
    assert torch.equal(canonical.qdata, strided.contiguous())
    assert canonical.scale is scale
    assert canonical.act_quant is None

    for bad_act_quant in ("invalid", True):
        with pytest.raises(ValueError, match="act_quant"):
            PiperNVFP4Tensor.from_quantized(
                qdata,
                scale,
                is_swizzled_scales=True,
                act_quant=bad_act_quant,  # type: ignore[arg-type]
            )

    with pytest.raises(ValueError, match="group size"):
        ConvRotNVFP4Tensor.from_quantized(
            torch.randint(0, 256, (128, 96), dtype=torch.uint8),
            torch.ones((32, 48), dtype=torch.float8_e4m3fn),
            group_size=256,
            is_swizzled_scales=True,
        )


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
def test_storage_boundary_round_trip_and_offload_cuda() -> None:
    torch.manual_seed(29)
    linear_weights: list[QuantizedWeight] = [
        _make_int8_2d(device="cuda", static_act=True),
        _make_trellis_uniform().to("cuda"),
        _make_trellis_variable_row().to("cuda"),
    ]
    if trellis_encoder_available():
        dense_trellis = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16) * 0.2
        trellis_from_hp = ConvRotTrellisTensor.from_hp(
            dense_trellis, group_size=64, bits_per_weight=4.0
        )
        trellis_storage = TrellisStorage.from_hp(dense_trellis, group_size=64, bits_per_weight=4.0)
        trellis_from_store = ConvRotTrellisTensor.from_trellis_storage(
            trellis_storage, group_size=64
        )
        torch.testing.assert_close(
            trellis_from_hp.dequantize(), trellis_from_store.dequantize(), rtol=0, atol=0
        )
        linear_weights.append(trellis_from_hp)
    if w4a16_nvfp4_available():
        linear_weights.extend(
            [
                _make_nvfp4_2d(device="cuda", act_quant=None, high_first=True),
                _make_nvfp4_2d(convrot=True, device="cuda", act_quant=None, high_first=True),
            ]
        )
    if exact_sm120_available():
        linear_weights.extend(
            [
                _make_nvfp4_2d(device="cuda", act_quant="static", high_first=True),
                _make_nvfp4_2d(device="cuda", act_quant="dynamic"),
                _make_nvfp4_2d(convrot=True, device="cuda", act_quant="dynamic"),
            ]
        )
    for weight in linear_weights:
        rebuilt = _assert_zero_copy_storage_round_trip(weight)
        tensors, metadata = weight.as_storage()
        copied = {name: torch.empty_like(buf).copy_(buf) for name, buf in tensors.items()}
        offloaded = type(weight).from_storage(copied, metadata)
        x = torch.randn(4, weight.shape[1], device="cuda", dtype=weight.dtype)
        bias = torch.randn(weight.shape[0], device="cuda", dtype=weight.dtype)
        expected = F.linear(x, weight, bias)
        torch.testing.assert_close(F.linear(x, rebuilt, bias), expected, rtol=0, atol=0)
        torch.testing.assert_close(F.linear(x, offloaded, bias), expected, rtol=0, atol=0)

    conv3d_weight = _make_int8_conv3d(device="cuda")
    rebuilt_conv = _assert_zero_copy_storage_round_trip(conv3d_weight)
    conv_tensors, conv_meta = conv3d_weight.as_storage()
    offloaded_conv = ConvRotInt8Tensor.from_storage(
        {name: torch.empty_like(buf).copy_(buf) for name, buf in conv_tensors.items()},
        conv_meta,
    )
    vol = torch.randn(1, 64, 5, 5, 5, device="cuda", dtype=torch.float16)
    expected_conv = F.conv3d(vol, conv3d_weight)
    torch.testing.assert_close(F.conv3d(vol, rebuilt_conv), expected_conv, rtol=0, atol=0)
    torch.testing.assert_close(F.conv3d(vol, offloaded_conv), expected_conv, rtol=0, atol=0)


def _assert_nonfoldable_3d_views_match(
    weight: QuantizedWeight,
    *,
    compiled: bool,
) -> None:
    device = weight.device
    dtype = weight.dtype
    in_features = weight.shape[1]
    bias = torch.randn(weight.shape[0], device=device, dtype=dtype)
    layer = nn.Linear(in_features, weight.shape[0], bias=True, device="meta").eval()
    layer.weight = nn.Parameter(weight, requires_grad=False)
    layer.bias = nn.Parameter(bias, requires_grad=False)

    views = (
        torch.randn(2, 10, in_features, device=device, dtype=dtype)[:, 1:6, :],
        torch.randn(2, in_features, 5, device=device, dtype=dtype).transpose(1, 2),
    )
    for x in views:
        assert not x.is_contiguous()
        with pytest.raises(RuntimeError):
            x.view(-1, in_features)
        expected = F.linear(x.contiguous(), weight, bias)
        for mode in (torch.no_grad, torch.inference_mode):
            with mode():
                torch.testing.assert_close(F.linear(x, weight, bias), expected, rtol=0, atol=0)
                torch.testing.assert_close(layer(x), expected, rtol=0, atol=0)
                torch.testing.assert_close(
                    x @ weight.t(), F.linear(x.contiguous(), weight), rtol=0, atol=0
                )
                if compiled:
                    torch._dynamo.reset()
                    compiled_out = torch.compile(F.linear, fullgraph=True)(x, weight, bias)
                    torch.testing.assert_close(compiled_out, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "builder",
    [
        lambda: _make_int8_2d(device="cpu", static_act=False),
        lambda: _make_int8_2d(device="cpu", static_act=True),
        lambda: _make_nvfp4_2d(device="cpu", act_quant=None, high_first=False),
        lambda: _make_nvfp4_2d(device="cpu", act_quant=None, high_first=True),
        lambda: _make_nvfp4_2d(convrot=True, device="cpu", act_quant=None, high_first=True),
    ],
)
def test_nonfoldable_3d_activation_views_cpu(builder: Callable[[], QuantizedWeight]) -> None:
    _assert_nonfoldable_3d_views_match(builder(), compiled=False)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
@pytest.mark.parametrize(
    ("requirement", "builder"),
    [
        ("cuda", lambda: _make_int8_2d(device="cuda", static_act=False)),
        ("cuda", lambda: _make_trellis_uniform().to("cuda")),
        ("cuda", lambda: _make_trellis_variable_row().to("cuda")),
        ("w4a16", lambda: _make_nvfp4_2d(device="cuda", act_quant=None, high_first=True)),
        ("sm120", lambda: _make_nvfp4_2d(device="cuda", act_quant="static", high_first=True)),
        ("sm120", lambda: _make_nvfp4_2d(device="cuda", act_quant="dynamic")),
        (
            "w4a16",
            lambda: _make_nvfp4_2d(convrot=True, device="cuda", act_quant=None, high_first=True),
        ),
        ("sm120", lambda: _make_nvfp4_2d(convrot=True, device="cuda", act_quant="dynamic")),
        (
            "trellis_encode",
            lambda: ConvRotTrellisTensor.from_hp(
                torch.randn(64, 128, device="cuda", dtype=torch.bfloat16) * 0.2,
                group_size=64,
                bits_per_weight=4.0,
            ),
        ),
    ],
)
def test_nonfoldable_3d_activation_views_cuda(
    requirement: str, builder: Callable[[], QuantizedWeight]
) -> None:
    if requirement == "sm120" and not exact_sm120_available():
        pytest.skip("requires exact NVIDIA SM120")
    if requirement == "w4a16" and not w4a16_nvfp4_available():
        pytest.skip("requires NVIDIA SM12x")
    if requirement == "trellis_encode" and not trellis_encoder_available():
        pytest.skip("requires NVIDIA SM80+ Trellis encoding support")
    torch.manual_seed(31)
    _assert_nonfoldable_3d_views_match(builder(), compiled=True)


@pytest.mark.gpu
@pytest.mark.skipif(not exact_sm120_available(), reason="requires exact NVIDIA SM120")
def test_nvfp4_flat_scales_and_w4a16_boundaries_cuda() -> None:
    x = torch.randn(4, 256, device="cuda", dtype=torch.bfloat16)
    for convrot in (False, True):
        for act_quant in (None, "static", "dynamic"):
            base = _make_nvfp4_2d(convrot=convrot, device="cuda", act_quant=act_quant)
            tensors, metadata = base.as_storage()
            flat = type(base).from_storage(
                {**tensors, "scale": tensors["scale"].reshape(-1)}, metadata
            )
            torch.testing.assert_close(F.linear(x, flat), F.linear(x, base), rtol=0, atol=0)

    w_with_act = PiperNVFP4Tensor.from_hp(
        torch.randn(32, 64, device="cuda", dtype=torch.bfloat16),
        compute_per_tensor_scale=True,
        act_per_tensor_scale=torch.tensor(0.5, device="cuda"),
        is_swizzled_scales=True,
        act_quant=None,
    )
    with pytest.raises(ValueError, match="weight-only execution does not accept activation scales"):
        F.linear(torch.randn(2, 64, device="cuda", dtype=torch.bfloat16), w_with_act)


def _apply_row_slice_plan(
    weight: QuantizedWeight,
    plan: RowSlicePlan,
) -> QuantizedWeight:
    tensors, _ = weight.as_storage()
    assert set(plan.slots) == set(tensors)
    sliced: dict[str, torch.Tensor] = {}
    for name, span in plan.slots.items():
        source = tensors[name]
        if span is None:
            sliced[name] = source
        else:
            count = math.prod(span.shape)
            sliced[name] = source.reshape(-1).narrow(0, span.offset, count).view(span.shape)
    return type(weight).from_storage(sliced, plan.metadata)


def _make_gguf_matrix(
    rows: int,
    in_features: int,
    *,
    quant_type: GGUFQuantizationType = GGUFQuantizationType.Q4_K,
    dtype: torch.dtype = torch.bfloat16,
    device: str = "cpu",
    seed: int = 71,
) -> GgufTensor:
    block_size, type_size = GGUF_QUANT_SIZES[quant_type]
    assert in_features % block_size == 0
    row_bytes = (in_features // block_size) * type_size
    if device == "meta":
        packed = torch.empty((rows, row_bytes), dtype=torch.uint8, device="meta")
    elif quant_type in (
        GGUFQuantizationType.F32,
        GGUFQuantizationType.F16,
        GGUFQuantizationType.BF16,
    ):
        elem_dtype = {
            GGUFQuantizationType.F32: torch.float32,
            GGUFQuantizationType.F16: torch.float16,
            GGUFQuantizationType.BF16: torch.bfloat16,
        }[quant_type]
        gen = torch.Generator().manual_seed(seed)
        values = torch.randn((rows, in_features), dtype=elem_dtype, generator=gen) * 0.25
        packed = values.view(torch.uint8).reshape(rows, row_bytes).to(device)
    else:
        gen = torch.Generator().manual_seed(seed)
        packed = torch.randint(0, 256, (rows, row_bytes), dtype=torch.uint8, generator=gen)
        # Keep FP16 block scales finite and moderate (avoid NaN/Inf in Q4_K / Q8_0 headers).
        if quant_type is GGUFQuantizationType.Q8_0:
            blocks = packed.view(rows, -1, type_size)
            blocks[:, :, :2] = torch.full(
                (rows, blocks.shape[1], 1), 0.05, dtype=torch.float16
            ).view(torch.uint8)
        elif quant_type is GGUFQuantizationType.Q4_K:
            blocks = packed.view(rows, -1, type_size)
            blocks[:, :, :4] = torch.full(
                (rows, blocks.shape[1], 2), 0.05, dtype=torch.float16
            ).view(torch.uint8)
        packed = packed.to(device)
    return GgufTensor.from_quantized(packed, quant_type=quant_type, logical_dtype=dtype)


def _make_meta_trellis(
    *,
    rows: int = 8,
    blocks: int = 4,
    block_size: int = 16,
    group_size: int = 16,
    variable_rows: bool = False,
    extra_tail_bytes: int = 0,
    with_act_scale: bool = False,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[ConvRotTrellisTensor, torch.Tensor | None]:
    act_scale = torch.empty((), dtype=torch.float32, device="meta") if with_act_scale else None
    block_scales = torch.empty((rows, blocks), dtype=torch.uint8, device="meta")
    scale = torch.empty((rows, 1), dtype=torch.float32, device="meta")
    if variable_rows:
        cpu_widths = torch.tensor(
            [[8, 12, 16, 12][i % 4] for i in range(rows)],
            dtype=torch.int32,
            device="cpu",
        )
        cpu_offsets = torch.zeros((rows + 1,), dtype=torch.int32, device="cpu")
        if rows > 0:
            cpu_offsets[1:] = cpu_widths.cumsum(dim=0)
        total_bytes = int(cpu_offsets[-1].item()) * blocks + extra_tail_bytes
        bitstreams = torch.empty((total_bytes,), dtype=torch.uint8, device="meta")
        meta_offsets = torch.empty((rows + 1,), dtype=torch.int32, device="meta")
        tensors: dict[str, torch.Tensor] = {
            "bitstreams": bitstreams,
            "block_scales": block_scales,
            "scale": scale,
            "row_offsets": meta_offsets,
        }
    else:
        cpu_offsets = None
        bitstreams = torch.empty((rows, blocks, 12), dtype=torch.uint8, device="meta")
        tensors = {
            "bitstreams": bitstreams,
            "block_scales": block_scales,
            "scale": scale,
        }
    if act_scale is not None:
        tensors["act_per_tensor_scale"] = act_scale
    meta_weight = ConvRotTrellisTensor.from_storage(
        tensors,
        {"block_size": block_size, "group_size": group_size, "dtype": dtype},
    )
    return meta_weight, cpu_offsets


def test_weights_public_contract_exports_and_meta_no_cuda_init() -> None:
    assert set(weights_pkg.__all__) == {
        "QuantizedWeight",
        "RowSlicePlan",
        "SlotSpan",
        "WeightCapabilities",
    }
    assert not hasattr(weights_pkg, "GgufTensor")
    assert not hasattr(gguf_pkg, "GgufTensor")

    # Verify meta-only probing never initializes CUDA in a cold subprocess.
    script = """
import torch
from piper_kernels.gguf import GGUFQuantizationType
from piper_kernels.weights import QuantizedWeight, RowSlicePlan, SlotSpan, WeightCapabilities
from piper_kernels.weights.convrot.int8 import ConvRotInt8Tensor
from piper_kernels.weights.convrot.trellis import ConvRotTrellisTensor
from piper_kernels.weights.gguf import GgufTensor

gguf = GgufTensor.from_storage(
    {"packed": torch.empty((4, 144), dtype=torch.uint8, device="meta")},
    {"quant_type": int(GGUFQuantizationType.Q4_K), "dtype": torch.bfloat16},
)
assert gguf.shape == (4, 256)
assert gguf.default_active_type is ConvRotInt8Tensor
assert gguf.capabilities == WeightCapabilities(direct_execution=False)
active = gguf.empty_active(ConvRotInt8Tensor, device="meta")
assert isinstance(active, ConvRotInt8Tensor) and active.group_size == 256
plan = gguf.row_slice_plan(1, 3)
assert plan.slots["packed"] == SlotSpan(144, (2, 144))

trellis = ConvRotTrellisTensor.from_storage(
    {
        "bitstreams": torch.empty((4 * 4 * 12,), dtype=torch.uint8, device="meta"),
        "block_scales": torch.empty((4, 4), dtype=torch.uint8, device="meta"),
        "scale": torch.empty((4, 1), dtype=torch.float32, device="meta"),
        "row_offsets": torch.empty((5,), dtype=torch.int32, device="meta"),
        "act_per_tensor_scale": torch.empty((), dtype=torch.float32, device="meta"),
    },
    {"block_size": 16, "group_size": 16, "dtype": torch.bfloat16},
)
cpu_offsets = torch.arange(0, 5 * 12, 12, dtype=torch.int32)
trellis.validate_cpu_slots({"row_offsets": cpu_offsets})
t_plan = trellis.row_slice_plan(1, 3, cpu_slots={"row_offsets": cpu_offsets})
assert t_plan.slots["act_per_tensor_scale"] is None
t_active = trellis.empty_active(ConvRotInt8Tensor, device="meta")
assert isinstance(t_active, ConvRotInt8Tensor) and t_active.act_per_tensor_scale is not None
assert not torch.cuda.is_initialized()
"""
    subprocess.run([sys.executable, "-c", script], check=True)


def test_capabilities_int8_trellis_and_gguf_meta_and_cpu() -> None:
    # ConvRotInt8Tensor: 2-D, transposed, and 5-D Conv3D (with/without scale, BF16 vs FP16/FP32).
    for device in ("meta", "cpu"):
        int8_2d = ConvRotInt8Tensor.from_storage(
            {
                "qdata": torch.empty((8, 64), dtype=torch.int8, device=device),
                "scale": torch.empty((8, 1), dtype=torch.float32, device=device),
            },
            {"group_size": 64, "dtype": torch.bfloat16},
        )
        assert int8_2d.default_active_type is None
        assert int8_2d.capabilities == WeightCapabilities(
            direct_execution=True,
            addmm_update=True,
            add_update=True,
            column_sharding=True,
        )
        assert int8_2d.t().capabilities == WeightCapabilities(direct_execution=False)

        for dtype, with_scale, expected_direct in (
            (torch.float16, True, True),
            (torch.float32, True, True),
            (torch.bfloat16, True, False),
            (torch.float16, False, False),
        ):
            tensors: dict[str, torch.Tensor] = {
                "qdata": torch.empty((4, 3, 3, 3, 64), dtype=torch.int8, device=device),
                "scale": torch.empty((4, 1), dtype=torch.float32, device=device),
            }
            if with_scale:
                tensors["act_per_tensor_scale"] = torch.empty(
                    (), dtype=torch.float32, device=device
                )
            conv3d = ConvRotInt8Tensor.from_storage(tensors, {"group_size": 64, "dtype": dtype})
            assert conv3d.capabilities == WeightCapabilities(
                direct_execution=expected_direct,
                addmm_update=False,
                add_update=False,
                column_sharding=False,
            )

    # ConvRotTrellisTensor: uniform & variable-row, with & without act_per_tensor_scale.
    for variable_rows in (False, True):
        for with_act_scale in (False, True):
            trellis, _ = _make_meta_trellis(
                variable_rows=variable_rows, with_act_scale=with_act_scale
            )
            assert trellis.default_active_type is None
            assert trellis.capabilities == WeightCapabilities(
                direct_execution=True,
                addmm_update=False,
                add_update=False,
                column_sharding=True,
            )
            assert trellis.t().capabilities == WeightCapabilities(direct_execution=False)

    # GgufTensor: storage-only.
    gguf = _make_gguf_matrix(8, 256, device="meta")
    assert gguf.default_active_type is ConvRotInt8Tensor
    assert gguf.capabilities == WeightCapabilities(direct_execution=False)


@pytest.mark.parametrize("cls", [PiperNVFP4Tensor, ConvRotNVFP4Tensor])
@pytest.mark.parametrize("swizzled", [False, True])
@pytest.mark.parametrize("act_quant", [None, "static", "dynamic"])
@pytest.mark.parametrize("with_act_scale", [False, True])
@pytest.mark.parametrize("rows", [128, 0])
def test_capabilities_nvfp4_layout_exact(
    cls: type[PiperNVFP4Tensor],
    swizzled: bool,
    act_quant: str | None,
    with_act_scale: bool,
    rows: int,
) -> None:
    if cls is PiperNVFP4Tensor and not swizzled and act_quant is None and not with_act_scale:
        assert _make_nvfp4_3d_moe().capabilities == WeightCapabilities(direct_execution=False)
    extra_meta = {"group_size": 64} if cls is ConvRotNVFP4Tensor else {}
    scale_shape = (32 if rows else 0, 64) if swizzled else (rows, 16)
    tensors: dict[str, torch.Tensor] = {
        "qdata": torch.empty((rows, 128), dtype=torch.uint8, device="meta"),
        "scale": torch.empty(scale_shape, dtype=torch.float8_e4m3fn, device="meta"),
    }
    if with_act_scale:
        tensors["act_per_tensor_scale"] = torch.empty((), dtype=torch.float32, device="meta")
    w = cls.from_storage(
        tensors,
        {
            "block_size": 16,
            "dtype": torch.bfloat16,
            "is_swizzled_scales": swizzled,
            "act_quant": act_quant,
            "high_first": False,
            **extra_meta,
        },
    )
    if act_quant is None:
        expected_direct = (not with_act_scale) and (swizzled or cls is PiperNVFP4Tensor)
    else:
        expected_direct = swizzled
    expected_update = rows > 0
    assert w.default_active_type is None
    assert w.capabilities == WeightCapabilities(
        direct_execution=expected_direct,
        addmm_update=expected_update,
        add_update=expected_update,
        column_sharding=True,
    )
    if rows > 0:
        assert w.t().capabilities == WeightCapabilities(direct_execution=False)


def test_gguf_tensor_storage_empty_active_and_error_paths_meta() -> None:
    # Canonical group_size selection: 256, 64, 16, and rejection for incompatible width.
    for quant_type, width, expected_group in (
        (GGUFQuantizationType.Q4_K, 512, 256),
        (GGUFQuantizationType.Q8_0, 192, 64),
        (GGUFQuantizationType.Q8_0, 32, 16),
        (GGUFQuantizationType.F16, 48, 16),
        (GGUFQuantizationType.F16, 0, 256),
    ):
        gguf = _make_gguf_matrix(6, width, quant_type=quant_type, device="meta")
        assert gguf.shape == (6, width)
        assert gguf.quant_type is quant_type
        assert gguf.cpu_validated_slots == ()
        gguf.validate_cpu_slots({})

        rebuilt = _assert_zero_copy_storage_round_trip(gguf)
        assert rebuilt.quant_type is quant_type

        # Also accept raw int quant_type in from_storage.
        tensors, metadata = gguf.as_storage()
        from_int = GgufTensor.from_storage(tensors, {**metadata, "quant_type": int(quant_type)})
        assert from_int.quant_type is quant_type

        active_meta = gguf.empty_active(ConvRotInt8Tensor, device="meta")
        assert isinstance(active_meta, ConvRotInt8Tensor)
        assert active_meta.device.type == "meta"
        assert active_meta.shape == (6, width)
        assert active_meta.dtype is gguf.dtype
        assert active_meta.group_size == expected_group
        assert active_meta.act_per_tensor_scale is None

        active_cpu = gguf.empty_active(ConvRotInt8Tensor, device="cpu")
        assert isinstance(active_cpu, ConvRotInt8Tensor)
        assert active_cpu.device.type == "cpu"
        assert active_cpu.group_size == expected_group

    # Incompatible width for ConvRot group_size.
    incompatible = _make_gguf_matrix(4, 20, quant_type=GGUFQuantizationType.F16, device="meta")
    with pytest.raises(ValueError, match="not divisible by any ConvRot group size"):
        incompatible.empty_active(ConvRotInt8Tensor, device="meta")

    # Unsupported target types vs malformed arguments.
    gguf = _make_gguf_matrix(4, 256, device="meta")
    for unsupported in (torch.Tensor, GgufTensor, PiperNVFP4Tensor, ConvRotTrellisTensor):
        with pytest.raises(NotImplementedError):
            gguf.empty_active(unsupported, device="meta")
    with pytest.raises(TypeError):
        gguf.empty_active(int, device="meta")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        gguf.empty_active(ConvRotInt8Tensor, device=123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="invalid device"):
        gguf.empty_active(ConvRotInt8Tensor, device="not_a_real_device")
    with pytest.raises(TypeError):
        gguf.transcode_into("not a tensor")  # type: ignore[arg-type]
    with pytest.raises(NotImplementedError):
        gguf.transcode_into(torch.empty((4, 256), dtype=torch.bfloat16))
    with pytest.raises(NotImplementedError):
        gguf.t()
    with pytest.raises(NotImplementedError):
        F.linear(torch.empty((2, 256), dtype=torch.bfloat16, device="meta"), gguf)

    # Non-contiguous packed canonicalized by from_quantized, rejected by from_storage.
    raw = torch.randint(0, 256, (8, 144), dtype=torch.uint8)[::2]
    assert not raw.is_contiguous()
    with pytest.raises(ValueError, match="contiguous"):
        GgufTensor.from_storage(
            {"packed": raw}, {"quant_type": GGUFQuantizationType.Q4_K, "dtype": torch.bfloat16}
        )
    wrapped = GgufTensor.from_quantized(raw, quant_type=GGUFQuantizationType.Q4_K)
    assert wrapped.packed.is_contiguous()
    assert wrapped.shape == (4, 256)

    # nn.Parameter wrapping works cleanly.
    param = nn.Parameter(wrapped, requires_grad=False)
    assert isinstance(param.data, GgufTensor)


def test_trellis_cpu_slot_validation_meta() -> None:
    uniform, _ = _make_meta_trellis(variable_rows=False, with_act_scale=True)
    assert uniform.cpu_validated_slots == ("row_offsets",)
    assert uniform.act_per_tensor_scale is not None
    uniform.validate_cpu_slots({})
    with pytest.raises(ValueError, match="unexpected CPU slots"):
        uniform.validate_cpu_slots({"row_offsets": torch.arange(0, 9 * 12, 12, dtype=torch.int32)})
    with pytest.raises(TypeError, match="mapping"):
        uniform.validate_cpu_slots([])  # type: ignore[arg-type]

    variable, offsets = _make_meta_trellis(
        variable_rows=True, extra_tail_bytes=37, with_act_scale=True, dtype=torch.float16
    )
    assert offsets is not None
    variable.validate_cpu_slots({"row_offsets": offsets})

    empty_var, empty_offsets = _make_meta_trellis(rows=0, variable_rows=True)
    assert empty_offsets is not None
    empty_var.validate_cpu_slots({"row_offsets": empty_offsets})

    with pytest.raises(ValueError, match="missing CPU slots"):
        variable.validate_cpu_slots({})
    with pytest.raises(ValueError, match="materialized CPU"):
        variable.validate_cpu_slots(
            {"row_offsets": torch.empty((9,), dtype=torch.int32, device="meta")}
        )
    with FakeTensorMode():
        fake_offsets = torch.empty((9,), dtype=torch.int32)
    with pytest.raises(ValueError, match="materialized CPU"):
        variable.validate_cpu_slots({"row_offsets": fake_offsets})
    with pytest.raises(ValueError, match="1-D int32 with shape"):
        variable.validate_cpu_slots({"row_offsets": offsets.to(torch.uint8)})
    with pytest.raises(ValueError, match="1-D int32 with shape"):
        variable.validate_cpu_slots({"row_offsets": offsets[:4]})
    bad_low = offsets.clone()
    bad_low[1:] = bad_low[1:] - 4
    with pytest.raises(ValueError, match="multiples of 4"):
        variable.validate_cpu_slots({"row_offsets": bad_low})
    bad_align = offsets.clone()
    bad_align[1:] = bad_align[1:] + 2
    with pytest.raises(ValueError, match="multiples of 4"):
        variable.validate_cpu_slots({"row_offsets": bad_align})
    short_var, _ = _make_meta_trellis(variable_rows=True, extra_tail_bytes=0)
    with pytest.raises(ValueError, match="shorter than row_offsets requires"):
        short_var.validate_cpu_slots(
            {"row_offsets": torch.arange(0, 9 * 16, 16, dtype=torch.int32)}
        )


def test_trellis_act_scale_and_empty_active_meta() -> None:
    uniform_with, _ = _make_meta_trellis(variable_rows=False, with_act_scale=True)
    uniform_no, _ = _make_meta_trellis(variable_rows=False, with_act_scale=False)
    variable_with, _ = _make_meta_trellis(
        variable_rows=True, with_act_scale=True, dtype=torch.float16
    )
    for src, has_act in ((uniform_with, True), (variable_with, True), (uniform_no, False)):
        active = src.empty_active(ConvRotInt8Tensor, device="meta")
        assert isinstance(active, ConvRotInt8Tensor)
        assert active.shape == src.shape
        assert active.group_size == src.group_size
        assert active.dtype is src.dtype
        assert (active.act_per_tensor_scale is not None) == has_act
        if has_act:
            assert active.act_per_tensor_scale is not None
            assert active.act_per_tensor_scale.shape == ()
            assert active.act_per_tensor_scale.dtype is torch.float32
        with pytest.raises(NotImplementedError):
            src.empty_active(torch.Tensor, device="meta")
        with pytest.raises(NotImplementedError):
            src.empty_active(ConvRotTrellisTensor, device="meta")

    assert variable_with.t().act_per_tensor_scale is variable_with.act_per_tensor_scale
    rebuilt = _assert_zero_copy_storage_round_trip(variable_with)
    assert rebuilt.act_per_tensor_scale is variable_with.act_per_tensor_scale

    int8_w = _make_int8_2d(device="cpu")
    with pytest.raises(NotImplementedError):
        int8_w.empty_active(ConvRotInt8Tensor, device="meta")
    with pytest.raises(NotImplementedError):
        int8_w.empty_active(torch.Tensor, device="meta")
    with pytest.raises(NotImplementedError):
        int8_w.transcode_into(torch.empty_like(int8_w.dequantize()))


def test_row_slice_plan_int8_gguf_and_trellis_meta_and_cpu() -> None:
    for static_act in (False, True):
        int8_w = _make_int8_2d(device="cpu", static_act=static_act)
        meta_w = int8_w.to("meta")
        for start, end in ((0, 0), (5, 5), (32, 32), (0, 12), (7, 25), (0, 32)):
            plan = meta_w.row_slice_plan(start, end)
            assert plan == int8_w.row_slice_plan(start, end)
            sliced = _apply_row_slice_plan(int8_w, plan)
            assert sliced.shape == (end - start, int8_w.shape[1])
            if end > start:
                expected = shard_quantized_weight(int8_w, dim=0, start=start, length=end - start)
                torch.testing.assert_close(
                    sliced.dequantize(), expected.dequantize(), rtol=0, atol=0
                )
            if static_act:
                assert plan.slots["act_per_tensor_scale"] is None
                assert sliced.act_per_tensor_scale is int8_w.act_per_tensor_scale

    gguf_w = _make_gguf_matrix(10, 256, quant_type=GGUFQuantizationType.Q4_K, device="cpu")
    gguf_meta = gguf_w.to("meta")
    for start, end in ((0, 0), (4, 4), (10, 10), (2, 7), (0, 10)):
        plan = gguf_meta.row_slice_plan(start, end)
        assert plan.slots["packed"] == SlotSpan(start * 144, (end - start, 144))
        sliced = _apply_row_slice_plan(gguf_w, plan)
        assert sliced.shape == (end - start, 256)
        assert torch.equal(sliced.packed, gguf_w.packed[start:end])

    act_scale = torch.tensor(0.25, dtype=torch.float32)
    uniform_base = _make_trellis_uniform()
    uniform_t = ConvRotTrellisTensor.from_quantized(
        uniform_base.bitstreams,
        uniform_base.block_scales,
        uniform_base.scale,
        block_size=uniform_base.block_size,
        group_size=uniform_base.group_size,
        logical_dtype=uniform_base.dtype,
        act_per_tensor_scale=act_scale,
    )
    for start, end in ((0, 0), (3, 3), (8, 8), (2, 6), (0, 8)):
        plan = uniform_t.to("meta").row_slice_plan(start, end)
        sliced = _apply_row_slice_plan(uniform_t, plan)
        assert sliced.shape == (end - start, uniform_t.shape[1])
        assert sliced.act_per_tensor_scale is act_scale
        if end > start:
            torch.testing.assert_close(
                sliced.dequantize(), uniform_t.dequantize()[start:end], rtol=0, atol=0
            )

    var_base = _make_trellis_variable_row()
    assert var_base.row_offsets is not None
    padded_bits = torch.cat([var_base.bitstreams, torch.zeros(19, dtype=torch.uint8)])
    var_t = ConvRotTrellisTensor.from_quantized(
        padded_bits,
        var_base.block_scales,
        var_base.scale,
        block_size=var_base.block_size,
        group_size=var_base.group_size,
        logical_dtype=var_base.dtype,
        row_offsets=var_base.row_offsets,
        act_per_tensor_scale=act_scale,
    )
    var_meta = var_t.to("meta")
    for start, end in ((0, 0), (3, 3), (8, 8), (2, 6), (0, 8)):
        plan = var_meta.row_slice_plan(start, end, cpu_slots={"row_offsets": var_base.row_offsets})
        assert plan == var_t.row_slice_plan(start, end)
        sliced = _apply_row_slice_plan(var_t, plan)
        assert sliced.shape == (end - start, var_t.shape[1])
        assert sliced.act_per_tensor_scale is act_scale
        if end > start:
            torch.testing.assert_close(
                sliced.dequantize(), var_t.dequantize()[start:end], rtol=0, atol=0
            )
    full_plan = var_meta.row_slice_plan(0, 8, cpu_slots={"row_offsets": var_base.row_offsets})
    assert full_plan.slots["bitstreams"] == SlotSpan(0, (var_base.bitstreams.numel(),))


@pytest.mark.parametrize("convrot", [False, True])
@pytest.mark.parametrize("swizzled", [False, True])
@pytest.mark.parametrize("flat_scale", [False, True])
def test_row_slice_plan_nvfp4_and_errors(convrot: bool, swizzled: bool, flat_scale: bool) -> None:
    dense = torch.randn(200, 256, dtype=torch.bfloat16) * 0.25
    opts: dict[str, Any] = {
        "compute_per_tensor_scale": True,
        "is_swizzled_scales": swizzled,
        "act_quant": "static" if swizzled else None,
        "act_per_tensor_scale": torch.tensor(0.5) if swizzled else None,
    }
    base_nv: PiperNVFP4Tensor = (
        ConvRotNVFP4Tensor.from_hp(dense, group_size=64, **opts)
        if convrot
        else PiperNVFP4Tensor.from_hp(dense, **opts)
    )
    if flat_scale:
        t_dict, m_dict = base_nv.as_storage()
        base_nv = type(base_nv).from_storage(
            {**t_dict, "scale": t_dict["scale"].reshape(-1)}, m_dict
        )
    meta_nv = base_nv.to("meta")
    intervals = (
        ((0, 0), (128, 128), (5, 5), (0, 128), (128, 200), (0, 200))
        if swizzled
        else ((0, 0), (5, 5), (200, 200), (3, 77), (128, 200), (0, 200))
    )
    for start, end in intervals:
        plan = meta_nv.row_slice_plan(start, end)
        sliced = _apply_row_slice_plan(base_nv, plan)
        assert sliced.shape == (end - start, 256)
        assert sliced.scale.ndim == (1 if flat_scale else 2)
        if end > start:
            torch.testing.assert_close(
                sliced.dequantize(), base_nv.dequantize()[start:end], rtol=0, atol=0
            )
    if swizzled:
        for bad_start, bad_end in ((0, 100), (64, 128), (64, 200), (1, 129)):
            with pytest.raises(NotImplementedError, match="128-row-aligned"):
                meta_nv.row_slice_plan(bad_start, bad_end)


def test_row_slice_plan_rejects_invalid_ranks_transpose_and_bounds() -> None:
    gguf_meta = _make_gguf_matrix(10, 256, device="meta")
    with pytest.raises(NotImplementedError, match="2-D"):
        _make_nvfp4_3d_moe().row_slice_plan(0, 1)
    with pytest.raises(NotImplementedError, match="2-D"):
        _make_int8_conv3d().row_slice_plan(0, 4)
    with pytest.raises(NotImplementedError, match="transposed"):
        _make_int8_2d().t().row_slice_plan(0, 4)
    with pytest.raises(ValueError, match="0 <= start <= end"):
        gguf_meta.row_slice_plan(-1, 2)
    with pytest.raises(ValueError, match="0 <= start <= end"):
        gguf_meta.row_slice_plan(5, 3)
    with pytest.raises(ValueError, match="0 <= start <= end"):
        gguf_meta.row_slice_plan(0, 11)
    with pytest.raises(TypeError, match="concrete integers"):
        gguf_meta.row_slice_plan(True, 2)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
@pytest.mark.parametrize(
    ("quant_type", "width", "expected_group"),
    [
        (GGUFQuantizationType.Q4_K, 512, 256),
        (GGUFQuantizationType.Q8_0, 192, 64),
        (GGUFQuantizationType.Q8_0, 32, 16),
        (GGUFQuantizationType.F16, 64, 64),
    ],
)
def test_gguf_transcode_into_cuda_parity_addresses_and_stream_lifetime(
    quant_type: GGUFQuantizationType,
    width: int,
    expected_group: int,
) -> None:
    src1 = _make_gguf_matrix(16, width, quant_type=quant_type, device="cuda", seed=101)
    src2 = _make_gguf_matrix(16, width, quant_type=quant_type, device="cuda", seed=202)

    target = src1.to("meta").empty_active(ConvRotInt8Tensor, device="cuda")
    assert isinstance(target, ConvRotInt8Tensor)
    assert target.group_size == expected_group
    qdata_ptr = target.qdata.data_ptr()
    scale_ptr = target.scale.data_ptr()

    # Refill 1 on a non-default stream; scratch can be dropped immediately after enqueue.
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        scratch = _make_gguf_matrix(16, width, quant_type=quant_type, device="cuda", seed=101)
        scratch_ref = weakref.ref(scratch.packed)
        scratch.transcode_into(target)
        del scratch
    gc.collect()
    assert scratch_ref() is None
    stream.synchronize()

    assert target.qdata.data_ptr() == qdata_ptr
    assert target.scale.data_ptr() == scale_ptr
    ref1 = src1.empty_active(ConvRotInt8Tensor, device="cuda")
    assert isinstance(ref1, ConvRotInt8Tensor)
    src1.transcode_into(ref1)
    assert torch.equal(target.qdata, ref1.qdata)
    assert torch.equal(target.scale, ref1.scale)

    # Refill 2 preserves addresses and matches a fresh transcode bit-exact.
    ref2 = src2.empty_active(ConvRotInt8Tensor, device="cuda")
    assert isinstance(ref2, ConvRotInt8Tensor)
    src2.transcode_into(ref2)
    src2.transcode_into(target)
    assert target.qdata.data_ptr() == qdata_ptr
    assert target.scale.data_ptr() == scale_ptr
    assert torch.equal(target.qdata, ref2.qdata)
    assert torch.equal(target.scale, ref2.scale)

    # Non-canonical valid group_size is also accepted by transcode_into.
    if width >= 64 and expected_group != 16:
        custom_target = ConvRotInt8Tensor(
            torch.empty((16, width), dtype=torch.int8, device="cuda"),
            torch.empty((16, 1), dtype=torch.float32, device="cuda"),
            16,
            src1.dtype,
        )
        src1.transcode_into(custom_target)
        assert custom_target.group_size == 16
        assert torch.isfinite(custom_target.dequantize()).all()

    # Target with act_per_tensor_scale is rejected before writing.
    target_with_act = ConvRotInt8Tensor(
        torch.full((16, width), 7, dtype=torch.int8, device="cuda"),
        torch.full((16, 1), 3.0, dtype=torch.float32, device="cuda"),
        expected_group,
        src1.dtype,
        act_per_tensor_scale=torch.tensor(0.5, dtype=torch.float32, device="cuda"),
    )
    with pytest.raises(ValueError, match="act_per_tensor_scale"):
        src1.transcode_into(target_with_act)
    assert torch.equal(target_with_act.qdata, torch.full_like(target_with_act.qdata, 7))
    assert torch.equal(target_with_act.scale, torch.full_like(target_with_act.scale, 3.0))


def _build_cuda_trellis(
    seed: int,
    act_val: float,
    *,
    variable_rows: bool,
    with_act_scale: bool,
) -> ConvRotTrellisTensor:
    gen = torch.Generator().manual_seed(seed)
    rows, blocks, block_size, group_size = 16, 4, 16, 16
    block_scales = torch.randint(0x68, 0x98, (rows, blocks), dtype=torch.uint8, generator=gen)
    scale = torch.rand((rows, 1), generator=gen) * 0.05 + 0.01
    act_scale = torch.tensor(act_val, dtype=torch.float32) if with_act_scale else None
    if variable_rows:
        widths = torch.tensor([[8, 12, 16, 12][i % 4] for i in range(rows)], dtype=torch.int32)
        row_offsets = torch.zeros((rows + 1,), dtype=torch.int32)
        row_offsets[1:] = widths.cumsum(dim=0)
        bitstreams = torch.randint(
            0,
            256,
            (int(row_offsets[-1].item()) * blocks,),
            dtype=torch.uint8,
            generator=gen,
        )
    else:
        row_offsets = None
        bitstreams = torch.randint(0, 256, (rows, blocks, 12), dtype=torch.uint8, generator=gen)
    return ConvRotTrellisTensor.from_quantized(
        bitstreams,
        block_scales,
        scale,
        block_size=block_size,
        group_size=group_size,
        logical_dtype=torch.bfloat16,
        row_offsets=row_offsets,
        act_per_tensor_scale=act_scale,
    ).to("cuda")


def _assert_trellis_transcode_rejections(
    src: ConvRotTrellisTensor,
    target: ConvRotInt8Tensor,
    *,
    with_act_scale: bool,
) -> None:
    for group_size, dtype, has_act, pattern in (
        (64, src.dtype, with_act_scale, "group_size mismatch"),
        (src.group_size, torch.float16, with_act_scale, "dtype mismatch"),
        (src.group_size, src.dtype, not with_act_scale, "act_per_tensor_scale"),
    ):
        bad = ConvRotInt8Tensor(
            torch.full_like(target.qdata, 9),
            torch.full_like(target.scale, 2.0),
            group_size,
            dtype,
            act_per_tensor_scale=(
                torch.tensor(1.5, dtype=torch.float32, device="cuda") if has_act else None
            ),
        )
        with pytest.raises(ValueError, match=pattern):
            src.transcode_into(bad)
        assert torch.equal(bad.qdata, torch.full_like(bad.qdata, 9))


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
@pytest.mark.parametrize("variable_rows", [False, True])
@pytest.mark.parametrize("with_act_scale", [False, True])
def test_trellis_transcode_into_cuda_parity_act_scale_and_stream_lifetime(
    variable_rows: bool,
    with_act_scale: bool,
) -> None:
    src1 = _build_cuda_trellis(
        301, 0.25, variable_rows=variable_rows, with_act_scale=with_act_scale
    )
    src2 = _build_cuda_trellis(
        302, 0.75, variable_rows=variable_rows, with_act_scale=with_act_scale
    )

    # Direct F.linear stays allowed on ConvRotTrellisTensor even when act_per_tensor_scale is set.
    x = torch.randn(3, src1.shape[1], device="cuda", dtype=src1.dtype)
    with torch.inference_mode():
        assert F.linear(x, src1).shape == (3, src1.shape[0])

    target = src1.to("meta").empty_active(ConvRotInt8Tensor, device="cuda")
    assert isinstance(target, ConvRotInt8Tensor)
    qdata_ptr = target.qdata.data_ptr()
    scale_ptr = target.scale.data_ptr()
    act_ptr = (
        None if target.act_per_tensor_scale is None else target.act_per_tensor_scale.data_ptr()
    )

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        scratch = _build_cuda_trellis(
            301, 0.25, variable_rows=variable_rows, with_act_scale=with_act_scale
        )
        scratch_ref = weakref.ref(scratch.bitstreams)
        scratch.transcode_into(target)
        del scratch
    gc.collect()
    assert scratch_ref() is None
    stream.synchronize()

    for src, expected_act in ((src1, 0.25), (src2, 0.75)):
        if src is src2:
            src.transcode_into(target)
        ref = src.empty_active(ConvRotInt8Tensor, device="cuda")
        assert isinstance(ref, ConvRotInt8Tensor)
        src.transcode_into(ref)
        assert target.qdata.data_ptr() == qdata_ptr
        assert target.scale.data_ptr() == scale_ptr
        assert torch.equal(target.qdata, ref.qdata)
        assert torch.equal(target.scale, ref.scale)
        if with_act_scale:
            assert target.act_per_tensor_scale is not None
            assert target.act_per_tensor_scale.data_ptr() == act_ptr
            assert target.act_per_tensor_scale.item() == pytest.approx(expected_act)

    _assert_trellis_transcode_rejections(src1, target, with_act_scale=with_act_scale)

    cpu_slots = {"row_offsets": src1.row_offsets.cpu()} if src1.row_offsets is not None else None
    empty_src = _apply_row_slice_plan(src1, src1.row_slice_plan(0, 0, cpu_slots=cpu_slots))
    empty_target = empty_src.empty_active(ConvRotInt8Tensor, device="cuda")
    empty_src.transcode_into(empty_target)
    assert isinstance(empty_target, ConvRotInt8Tensor)
    assert empty_target.shape == (0, src1.shape[1])
    if with_act_scale:
        assert empty_target.act_per_tensor_scale is not None
        assert empty_target.act_per_tensor_scale.item() == pytest.approx(0.25)
