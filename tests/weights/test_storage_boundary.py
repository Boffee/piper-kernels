"""Contract tests for the QuantizedWeight storage boundary and 3-D view dispatch."""

from __future__ import annotations

import gc
import json
import math
import shutil
import subprocess
import sys
import weakref
from collections.abc import Callable
from pathlib import Path

import pytest
import torch
from _accelerators import trellis_encoder_available
from _trellis_fixtures import make_trellis_2d, make_trellis_3d
from torch import nn
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.nn import functional as F  # noqa: N812

import piper_kernels
import piper_kernels.weights as weights_pkg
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


def _make_trellis_uniform_widths() -> ConvRotTrellisTensor:
    return make_trellis_2d(8, 64, block_size=16, group_size=16, bytes_per_block=8, seed=101)


def _make_trellis_variable_row() -> ConvRotTrellisTensor:
    return make_trellis_2d(8, 64, block_size=16, group_size=16, widths=(4, 8, 12, 8), seed=102)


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
        if buf.shape == orig.shape:
            assert buf is orig
        assert buf.data_ptr() == orig.data_ptr()
        restored = getattr(rebuilt, name)
        if restored.shape == buf.shape:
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
        _make_trellis_uniform_widths,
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
        torch.testing.assert_close(offloaded.dequantize(), weight.dequantize(), rtol=0, atol=0)


def test_storage_boundary_meta_template_round_trip() -> None:
    source = _make_int8_2d(static_act=True)
    cpu_tensors, metadata = source.as_storage()
    meta_tensors = {name: torch.empty_like(buf, device="meta") for name, buf in cpu_tensors.items()}
    meta_weight = ConvRotInt8Tensor.from_storage(meta_tensors, metadata)
    assert meta_weight.device.type == "meta"

    dest_tensors = {name: torch.empty_like(buf, device="cpu") for name, buf in meta_tensors.items()}
    for name, dst in dest_tensors.items():
        dst.copy_(cpu_tensors[name])
    materialized = ConvRotInt8Tensor.from_storage(dest_tensors, metadata)
    torch.testing.assert_close(materialized.dequantize(), source.dequantize(), rtol=0, atol=0)


def test_storage_boundary_rejects_invalid_inputs() -> None:
    with pytest.raises(TypeError, match="concrete subclass"):
        QuantizedWeight.from_storage({}, {})

    weight = _make_int8_2d(static_act=True)
    with pytest.raises(NotImplementedError, match="transposed"):
        weight.t().as_storage()

    tensors, metadata = weight.as_storage()

    with pytest.raises(TypeError, match="mapping"):
        ConvRotInt8Tensor.from_storage(list(tensors.items()), metadata)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="mapping"):
        ConvRotInt8Tensor.from_storage(tensors, list(metadata.items()))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="transposed"):
        ConvRotInt8Tensor.from_storage(tensors, {**metadata, "transposed": False})
    with pytest.raises(ValueError, match="missing required tensors"):
        ConvRotInt8Tensor.from_storage({"qdata": tensors["qdata"]}, metadata)
    with pytest.raises(ValueError, match="unexpected tensors"):
        ConvRotInt8Tensor.from_storage({**tensors, "extra": torch.empty(1)}, metadata)
    with pytest.raises(TypeError, match=r"plain torch\.Tensor"):
        ConvRotInt8Tensor.from_storage({**tensors, "qdata": weight}, metadata)
    with pytest.raises(TypeError, match=r"plain torch\.Tensor"):
        ConvRotInt8Tensor.from_storage({**tensors, "act_per_tensor_scale": "bad"}, metadata)  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="missing required metadata"):
        ConvRotInt8Tensor.from_storage(tensors, {"dtype": metadata["dtype"]})
    with pytest.raises(ValueError, match="unexpected metadata"):
        ConvRotInt8Tensor.from_storage(tensors, {**metadata, "unknown": 1})
    with pytest.raises(TypeError, match="must not contain tensors"):
        ConvRotInt8Tensor.from_storage(tensors, {**metadata, "dtype": torch.empty(1)})
    with pytest.raises(ValueError, match="contiguous"):
        ConvRotInt8Tensor.from_storage(
            {**tensors, "qdata": torch.empty(32, 128, dtype=torch.int8)[:, ::2]},
            metadata,
        )
    with pytest.raises(ValueError, match="device"):
        ConvRotInt8Tensor.from_storage(
            {**tensors, "scale": tensors["scale"].to("meta")},
            metadata,
        )
    with pytest.raises(ValueError, match="int8"):
        ConvRotInt8Tensor.from_storage(
            {**tensors, "qdata": tensors["qdata"].to(torch.uint8)},
            metadata,
        )
    with pytest.raises(ValueError, match="scale"):
        ConvRotInt8Tensor.from_storage(
            {**tensors, "scale": torch.ones(16, 1, dtype=torch.float32)},
            metadata,
        )
    with pytest.raises(ValueError, match="divisible"):
        ConvRotInt8Tensor.from_storage(tensors, {**metadata, "group_size": 256})


def test_trellis_storage_boundary_rejects_invalid_inputs() -> None:
    trellis_var = _make_trellis_variable_row()
    t_tensors, t_meta = trellis_var.as_storage()
    strided_bits = torch.empty(t_tensors["bitstreams"].numel() * 2, dtype=torch.uint8)[::2]
    with pytest.raises(ValueError, match="contiguous"):
        ConvRotTrellisTensor.from_storage({**t_tensors, "bitstreams": strided_bits}, t_meta)
    with pytest.raises(ValueError, match="missing required tensors"):
        ConvRotTrellisTensor.from_storage(
            {k: v for k, v in t_tensors.items() if k != "block_scales"}, t_meta
        )
    with pytest.raises(ValueError, match="2-D uint8 tensor"):
        ConvRotTrellisTensor.from_storage(
            {k: v for k, v in t_tensors.items() if k != "row_offsets"}, t_meta
        )
    with pytest.raises(ValueError, match="1-D uint8"):
        ConvRotTrellisTensor.from_storage(
            {**t_tensors, "bitstreams": torch.zeros(8, 4, 8, dtype=torch.uint8)}, t_meta
        )
    with pytest.raises(ValueError, match="byte length must be a multiple of 4"):
        ConvRotTrellisTensor.from_storage(
            {**t_tensors, "bitstreams": t_tensors["bitstreams"][:-1].clone()}, t_meta
        )
    unaligned_bits = torch.zeros(t_tensors["bitstreams"].numel() + 4, dtype=torch.uint8)[
        1 : 1 + t_tensors["bitstreams"].numel()
    ]
    with pytest.raises(ValueError, match="storage offset must be 4-byte aligned"):
        ConvRotTrellisTensor.from_storage({**t_tensors, "bitstreams": unaligned_bits}, t_meta)
    with pytest.raises(ValueError, match="row_offsets"):
        ConvRotTrellisTensor.from_storage(
            {**t_tensors, "row_offsets": torch.ones(9, dtype=torch.uint8)},
            t_meta,
        )


def test_stable_cache_key_covers_flattened_storage_across_formats() -> None:
    int8 = _make_int8_2d(static_act=False)
    trellis_uni = _make_trellis_uniform_widths()
    trellis_var = _make_trellis_variable_row()

    keys = {weight._stable_hash_for_caching() for weight in (int8, trellis_uni, trellis_var)}
    assert len(keys) == 2  # same flattened storage schema for both trellis widths
    for weight in (int8, trellis_uni, trellis_var):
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
    ops_file = package / "ops" / "_linear" / "convrot" / "int8" / "ops.py"
    script = """
import pathlib, sys
sys.path.insert(0, sys.argv[1])
import torch
import piper_kernels
assert pathlib.Path(piper_kernels.__file__).resolve().is_relative_to(
    pathlib.Path(sys.argv[1]).resolve()
)
from piper_kernels.weights import ConvRotInt8Tensor, ConvRotTrellisTensor

weights = (
    ConvRotInt8Tensor.from_quantized(
        torch.zeros(32, 64, dtype=torch.int8),
        torch.ones(32, 1, dtype=torch.float32),
        group_size=16,
        logical_dtype=torch.bfloat16,
    ),
    ConvRotTrellisTensor.from_quantized(
        torch.zeros(8 * 4 * 8, dtype=torch.uint8),
        torch.full((8, 4), 0x80, dtype=torch.uint8),
        torch.ones(8, 1, dtype=torch.float32),
        torch.arange(9, dtype=torch.int32) * 8,
        block_size=16,
        group_size=16,
        logical_dtype=torch.bfloat16,
    ),
)
before = [weight._stable_hash_for_caching() for weight in weights]
ops_file = pathlib.Path(sys.argv[2])
ops_file.write_text(ops_file.read_text(encoding="utf-8") + "\\n", encoding="utf-8")
sys.modules["piper_kernels.weights._dispatch"]._package_source_hash.cache_clear()
after = [weight._stable_hash_for_caching() for weight in weights]
assert len(before) == len(after) == 2
for prev, curr in zip(before, after, strict=True):
    assert curr != prev
"""
    subprocess.run(
        [sys.executable, "-c", script, str(tmp_path), str(ops_file)],
        check=True,
        capture_output=True,
        text=True,
    )


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
def test_storage_boundary_round_trip_and_offload_cuda() -> None:
    torch.manual_seed(29)
    linear_weights: list[QuantizedWeight] = [
        _make_int8_2d(device="cuda", static_act=True),
        _make_trellis_uniform_widths().to("cuda"),
        _make_trellis_variable_row().to("cuda"),
    ]
    if trellis_encoder_available():
        dense_trellis = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16) * 0.2
        trellis_from_hp = ConvRotTrellisTensor.from_hp(dense_trellis, group_size=64, code_bits=4.0)
        var_rates = torch.tensor(
            [3.0 if idx % 2 == 0 else 4.5 for idx in range(64)], dtype=torch.float32
        )
        trellis_var_from_hp = ConvRotTrellisTensor.from_hp(
            dense_trellis, group_size=64, code_bits=var_rates
        )
        linear_weights.extend((trellis_from_hp, trellis_var_from_hp))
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


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
@pytest.mark.parametrize(
    ("requirement", "builder"),
    [
        ("cuda", lambda: _make_int8_2d(device="cuda", static_act=False)),
        ("cuda", lambda: _make_int8_2d(device="cuda", static_act=True)),
        ("cuda", lambda: _make_trellis_uniform_widths().to("cuda")),
        ("cuda", lambda: _make_trellis_variable_row().to("cuda")),
        (
            "trellis_encode",
            lambda: ConvRotTrellisTensor.from_hp(
                torch.randn(64, 128, device="cuda", dtype=torch.bfloat16) * 0.2,
                group_size=64,
                code_bits=4.0,
            ),
        ),
    ],
)
def test_nonfoldable_3d_activation_views_cuda(
    requirement: str, builder: Callable[[], QuantizedWeight]
) -> None:
    if requirement == "trellis_encode" and not trellis_encoder_available():
        pytest.skip("requires NVIDIA SM80+ Trellis encoding support")
    torch.manual_seed(31)
    _assert_nonfoldable_3d_views_match(builder(), compiled=True)


def _apply_slice_plan(
    weight: QuantizedWeight,
    plan: StoragePlan,
    *,
    exact_keys: bool = True,
) -> QuantizedWeight:
    tensors, _ = weight.as_storage()
    if exact_keys:
        assert set(plan.slots) == set(tensors)
    else:
        assert set(plan.slots).issubset(set(tensors))
    sliced: dict[str, torch.Tensor] = {}
    for name, span in plan.slots.items():
        source = tensors[name]
        if span is None:
            sliced[name] = source
        elif isinstance(span, SlotSpan):
            count = math.prod(span.shape)
            sliced[name] = source.reshape(-1).narrow(0, span.offset, count).view(span.shape)
        elif isinstance(span, StridedSlotSpan):
            flat = source.reshape(-1)
            assert span.num_chunks * span.chunk == math.prod(span.shape)
            chunks = [
                flat.narrow(0, span.offset + idx * span.stride, span.chunk)
                for idx in range(span.num_chunks)
            ]
            gathered = torch.cat(chunks, dim=0) if chunks else flat.new_empty((0,))
            sliced[name] = gathered.view(span.shape)
        else:
            assert isinstance(span, GatherSlotSpan)
            flat = source.reshape(-1)
            assert int(span.lengths.sum().item()) == math.prod(span.shape)
            chunks = [
                flat.narrow(0, off, length)
                for off, length in zip(span.offsets.tolist(), span.lengths.tolist(), strict=True)
            ]
            gathered = torch.cat(chunks, dim=0) if chunks else flat.new_empty((0,))
            sliced[name] = gathered.view(span.shape)
    return type(weight).from_storage(sliced, plan.metadata)


def _make_meta_trellis(
    *,
    rows: int = 8,
    blocks: int = 4,
    block_size: int = 16,
    group_size: int = 16,
    widths: tuple[int, ...] = (4, 8, 12, 8),
    extra_tail_bytes: int = 0,
    with_act_scale: bool = False,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[ConvRotTrellisTensor, torch.Tensor]:
    act_scale = torch.empty((), dtype=torch.float32, device="meta") if with_act_scale else None
    block_scales = torch.empty((rows, blocks), dtype=torch.uint8, device="meta")
    scale = torch.empty((rows, 1), dtype=torch.float32, device="meta")
    cpu_widths = torch.tensor(
        [widths[i % len(widths)] for i in range(rows)],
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
    if act_scale is not None:
        tensors["act_per_tensor_scale"] = act_scale
    meta_weight = ConvRotTrellisTensor.from_storage(
        tensors,
        {"block_size": block_size, "group_size": group_size, "dtype": dtype},
    )
    return meta_weight, cpu_offsets


def test_weights_public_contract_exports_and_meta_no_cuda_init() -> None:
    assert set(weights_pkg.__all__) == {
        "ConcatSlotSpan",
        "ConvRotInt8Tensor",
        "ConvRotTrellisTensor",
        "GatherSlotSpan",
        "QuantizedWeight",
        "SUPPORTED_GROUP_SIZES",
        "SUPPORTED_WEIGHT_FORMATS",
        "SliceSpan",
        "SlotSpan",
        "StoragePlan",
        "StorageSlotSpec",
        "StridedSlotSpan",
        "WeightCapabilities",
        "WeightFormatId",
        "WeightMetadataSpec",
        "decode_weight_metadata",
        "encode_weight_metadata",
        "resolve_weight_format",
        "shard_quantized_weight",
        "trellis",
    }

    # Meta-only contract verification (cold-process zero-CUDA-init isolation is verified in
    # tests/triton/test_optional_dependencies.py).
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
    leaf = json.loads(json.dumps(encode_weight_metadata(trellis)))
    spec = decode_weight_metadata(leaf)
    assert spec.weight_type is ConvRotTrellisTensor
    cpu_offsets = torch.arange(0, 5 * 12, 12, dtype=torch.int32)
    trellis.validate_cpu_slots({"row_offsets": cpu_offsets})
    t_plan = trellis.row_slice_plan(1, 3, cpu_slots={"row_offsets": cpu_offsets})
    assert t_plan.slots["act_per_tensor_scale"] is None
    t_active = trellis.empty_active(ConvRotInt8Tensor, device="meta")
    assert isinstance(t_active, ConvRotInt8Tensor)
    assert t_active.act_per_tensor_scale is not None


def test_capabilities_int8_and_trellis_meta_and_cpu() -> None:
    # ConvRotInt8Tensor: 2-D, transposed, and 5-D Conv3D (with/without scale, BF16 vs FP16/FP32).
    for device in ("meta", "cpu"):
        int8_2d = ConvRotInt8Tensor.from_storage(
            {
                "qdata": torch.empty((8, 64), dtype=torch.int8, device=device),
                "scale": torch.empty((8, 1), dtype=torch.float32, device=device),
            },
            {"group_size": 64, "dtype": torch.bfloat16},
        )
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

    # ConvRotTrellisTensor: uniform & mixed widths, with & without act_per_tensor_scale.
    for widths in ((12,), (4, 8, 12, 8)):
        for with_act_scale in (False, True):
            trellis, _ = _make_meta_trellis(widths=widths, with_act_scale=with_act_scale)
            assert trellis.capabilities == WeightCapabilities(
                direct_execution=True,
                addmm_update=False,
                add_update=False,
                column_sharding=True,
            )
            assert trellis.t().capabilities == WeightCapabilities(direct_execution=False)


def test_trellis_cpu_slot_validation_meta() -> None:
    variable, offsets = _make_meta_trellis(
        extra_tail_bytes=36, with_act_scale=True, dtype=torch.float16
    )
    assert variable.cpu_validated_slots == ("row_offsets", "slot_offsets")
    assert variable.act_per_tensor_scale is not None
    variable.validate_cpu_slots({"row_offsets": offsets})

    with pytest.raises(TypeError, match="mapping"):
        variable.validate_cpu_slots([])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unexpected CPU slots"):
        variable.validate_cpu_slots({"row_offsets": offsets, "extra": offsets})

    empty_var, empty_offsets = _make_meta_trellis(rows=0)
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
    short_var, _ = _make_meta_trellis(extra_tail_bytes=0)
    with pytest.raises(ValueError, match="shorter than row_offsets requires"):
        short_var.validate_cpu_slots(
            {"row_offsets": torch.arange(0, 9 * 12, 12, dtype=torch.int32)}
        )


def test_trellis_act_scale_and_empty_active_meta() -> None:
    uniform_with, _ = _make_meta_trellis(widths=(12,), with_act_scale=True)
    uniform_no, _ = _make_meta_trellis(widths=(12,), with_act_scale=False)
    variable_with, _ = _make_meta_trellis(with_act_scale=True, dtype=torch.float16)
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
    with pytest.raises(TypeError):
        uniform_with.empty_active(int, device="meta")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        uniform_with.empty_active(ConvRotInt8Tensor, device=123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="invalid device"):
        uniform_with.empty_active(ConvRotInt8Tensor, device="not_a_real_device")
    with pytest.raises(TypeError):
        uniform_with.transcode_into("not a tensor")  # type: ignore[arg-type]
    with pytest.raises(NotImplementedError):
        uniform_with.transcode_into(torch.empty(uniform_with.shape, dtype=uniform_with.dtype))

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


def test_row_slice_plan_int8_and_trellis_meta_and_cpu() -> None:
    for static_act in (False, True):
        int8_w = _make_int8_2d(device="cpu", static_act=static_act)
        meta_w = int8_w.to("meta")
        for start, end in ((0, 0), (5, 5), (32, 32), (0, 12), (7, 25), (0, 32)):
            plan = meta_w.row_slice_plan(start, end)
            assert plan == int8_w.row_slice_plan(start, end)
            sliced = _apply_slice_plan(int8_w, plan)
            assert sliced.shape == (end - start, int8_w.shape[1])
            if end > start:
                expected = shard_quantized_weight(int8_w, dim=0, start=start, length=end - start)
                torch.testing.assert_close(
                    sliced.dequantize(), expected.dequantize(), rtol=0, atol=0
                )
            if static_act:
                assert plan.slots["act_per_tensor_scale"] is None
                assert sliced.act_per_tensor_scale is int8_w.act_per_tensor_scale

    act_scale = torch.tensor(0.25, dtype=torch.float32)
    var_base = _make_trellis_variable_row()
    padded_bits = torch.cat([var_base.bitstreams, torch.zeros(20, dtype=torch.uint8)])
    var_t = ConvRotTrellisTensor.from_quantized(
        padded_bits,
        var_base.block_scales,
        var_base.scale,
        var_base.row_offsets,
        block_size=var_base.block_size,
        group_size=var_base.group_size,
        logical_dtype=var_base.dtype,
        act_per_tensor_scale=act_scale,
    )
    var_meta = var_t.to("meta")
    for start, end in ((0, 0), (3, 3), (8, 8), (2, 6), (0, 8)):
        plan = var_meta.row_slice_plan(start, end, cpu_slots={"row_offsets": var_base.row_offsets})
        assert plan == var_t.row_slice_plan(start, end)
        sliced = _apply_slice_plan(var_t, plan)
        assert sliced.shape == (end - start, var_t.shape[1])
        assert sliced.act_per_tensor_scale is act_scale
        if end > start:
            torch.testing.assert_close(
                sliced.dequantize(), var_t.dequantize()[start:end], rtol=0, atol=0
            )
    full_plan = var_meta.row_slice_plan(0, 8, cpu_slots={"row_offsets": var_base.row_offsets})
    assert full_plan.slots["bitstreams"] == SlotSpan(0, (var_base.bitstreams.numel(),))


def test_row_slice_plan_rejects_invalid_ranks_transpose_and_bounds() -> None:
    int8_meta = _make_int8_2d().to("meta")
    with pytest.raises(NotImplementedError, match="2-D"):
        _make_int8_conv3d().row_slice_plan(0, 4)
    with pytest.raises(NotImplementedError, match="transposed"):
        _make_int8_2d().t().row_slice_plan(0, 4)
    with pytest.raises(ValueError, match="0 <= start <= end"):
        int8_meta.row_slice_plan(-1, 2)
    with pytest.raises(ValueError, match="0 <= start <= end"):
        int8_meta.row_slice_plan(5, 3)
    with pytest.raises(ValueError, match="0 <= start <= end"):
        int8_meta.row_slice_plan(0, 33)
    with pytest.raises(TypeError, match="concrete integers"):
        int8_meta.row_slice_plan(True, 2)


def test_col_slice_plan_int8_meta_and_cpu() -> None:
    for static_act in (False, True):
        int8_w = _make_int8_2d(device="cpu", static_act=static_act)
        meta_w = int8_w.to("meta")
        for start, end in ((0, 0), (16, 16), (64, 64), (0, 32), (16, 48), (32, 64), (0, 64)):
            plan = meta_w.col_slice_plan(start, end)
            assert plan == int8_w.col_slice_plan(start, end)
            assert plan.slots["scale"] is None
            if start == end or (start == 0 and end == 64):
                assert isinstance(plan.slots["qdata"], SlotSpan)
            else:
                assert plan.slots["qdata"] == StridedSlotSpan(
                    offset=start,
                    chunk=end - start,
                    stride=64,
                    num_chunks=32,
                    shape=(32, end - start),
                )
            sliced = _apply_slice_plan(int8_w, plan)
            assert sliced.shape == (32, end - start)
            assert sliced.scale is int8_w.scale
            if end > start:
                expected = shard_quantized_weight(int8_w, dim=1, start=start, length=end - start)
                torch.testing.assert_close(
                    sliced.dequantize(), expected.dequantize(), rtol=0, atol=0
                )
            if static_act:
                assert plan.slots["act_per_tensor_scale"] is None
                assert sliced.act_per_tensor_scale is int8_w.act_per_tensor_scale

    # Single-row and zero-row ConvRotInt8Tensor collapse to contiguous SlotSpan.
    int8_one = shard_quantized_weight(_make_int8_2d(device="cpu"), dim=0, start=0, length=1)
    one_plan = int8_one.to("meta").col_slice_plan(16, 48)
    assert one_plan.slots["qdata"] == SlotSpan(16, (1, 32))
    torch.testing.assert_close(
        _apply_slice_plan(int8_one, one_plan).dequantize(),
        shard_quantized_weight(int8_one, dim=1, start=16, length=32).dequantize(),
        rtol=0,
        atol=0,
    )
    int8_zero = ConvRotInt8Tensor.from_quantized(
        torch.empty((0, 64), dtype=torch.int8),
        torch.empty((0, 1), dtype=torch.float32),
        group_size=16,
    )
    assert int8_zero.to("meta").col_slice_plan(16, 48).slots["qdata"] == SlotSpan(0, (0, 32))


def test_col_slice_plan_trellis_variable_row_meta_and_cpu() -> None:
    act_scale = torch.tensor(0.25, dtype=torch.float32)
    var_base = _make_trellis_variable_row()
    padded_bits = torch.cat([var_base.bitstreams, torch.zeros(20, dtype=torch.uint8)])
    var_t = ConvRotTrellisTensor.from_quantized(
        padded_bits,
        var_base.block_scales,
        var_base.scale,
        var_base.row_offsets,
        block_size=var_base.block_size,
        group_size=var_base.group_size,
        logical_dtype=var_base.dtype,
        act_per_tensor_scale=act_scale,
    )
    var_meta = var_t.to("meta")
    for start, end in ((0, 0), (16, 16), (64, 64), (0, 32), (16, 48), (32, 64), (0, 64)):
        plan = var_meta.col_slice_plan(start, end, cpu_slots={"row_offsets": var_base.row_offsets})
        assert plan == var_t.col_slice_plan(start, end)
        assert plan.slots["scale"] is None
        assert plan.slots["row_offsets"] is None
        assert plan.slots["act_per_tensor_scale"] is None
        if start == end or (start == 0 and end == 64):
            assert isinstance(plan.slots["bitstreams"], SlotSpan)
        else:
            assert isinstance(plan.slots["bitstreams"], GatherSlotSpan)
        sliced = _apply_slice_plan(var_t, plan)
        assert sliced.shape == (8, end - start)
        assert sliced.scale is var_t.scale
        assert sliced.row_offsets is var_t.row_offsets
        assert sliced.act_per_tensor_scale is act_scale
        if end > start:
            expected = shard_quantized_weight(var_t, dim=1, start=start, length=end - start)
            torch.testing.assert_close(sliced.dequantize(), expected.dequantize(), rtol=0, atol=0)
    full_plan = var_meta.col_slice_plan(0, 64, cpu_slots={"row_offsets": var_base.row_offsets})
    assert full_plan.slots["bitstreams"] == SlotSpan(0, (var_base.bitstreams.numel(),))

    # Variable-row Trellis with uniform row widths simplifies to StridedSlotSpan.
    uni_offsets = torch.arange(0, 9 * 12, 12, dtype=torch.int32)
    uni_var = ConvRotTrellisTensor.from_quantized(
        torch.randint(0, 256, (8 * 4 * 12,), dtype=torch.uint8),
        var_base.block_scales,
        var_base.scale,
        uni_offsets,
        block_size=16,
        group_size=16,
    )
    uni_plan = uni_var.to("meta").col_slice_plan(16, 48, cpu_slots={"row_offsets": uni_offsets})
    assert uni_plan.slots["bitstreams"] == StridedSlotSpan(
        offset=12, chunk=24, stride=48, num_chunks=8, shape=(8 * 24,)
    )
    torch.testing.assert_close(
        _apply_slice_plan(uni_var, uni_plan).dequantize(),
        shard_quantized_weight(uni_var, dim=1, start=16, length=32).dequantize(),
        rtol=0,
        atol=0,
    )

    # Variable-row Trellis with nonzero base offset and single-row collapse.
    shifted_offsets = var_base.row_offsets + 40
    shifted_var = ConvRotTrellisTensor.from_quantized(
        var_base.bitstreams,
        var_base.block_scales,
        var_base.scale,
        shifted_offsets,
        block_size=16,
        group_size=16,
    )
    shifted_plan = shifted_var.to("meta").col_slice_plan(
        16, 48, cpu_slots={"row_offsets": shifted_offsets}
    )
    torch.testing.assert_close(
        _apply_slice_plan(shifted_var, shifted_plan).dequantize(),
        shard_quantized_weight(var_base, dim=1, start=16, length=32).dequantize(),
        rtol=0,
        atol=0,
    )
    one_var = shard_quantized_weight(var_base, dim=0, start=0, length=1)
    one_var_plan = one_var.to("meta").col_slice_plan(
        16, 48, cpu_slots={"row_offsets": one_var.row_offsets}
    )
    assert isinstance(one_var_plan.slots["bitstreams"], SlotSpan)
    torch.testing.assert_close(
        _apply_slice_plan(one_var, one_var_plan).dequantize(),
        shard_quantized_weight(one_var, dim=1, start=16, length=32).dequantize(),
        rtol=0,
        atol=0,
    )


def test_col_slice_plan_rejects_unsupported_formats_alignment_and_bounds() -> None:
    int8_meta = _make_int8_2d(device="cpu").to("meta")

    class _NoColSliceWeight(QuantizedWeight):
        def __new__(cls) -> _NoColSliceWeight:
            return torch.Tensor._make_wrapper_subclass(
                cls, (10, 256), dtype=torch.bfloat16, device="meta", requires_grad=False
            )

    with pytest.raises(NotImplementedError, match="column slicing"):
        _NoColSliceWeight().col_slice_plan(0, 128)
    with pytest.raises(NotImplementedError, match="2-D"):
        _make_int8_conv3d().col_slice_plan(0, 64)
    with pytest.raises(NotImplementedError, match="transposed"):
        _make_int8_2d().t().col_slice_plan(0, 16)
    with pytest.raises(ValueError, match="0 <= start <= end"):
        int8_meta.col_slice_plan(-16, 16)
    with pytest.raises(ValueError, match="0 <= start <= end"):
        int8_meta.col_slice_plan(32, 16)
    with pytest.raises(ValueError, match="0 <= start <= end"):
        int8_meta.col_slice_plan(0, 80)
    with pytest.raises(TypeError, match="concrete integers"):
        int8_meta.col_slice_plan(True, 16)
    with pytest.raises(ValueError, match="align to 16"):
        int8_meta.col_slice_plan(8, 24)
    with pytest.raises(ValueError, match="align to 16"):
        int8_meta.col_slice_plan(0, 24)

    # Trellis block_size alignment (block_size=32 > group_size=16).
    b32_offsets = torch.arange(5, dtype=torch.int32) * 16
    trellis_b32 = ConvRotTrellisTensor.from_quantized(
        torch.randint(0, 256, (4 * 4 * 16,), dtype=torch.uint8),
        torch.full((4, 4), 0x80, dtype=torch.uint8),
        torch.ones((4, 1), dtype=torch.float32) * 0.05,
        b32_offsets,
        block_size=32,
        group_size=16,
    )
    with pytest.raises(ValueError, match="block_size 32"):
        trellis_b32.to("meta").col_slice_plan(16, 48, cpu_slots={"row_offsets": b32_offsets})
    with pytest.raises(ValueError, match="block_size 32"):
        trellis_b32.to("meta").col_slice_plan(0, 48, cpu_slots={"row_offsets": b32_offsets})

    # Variable-row Trellis on meta requires cpu_slots={"row_offsets": ...}.
    var_meta = _make_trellis_variable_row().to("meta")
    with pytest.raises(ValueError, match="missing CPU slots"):
        var_meta.col_slice_plan(16, 48)


def _build_cuda_trellis(
    seed: int,
    act_val: float,
    *,
    widths: tuple[int, ...],
    with_act_scale: bool,
) -> ConvRotTrellisTensor:
    act_scale = torch.tensor(act_val, dtype=torch.float32) if with_act_scale else None
    return make_trellis_2d(
        16,
        64,
        block_size=16,
        group_size=16,
        widths=widths,
        device="cuda",
        act_per_tensor_scale=act_scale,
        seed=seed,
    )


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
@pytest.mark.parametrize("widths", [(12,), (4, 8, 12, 8)])
@pytest.mark.parametrize("with_act_scale", [False, True])
def test_trellis_transcode_into_cuda_parity_act_scale_and_stream_lifetime(
    widths: tuple[int, ...],
    with_act_scale: bool,
) -> None:
    src1 = _build_cuda_trellis(301, 0.25, widths=widths, with_act_scale=with_act_scale)
    src2 = _build_cuda_trellis(302, 0.75, widths=widths, with_act_scale=with_act_scale)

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
        scratch = _build_cuda_trellis(301, 0.25, widths=widths, with_act_scale=with_act_scale)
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
    empty_src = _apply_slice_plan(src1, src1.row_slice_plan(0, 0, cpu_slots=cpu_slots))
    empty_target = empty_src.empty_active(ConvRotInt8Tensor, device="cuda")
    empty_src.transcode_into(empty_target)
    assert isinstance(empty_target, ConvRotInt8Tensor)
    assert empty_target.shape == (0, src1.shape[1])
    if with_act_scale:
        assert empty_target.act_per_tensor_scale is not None
        assert empty_target.act_per_tensor_scale.item() == pytest.approx(0.25)


# ---------------------------------------------------------------------------
# 3-D stacked QuantizedWeight, split-arena from_storage, and validate_cpu_slots contracts
# ---------------------------------------------------------------------------


def _make_int8_3d(
    num_slots: int = 3,
    out_features: int = 16,
    in_features: int = 64,
    *,
    group_size: int = 16,
    dtype: torch.dtype = torch.bfloat16,
    device: str = "cpu",
) -> ConvRotInt8Tensor:
    gen = torch.Generator().manual_seed(401)
    dense = torch.randn((num_slots, out_features, in_features), generator=gen, dtype=dtype) * 0.25
    return ConvRotInt8Tensor.from_hp(dense.to(device), group_size=group_size)


def _make_trellis_3d(
    num_slots: int = 3,
    out_features: int = 8,
    blocks: int = 4,
    *,
    block_size: int = 16,
    group_size: int = 16,
    widths_per_slot: tuple[tuple[int, ...], ...] = (
        (4, 8, 12, 8),
        (8, 12, 4, 8),
        (12, 4, 8, 12),
    ),
    dtype: torch.dtype = torch.bfloat16,
    device: str = "cpu",
) -> ConvRotTrellisTensor:
    return make_trellis_3d(
        num_slots,
        out_features,
        blocks * block_size,
        block_size=block_size,
        group_size=group_size,
        widths_per_slot=widths_per_slot,
        dtype=dtype,
        device=device,
    )


def _slab_view(
    slab: torch.Tensor,
    byte_offset: int,
    dtype: torch.dtype,
    slot_shape: tuple[int, ...],
) -> torch.Tensor:
    num_slots, record_stride = int(slab.shape[0]), int(slab.shape[1])
    elem_bytes = dtype.itemsize
    inner_strides = [1] * len(slot_shape)
    running = 1
    for idx in range(len(slot_shape) - 1, -1, -1):
        inner_strides[idx] = running
        running *= slot_shape[idx]
    flat = slab.reshape(-1).view(dtype)
    base = flat.storage_offset()
    offset = base + (byte_offset // elem_bytes) if num_slots > 0 and running > 0 else base
    return flat.as_strided(
        (num_slots, *slot_shape), (record_stride // elem_bytes, *inner_strides), offset
    )


def _pack_int8_slab(
    weight: ConvRotInt8Tensor,
    *,
    pad_between: int = 16,
    pad_tail: int = 12,
    leading_pad_rows: int = 0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    num_slots, out_features, in_features = weight.shape
    q_bytes = out_features * in_features
    s_offset = ((q_bytes + pad_between + 3) // 4) * 4
    s_bytes = out_features * 4
    record_stride = ((s_offset + s_bytes + pad_tail + 3) // 4) * 4
    backing = torch.zeros(
        (leading_pad_rows + num_slots, record_stride),
        dtype=torch.uint8,
        device=weight.device,
    )
    slab = backing[leading_pad_rows:]
    for s in range(num_slots):
        slab[s, :q_bytes].copy_(weight.qdata[s].reshape(-1).view(torch.uint8))
        slab[s, s_offset : s_offset + s_bytes].copy_(weight.scale[s].reshape(-1).view(torch.uint8))
    return slab, {
        "qdata": _slab_view(slab, 0, torch.int8, (out_features, in_features)),
        "scale": _slab_view(slab, s_offset, torch.float32, (out_features, 1)),
    }


def _pack_trellis_split_arena(
    weight: ConvRotTrellisTensor,
    *,
    pad_between: int = 16,
    pad_tail: int = 12,
    leading_pad_rows: int = 0,
    arena_leading_pad: int = 0,
    reverse_slot_order: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    assert weight.slot_offsets is not None
    num_slots, out_features, in_features = weight.shape
    blocks = in_features // weight.block_size
    bscale_offset = 0
    bscale_bytes = out_features * blocks
    scale_offset = ((bscale_offset + bscale_bytes + pad_between + 3) // 4) * 4
    scale_bytes = out_features * 4
    row_offset = ((scale_offset + scale_bytes + pad_between + 3) // 4) * 4
    row_bytes = (out_features + 1) * 4
    record_stride = ((row_offset + row_bytes + pad_tail + 3) // 4) * 4
    backing = torch.zeros(
        (leading_pad_rows + num_slots, record_stride),
        dtype=torch.uint8,
        device=weight.device,
    )
    meta_slab = backing[leading_pad_rows:]
    order = list(range(num_slots))
    if reverse_slot_order:
        order.reverse()
    arena_chunks: list[torch.Tensor] = []
    slot_offsets_list = [0] * num_slots
    cursor = 0
    gap = 12
    for s in order:
        start = int(weight.slot_offsets[s].item())
        nbytes = int(weight.row_offsets[s, -1].item()) * blocks
        slot_offsets_list[s] = cursor
        arena_chunks.append(weight.bitstreams[start : start + nbytes].clone())
        arena_chunks.append(torch.full((gap,), 0x5A, dtype=torch.uint8, device=weight.device))
        cursor += nbytes + gap
    for s in range(num_slots):
        meta_slab[s, bscale_offset : bscale_offset + bscale_bytes].copy_(
            weight.block_scales[s].reshape(-1)
        )
        meta_slab[s, scale_offset : scale_offset + scale_bytes].copy_(
            weight.scale[s].reshape(-1).view(torch.uint8)
        )
        meta_slab[s, row_offset : row_offset + row_bytes].copy_(
            weight.row_offsets[s].reshape(-1).view(torch.uint8)
        )
    arena_body = (
        torch.cat(arena_chunks)
        if arena_chunks
        else torch.empty((0,), dtype=torch.uint8, device=weight.device)
    )
    arena_backing = torch.zeros(
        (arena_leading_pad + arena_body.numel(),), dtype=torch.uint8, device=weight.device
    )
    if arena_body.numel() > 0:
        arena_backing[arena_leading_pad:].copy_(arena_body)
    arena = arena_backing[arena_leading_pad:]
    slot_offsets = torch.tensor(slot_offsets_list, dtype=torch.int64, device=weight.device)
    views = {
        "bitstreams": arena,
        "block_scales": _slab_view(meta_slab, bscale_offset, torch.uint8, (out_features, blocks)),
        "scale": _slab_view(meta_slab, scale_offset, torch.float32, (out_features, 1)),
        "row_offsets": _slab_view(meta_slab, row_offset, torch.int32, (out_features + 1,)),
        "slot_offsets": slot_offsets,
    }
    return meta_slab, arena, slot_offsets, views


def test_stacked_3d_int8_and_trellis_storage_round_trip_and_capabilities() -> None:
    int8_3d = _make_int8_3d()
    trellis_3d = _make_trellis_3d()

    for weight in (int8_3d, trellis_3d):
        assert weight.ndim == 3
        assert weight.capabilities == WeightCapabilities(direct_execution=True)
        assert weight.to("meta").capabilities == WeightCapabilities(direct_execution=True)

        rebuilt = _assert_zero_copy_storage_round_trip(weight)
        torch.testing.assert_close(rebuilt.dequantize(), weight.dequantize(), rtol=0, atol=0)
        _assert_zero_copy_storage_round_trip(weight.to("meta"))

    # 3-D ConvRotInt8Tensor.from_hp matches per-slot 2-D from_hp bit-for-bit.
    gen = torch.Generator().manual_seed(412)
    hp = torch.randn((3, 16, 64), generator=gen, dtype=torch.bfloat16) * 0.25
    stacked_hp = ConvRotInt8Tensor.from_hp(hp, group_size=16)
    per_slot = [ConvRotInt8Tensor.from_hp(hp[s], group_size=16) for s in range(3)]
    assert torch.equal(stacked_hp.qdata, torch.stack([w.qdata for w in per_slot]))
    assert torch.equal(stacked_hp.scale, torch.stack([w.scale for w in per_slot]))
    torch.testing.assert_close(
        stacked_hp.dequantize(),
        torch.stack([w.dequantize() for w in per_slot]),
        rtol=0,
        atol=0,
    )

    # 3-D ConvRotTrellisTensor.dequantize matches per-slot 2-D dequantize bit-for-bit.
    assert trellis_3d.slot_offsets is not None
    blocks = trellis_3d.shape[2] // trellis_3d.block_size
    expected_slots = []
    for s in range(trellis_3d.shape[0]):
        start = int(trellis_3d.slot_offsets[s].item())
        nbytes = int(trellis_3d.row_offsets[s, -1].item()) * blocks
        slot_w = ConvRotTrellisTensor.from_quantized(
            trellis_3d.bitstreams[start : start + nbytes],
            trellis_3d.block_scales[s],
            trellis_3d.scale[s],
            trellis_3d.row_offsets[s],
            block_size=trellis_3d.block_size,
            group_size=trellis_3d.group_size,
            logical_dtype=trellis_3d.dtype,
        )
        expected_slots.append(slot_w.dequantize())
    torch.testing.assert_close(trellis_3d.dequantize(), torch.stack(expected_slots), rtol=0, atol=0)

    # 2-D ConvRotTrellisTensor as_storage omits slot_offsets; 3-D includes it.
    assert "slot_offsets" not in _make_trellis_uniform_widths().as_storage()[0]
    assert "slot_offsets" in trellis_3d.as_storage()[0]

    # Empty 0-slot 3-D weights round-trip cleanly.
    empty_int8 = ConvRotInt8Tensor.from_hp(
        torch.empty((0, 16, 64), dtype=torch.bfloat16), group_size=16
    )
    assert empty_int8.shape == (0, 16, 64)
    assert empty_int8.dequantize().shape == (0, 16, 64)
    _assert_zero_copy_storage_round_trip(empty_int8)

    empty_trellis = _make_trellis_3d(num_slots=0)
    assert empty_trellis.shape == (0, 8, 64)
    assert empty_trellis.dequantize().shape == (0, 8, 64)
    _assert_zero_copy_storage_round_trip(empty_trellis)


def test_stacked_3d_slab_and_split_arena_from_storage_and_in_place_mutation() -> None:
    assert QuantizedWeight.variable_storage_slots == ()
    assert ConvRotInt8Tensor.variable_storage_slots == ()
    assert ConvRotTrellisTensor.variable_storage_slots == (("bitstreams", "slot_offsets"),)

    # Outer-strided 3-D INT8 slab (including sliced slab with non-zero storage_offset).
    int8_3d = _make_int8_3d()
    int8_meta = {"group_size": int8_3d.group_size, "dtype": int8_3d.dtype}
    slab, int8_views = _pack_int8_slab(int8_3d, leading_pad_rows=2)
    assert slab.storage_offset() > 0
    wrapped_i8 = ConvRotInt8Tensor.from_storage(int8_views, int8_meta)
    assert wrapped_i8.shape == int8_3d.shape
    assert wrapped_i8.qdata.untyped_storage().data_ptr() == slab.untyped_storage().data_ptr()
    assert wrapped_i8.scale.untyped_storage().data_ptr() == slab.untyped_storage().data_ptr()
    assert not wrapped_i8.qdata.is_contiguous()
    torch.testing.assert_close(wrapped_i8.dequantize(), int8_3d.dequantize(), rtol=0, atol=0)
    _assert_zero_copy_storage_round_trip(wrapped_i8)

    # Mixed 2.0-bpw (width=4), 4.0-bpw (width=8), and 6.0-bpw (width=12) Trellis slots in a
    # split meta_slab + shared 1-D byte arena + caller-owned mutable slot_offsets.
    trellis_3d = _make_trellis_3d(widths_per_slot=((4,), (8,), (12,)))
    t_meta = {
        "block_size": trellis_3d.block_size,
        "group_size": trellis_3d.group_size,
        "dtype": trellis_3d.dtype,
    }
    meta_slab, arena, slot_offsets, t_views = _pack_trellis_split_arena(
        trellis_3d,
        leading_pad_rows=2,
        arena_leading_pad=16,
        reverse_slot_order=True,
    )
    assert meta_slab.storage_offset() > 0
    assert arena.storage_offset() == 16
    wrapped_t = ConvRotTrellisTensor.from_storage(t_views, t_meta)
    assert wrapped_t.shape == trellis_3d.shape
    assert wrapped_t.bitstreams is arena
    assert wrapped_t.slot_offsets is slot_offsets
    for buf in (wrapped_t.block_scales, wrapped_t.scale, wrapped_t.row_offsets):
        assert buf.untyped_storage().data_ptr() == meta_slab.untyped_storage().data_ptr()
    orig_deq = trellis_3d.dequantize()
    torch.testing.assert_close(wrapped_t.dequantize(), orig_deq, rtol=0, atol=0)
    _assert_zero_copy_storage_round_trip(wrapped_t)
    wrapped_t.validate_cpu_slots(
        {"row_offsets": wrapped_t.row_offsets, "slot_offsets": slot_offsets}
    )

    # In-place metadata + slot_offsets swap between 2.0-bpw slot 0 and 6.0-bpw slot 2
    # takes effect immediately without re-wrapping or touching arena bytes.
    row0 = meta_slab[0].clone()
    meta_slab[0].copy_(meta_slab[2])
    meta_slab[2].copy_(row0)
    off0 = slot_offsets[0].clone()
    slot_offsets[0].copy_(slot_offsets[2])
    slot_offsets[2].copy_(off0)
    swapped_deq = wrapped_t.dequantize()
    torch.testing.assert_close(swapped_deq[0], orig_deq[2], rtol=0, atol=0)
    torch.testing.assert_close(swapped_deq[1], orig_deq[1], rtol=0, atol=0)
    torch.testing.assert_close(swapped_deq[2], orig_deq[0], rtol=0, atol=0)

    # Meta tensors, empty 0-slot split arena, and inference_mode identity preservation.
    meta_wrapped = ConvRotTrellisTensor.from_storage(
        {k: v.to("meta") for k, v in t_views.items()}, t_meta
    )
    assert meta_wrapped.device.type == "meta"
    assert meta_wrapped.shape == trellis_3d.shape

    empty_wrapped = ConvRotTrellisTensor.from_storage(
        {k: v[:0] for k, v in t_views.items()}, t_meta
    )
    assert empty_wrapped.shape == (0, 8, 64)
    assert empty_wrapped.dequantize().shape == (0, 8, 64)

    with torch.inference_mode():
        inf_wrapped = ConvRotTrellisTensor.from_storage(t_views, t_meta)
    assert inf_wrapped.slot_offsets is slot_offsets
    assert not inf_wrapped.slot_offsets.is_inference()


def test_trellis_3d_validate_cpu_slots() -> None:
    trellis_3d = _make_trellis_3d()
    assert trellis_3d.slot_offsets is not None
    meta_3d = trellis_3d.to("meta")

    # CPU 3-D validates using self.slot_offsets when omitted, or with explicit cpu_slots.
    trellis_3d.validate_cpu_slots({"row_offsets": trellis_3d.row_offsets})
    trellis_3d.validate_cpu_slots(
        {"row_offsets": trellis_3d.row_offsets, "slot_offsets": trellis_3d.slot_offsets}
    )
    meta_3d.validate_cpu_slots(
        {"row_offsets": trellis_3d.row_offsets, "slot_offsets": trellis_3d.slot_offsets}
    )

    # Single-slot meta weight can validate with row_offsets alone (slot_offsets optional).
    single = _make_trellis_3d(num_slots=1)
    single.to("meta").validate_cpu_slots({"row_offsets": single.row_offsets})

    # Empty 0-slot meta weight validates cleanly.
    empty = _make_trellis_3d(num_slots=0)
    assert empty.slot_offsets is not None
    empty.to("meta").validate_cpu_slots(
        {"row_offsets": empty.row_offsets, "slot_offsets": empty.slot_offsets}
    )

    # Format-agnostic callers passing only {"row_offsets": ...} remain supported, and
    # cls.cpu_validated_slots covers both row_offsets and slot_offsets for 3-D variable weights.
    meta_3d.validate_cpu_slots({"row_offsets": trellis_3d.row_offsets})
    assert type(trellis_3d).cpu_validated_slots == ("row_offsets", "slot_offsets")
    short_meta = ConvRotTrellisTensor.from_quantized(
        torch.empty((4,), dtype=torch.uint8, device="meta"),
        trellis_3d.block_scales.to("meta"),
        trellis_3d.scale.to("meta"),
        trellis_3d.row_offsets.to("meta"),
        block_size=trellis_3d.block_size,
        group_size=trellis_3d.group_size,
        logical_dtype=trellis_3d.dtype,
        slot_offsets=trellis_3d.slot_offsets.to("meta"),
    )
    with pytest.raises(ValueError, match="shorter than row_offsets requires"):
        short_meta.validate_cpu_slots({"row_offsets": trellis_3d.row_offsets})

    # Non-zero slot start row_offsets[:, 0] != 0 rejected.
    bad_start = trellis_3d.row_offsets.clone()
    bad_start[1, :] += 4
    with pytest.raises(ValueError, match="start at 0"):
        meta_3d.validate_cpu_slots(
            {"row_offsets": bad_start, "slot_offsets": trellis_3d.slot_offsets}
        )

    # Out-of-range / non-4-byte-multiple row width rejected.
    bad_width = trellis_3d.row_offsets.clone()
    bad_width[0, 1:] += 2
    with pytest.raises(ValueError, match="multiples of 4"):
        meta_3d.validate_cpu_slots(
            {"row_offsets": bad_width, "slot_offsets": trellis_3d.slot_offsets}
        )

    # Negative / unaligned / out-of-bounds slot_offsets rejected.
    bad_neg = trellis_3d.slot_offsets.clone()
    bad_neg[0] = -4
    with pytest.raises(ValueError, match="slot_offsets"):
        meta_3d.validate_cpu_slots({"row_offsets": trellis_3d.row_offsets, "slot_offsets": bad_neg})

    bad_align = trellis_3d.slot_offsets.clone()
    bad_align[1] += 2
    with pytest.raises(ValueError, match="multiples of 4"):
        meta_3d.validate_cpu_slots(
            {"row_offsets": trellis_3d.row_offsets, "slot_offsets": bad_align}
        )

    # block_size=256 requires 8-byte-aligned slot_offsets (rejects 4B-not-8B offsets).
    trellis_bs256 = _make_trellis_3d(
        num_slots=2,
        out_features=4,
        blocks=2,
        block_size=256,
        group_size=256,
        widths_per_slot=((64, 96, 128, 192), (32, 48, 112, 160)),
    )
    assert trellis_bs256.slot_offsets is not None
    trellis_bs256.validate_cpu_slots(
        {"row_offsets": trellis_bs256.row_offsets, "slot_offsets": trellis_bs256.slot_offsets}
    )
    bad_align_256 = trellis_bs256.slot_offsets.clone()
    bad_align_256[1] -= 4
    with pytest.raises(ValueError, match="multiples of 8"):
        trellis_bs256.validate_cpu_slots(
            {"row_offsets": trellis_bs256.row_offsets, "slot_offsets": bad_align_256}
        )

    bad_overflow = trellis_3d.slot_offsets.clone()
    bad_overflow[-1] = trellis_3d.bitstreams.numel()
    with pytest.raises(ValueError, match="shorter than"):
        meta_3d.validate_cpu_slots(
            {"row_offsets": trellis_3d.row_offsets, "slot_offsets": bad_overflow}
        )

    # Wrong shape/dtype or non-CPU tensor rejected.
    with pytest.raises(ValueError, match="2-D int32"):
        meta_3d.validate_cpu_slots(
            {
                "row_offsets": trellis_3d.row_offsets.to(torch.int64),
                "slot_offsets": trellis_3d.slot_offsets,
            }
        )
    with pytest.raises(ValueError, match="1-D int64"):
        meta_3d.validate_cpu_slots(
            {
                "row_offsets": trellis_3d.row_offsets,
                "slot_offsets": trellis_3d.slot_offsets.to(torch.int32),
            }
        )
    with pytest.raises(ValueError, match="materialized CPU"):
        meta_3d.validate_cpu_slots(
            {
                "row_offsets": trellis_3d.row_offsets.to("meta"),
                "slot_offsets": trellis_3d.slot_offsets,
            }
        )


def test_stacked_3d_rejects_2d_only_operations_and_invalid_options() -> None:
    int8_3d = _make_int8_3d()
    trellis_3d = _make_trellis_3d()
    x = torch.randn((2, 64), dtype=torch.bfloat16)

    for w in (int8_3d, trellis_3d):
        with pytest.raises(NotImplementedError):
            _ = w.t()
        with pytest.raises(NotImplementedError):
            _ = w.mT
        with pytest.raises((NotImplementedError, ValueError)):
            F.linear(x, w)
        with pytest.raises((NotImplementedError, ValueError)):
            F.embedding(torch.tensor([0, 1]), w)
        with pytest.raises(NotImplementedError, match="2-D"):
            w.row_slice_plan(0, 2)
        with pytest.raises(NotImplementedError, match="2-D"):
            w.col_slice_plan(0, 32)
        with pytest.raises(NotImplementedError):
            w.empty_active(ConvRotInt8Tensor, device="meta")
        with pytest.raises(NotImplementedError):
            w.transcode_into(torch.empty((3, 16, 64), dtype=torch.bfloat16))

    with pytest.raises(ValueError, match="2-D"):
        piper_kernels.ops.ffn(x, int8_3d, int8_3d)
    with pytest.raises(ValueError, match="2-D"):
        piper_kernels.ops.ffn(x, trellis_3d, trellis_3d)

    # act_per_tensor_scale rejected on 3-D; slot_offsets rejected on 2-D.
    act_scale = torch.tensor(0.25, dtype=torch.float32)
    with pytest.raises(ValueError, match="act_per_tensor_scale"):
        ConvRotInt8Tensor.from_hp(
            torch.randn((2, 16, 64), dtype=torch.bfloat16),
            group_size=16,
            act_per_tensor_scale=act_scale,
        )
    with pytest.raises(ValueError, match="act_per_tensor_scale"):
        ConvRotTrellisTensor.from_quantized(
            trellis_3d.bitstreams,
            trellis_3d.block_scales,
            trellis_3d.scale,
            trellis_3d.row_offsets,
            block_size=trellis_3d.block_size,
            group_size=trellis_3d.group_size,
            logical_dtype=trellis_3d.dtype,
            slot_offsets=trellis_3d.slot_offsets,
            act_per_tensor_scale=act_scale,
        )
    trellis_2d = _make_trellis_uniform_widths()
    with pytest.raises(ValueError, match="slot_offsets"):
        ConvRotTrellisTensor.from_quantized(
            trellis_2d.bitstreams,
            trellis_2d.block_scales,
            trellis_2d.scale,
            trellis_2d.row_offsets,
            block_size=trellis_2d.block_size,
            group_size=trellis_2d.group_size,
            logical_dtype=trellis_2d.dtype,
            slot_offsets=torch.zeros((1,), dtype=torch.int64),
        )


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
def test_stacked_3d_slab_and_split_arena_gpu_parity() -> None:
    int8_cpu = _make_int8_3d()
    int8_slab_gpu, int8_views_gpu = _pack_int8_slab(int8_cpu.to("cuda"))
    int8_gpu = ConvRotInt8Tensor.from_storage(
        int8_views_gpu,
        {"group_size": int8_cpu.group_size, "dtype": int8_cpu.dtype},
    )
    assert (
        int8_gpu.qdata.untyped_storage().data_ptr()
        == int8_slab_gpu.untyped_storage().data_ptr()
        == int8_gpu.scale.untyped_storage().data_ptr()
    )
    torch.testing.assert_close(int8_gpu.dequantize().cpu(), int8_cpu.dequantize(), rtol=0, atol=0)

    # Split-arena GPU parity + live in-place slot_offsets swap without re-wrapping.
    mixed_cpu = _make_trellis_3d(widths_per_slot=((4,), (8,), (12,)))
    m_gpu, arena_gpu, so_gpu, t_views_gpu = _pack_trellis_split_arena(
        mixed_cpu.to("cuda"),
        reverse_slot_order=True,
    )
    split_gpu = ConvRotTrellisTensor.from_storage(
        t_views_gpu,
        {
            "block_size": mixed_cpu.block_size,
            "group_size": mixed_cpu.group_size,
            "dtype": mixed_cpu.dtype,
        },
    )
    assert split_gpu.bitstreams is arena_gpu
    assert split_gpu.slot_offsets is so_gpu
    orig_mixed_deq = mixed_cpu.dequantize()
    torch.testing.assert_close(split_gpu.dequantize().cpu(), orig_mixed_deq, rtol=0, atol=0)
    split_gpu.validate_cpu_slots(
        {"row_offsets": mixed_cpu.row_offsets, "slot_offsets": so_gpu.cpu()}
    )

    row0 = m_gpu[0].clone()
    m_gpu[0].copy_(m_gpu[2])
    m_gpu[2].copy_(row0)
    off0 = so_gpu[0].clone()
    so_gpu[0].copy_(so_gpu[2])
    so_gpu[2].copy_(off0)
    swapped_gpu_deq = split_gpu.dequantize().cpu()
    torch.testing.assert_close(swapped_gpu_deq[0], orig_mixed_deq[2], rtol=0, atol=0)
    torch.testing.assert_close(swapped_gpu_deq[2], orig_mixed_deq[0], rtol=0, atol=0)


# ---------------------------------------------------------------------------
# Single-weight JSON metadata leaf codec & format registry
# ---------------------------------------------------------------------------


def test_weight_metadata_codec_round_trip_and_storage_handoff() -> None:
    assert SUPPORTED_WEIGHT_FORMATS == ("convrot_int8", "convrot_trellis")
    assert QuantizedWeight.format_id == ""
    assert ConvRotInt8Tensor.format_id == "convrot_int8"
    assert ConvRotTrellisTensor.format_id == "convrot_trellis"
    assert resolve_weight_format("convrot_int8") is ConvRotInt8Tensor
    assert resolve_weight_format("convrot_trellis") is ConvRotTrellisTensor

    samples: tuple[QuantizedWeight, ...] = (
        _make_int8_2d(static_act=False),
        _make_int8_2d(static_act=True),
        _make_int8_conv3d(),
        _make_int8_3d(dtype=torch.float32),
        _make_trellis_uniform_widths(),
        _make_trellis_variable_row(),
        _make_trellis_3d(dtype=torch.float16),
    )
    for weight in samples:
        encoded = encode_weight_metadata(weight)
        assert encoded == encode_weight_metadata(weight.to("meta"))
        round_tripped_json = json.loads(json.dumps(encoded, sort_keys=True))
        spec = decode_weight_metadata(round_tripped_json)

        assert spec.format == type(weight).format_id
        assert spec.weight_type is type(weight)
        assert spec.to_json_dict() == encoded
        assert encode_weight_metadata(spec) == encoded
        assert encode_weight_metadata(spec.weight_type, spec.metadata) == encoded
        assert spec.required_slots == tuple(type(weight).tensor_data_names)
        assert spec.optional_slots == tuple(type(weight).optional_tensor_data_names)
        assert spec.cpu_validated_slots == tuple(type(weight).cpu_validated_slots)
        assert spec.variable_storage_slots == tuple(type(weight).variable_storage_slots)

        # Direct zero-copy handoff into from_storage() without extra conversion.
        tensors, orig_meta = weight.as_storage()
        assert dict(spec.metadata) == orig_meta
        rebuilt = spec.weight_type.from_storage(tensors, spec.metadata)
        assert type(rebuilt) is type(weight)
        assert rebuilt.shape == weight.shape
        assert rebuilt.dtype is weight.dtype
        for name, buf in tensors.items():
            assert getattr(rebuilt, name).data_ptr() == buf.data_ptr()

    # Direct zero-copy handoff into from_storage() for outer-strided slabs & split arenas.
    int8_3d = _make_int8_3d()
    int8_spec = decode_weight_metadata(encode_weight_metadata(int8_3d))
    assert int8_spec.variable_storage_slots == ()
    _, views_i8 = _pack_int8_slab(int8_3d)
    rebuilt_i8 = int8_spec.weight_type.from_storage(views_i8, int8_spec.metadata)
    assert isinstance(rebuilt_i8, ConvRotInt8Tensor)
    torch.testing.assert_close(rebuilt_i8.dequantize(), int8_3d.dequantize(), rtol=0, atol=0)

    trellis_3d = _make_trellis_3d()
    trellis_spec = decode_weight_metadata(encode_weight_metadata(trellis_3d))
    assert trellis_spec.variable_storage_slots == (("bitstreams", "slot_offsets"),)
    _, _, _, views_tr = _pack_trellis_split_arena(trellis_3d)
    rebuilt_split = trellis_spec.weight_type.from_storage(views_tr, trellis_spec.metadata)
    assert isinstance(rebuilt_split, ConvRotTrellisTensor)
    torch.testing.assert_close(rebuilt_split.dequantize(), trellis_3d.dequantize(), rtol=0, atol=0)


def test_weight_metadata_spec_immutable_and_hashable() -> None:
    s1 = decode_weight_metadata({"format": "convrot_int8", "group_size": 64, "dtype": "bfloat16"})
    s2 = WeightMetadataSpec(
        "convrot_int8", ConvRotInt8Tensor, {"group_size": 64, "dtype": torch.bfloat16}
    )
    s3 = decode_weight_metadata(
        {"format": "convrot_trellis", "block_size": 256, "group_size": 64, "dtype": "bfloat16"}
    )
    assert s1 == s2
    assert hash(s1) == hash(s2)
    assert s1 != s3
    buckets = {s1: "int8", s3: "trellis"}
    assert buckets[s2] == "int8"
    with pytest.raises(TypeError):
        s1.metadata["group_size"] = 16  # type: ignore[index]


def test_weight_metadata_codec_rejects_invalid_inputs() -> None:
    with pytest.raises(TypeError, match="format_id must be a str"):
        resolve_weight_format(123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unsupported quantized weight format"):
        resolve_weight_format("nvfp4")

    with pytest.raises(TypeError, match="mapping"):
        decode_weight_metadata("not-a-dict")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="missing required field 'format'"):
        decode_weight_metadata({"group_size": 64, "dtype": "bfloat16"})
    with pytest.raises(ValueError, match="field 'format' must be a str"):
        decode_weight_metadata({"format": 3, "group_size": 64, "dtype": "bfloat16"})
    with pytest.raises(ValueError, match="unsupported quantized weight format"):
        decode_weight_metadata({"format": "int8_tensorwise", "group_size": 64, "dtype": "bfloat16"})
    with pytest.raises(ValueError, match="missing required fields"):
        decode_weight_metadata({"format": "convrot_int8", "group_size": 64})
    with pytest.raises(ValueError, match="unexpected fields"):
        decode_weight_metadata(
            {"format": "convrot_int8", "group_size": 64, "dtype": "bfloat16", "extra": 1}
        )
    with pytest.raises(ValueError, match="must be an int"):
        decode_weight_metadata({"format": "convrot_int8", "group_size": True, "dtype": "bfloat16"})
    with pytest.raises(ValueError, match="group size"):
        decode_weight_metadata({"format": "convrot_int8", "group_size": 32, "dtype": "bfloat16"})
    with pytest.raises(ValueError, match="block_size"):
        decode_weight_metadata(
            {"format": "convrot_trellis", "block_size": 48, "group_size": 64, "dtype": "bfloat16"}
        )
    with pytest.raises(ValueError, match="field 'dtype' must be one of"):
        decode_weight_metadata({"format": "convrot_int8", "group_size": 64, "dtype": "float64"})

    # encode_weight_metadata rejections.
    int8_2d = _make_int8_2d()
    with pytest.raises(NotImplementedError, match="transposed"):
        encode_weight_metadata(int8_2d.t())
    with pytest.raises(ValueError, match="does not accept metadata alongside a QuantizedWeight"):
        encode_weight_metadata(int8_2d, {"group_size": 16, "dtype": torch.bfloat16})
    spec = decode_weight_metadata({"format": "convrot_int8", "group_size": 64, "dtype": "bfloat16"})
    with pytest.raises(ValueError, match="does not accept metadata alongside a WeightMetadataSpec"):
        encode_weight_metadata(spec, {"group_size": 64, "dtype": torch.bfloat16})
    with pytest.raises(ValueError, match="requires metadata"):
        encode_weight_metadata(ConvRotInt8Tensor)
    with pytest.raises(ValueError, match="not a registered"):
        encode_weight_metadata(QuantizedWeight, {})
    with pytest.raises(ValueError, match="field 'dtype' must be one of"):
        encode_weight_metadata(ConvRotInt8Tensor, {"group_size": 64, "dtype": "bfloat16"})
    with pytest.raises(TypeError, match="encode_weight_metadata expects"):
        encode_weight_metadata(torch.empty(2, 2))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="does not match"):
        WeightMetadataSpec(
            "convrot_trellis", ConvRotInt8Tensor, {"group_size": 64, "dtype": torch.bfloat16}
        )


def _make_uniform_trellis_2d(
    *,
    rows: int = 16,
    blocks_per_row: int = 2,
    block_size: int = 64,
    group_size: int = 64,
    bytes_per_block: int = 28,
    dtype: torch.dtype = torch.bfloat16,
    device: str = "cpu",
    with_act_scale: bool = False,
    seed: int = 101,
) -> tuple[ConvRotTrellisTensor, ConvRotTrellisTensor]:
    gen = torch.Generator().manual_seed(seed)
    row_bytes = blocks_per_row * bytes_per_block
    bs_2d = torch.randint(0, 256, (rows, row_bytes), dtype=torch.uint8, generator=gen).to(device)
    bscales = torch.randint(1, 64, (rows, blocks_per_row), dtype=torch.uint8, generator=gen).to(
        device
    )
    scale = (torch.rand((rows, 1), dtype=torch.float32, generator=gen) * 0.05 + 0.01).to(device)
    act_scale = torch.tensor(0.25, dtype=torch.float32, device=device) if with_act_scale else None
    meta = {"block_size": block_size, "group_size": group_size, "dtype": dtype}
    uniform_tensors: dict[str, torch.Tensor] = {
        "bitstreams": bs_2d,
        "block_scales": bscales,
        "scale": scale,
    }
    if act_scale is not None:
        uniform_tensors["act_per_tensor_scale"] = act_scale
    uniform = ConvRotTrellisTensor.from_storage(uniform_tensors, meta)
    row_offsets = torch.arange(rows + 1, dtype=torch.int32, device=device) * bytes_per_block
    var_tensors: dict[str, torch.Tensor] = {
        "bitstreams": bs_2d.reshape(-1),
        "block_scales": bscales,
        "scale": scale,
        "row_offsets": row_offsets,
    }
    if act_scale is not None:
        var_tensors["act_per_tensor_scale"] = act_scale
    variable = ConvRotTrellisTensor.from_storage(var_tensors, meta)
    return uniform, variable


def _pack_uniform_trellis_3d_slab(
    bs_3d: torch.Tensor,
    bscales_3d: torch.Tensor,
    scale_3d: torch.Tensor,
    *,
    align: int = 64,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    num_slots = int(bs_3d.shape[0])
    field_specs = (
        ("scale", scale_3d),
        ("block_scales", bscales_3d),
        ("bitstreams", bs_3d),
    )
    offsets: dict[str, int] = {}
    cursor = align  # Non-zero leading offset to verify storage_offset handling.
    for name, tensor in field_specs:
        offsets[name] = cursor
        slot_nbytes = int(tensor[0].numel() * tensor.element_size())
        cursor = ((cursor + slot_nbytes + align - 1) // align) * align
    record_stride = cursor
    slab = torch.zeros((num_slots, record_stride), dtype=torch.uint8, device=bs_3d.device)
    views: dict[str, torch.Tensor] = {}
    for name, tensor in field_specs:
        off = offsets[name]
        elem_size = tensor.element_size()
        slot_nbytes = int(tensor[0].numel() * elem_size)
        for s in range(num_slots):
            slab[s, off : off + slot_nbytes].copy_(tensor[s].reshape(-1).view(torch.uint8))
        raw = slab.reshape(-1).view(tensor.dtype)
        elem_stride0 = record_stride // elem_size
        inner_shape = tuple(int(d) for d in tensor.shape[1:])
        inner_strides: list[int] = []
        acc = 1
        for dim in reversed(inner_shape):
            inner_strides.append(acc)
            acc *= dim
        inner_strides.reverse()
        views[name] = torch.as_strided(
            raw,
            (num_slots, *inner_shape),
            (elem_stride0, *inner_strides),
            storage_offset=off // elem_size,
        )
    return slab, views


@pytest.mark.parametrize(
    ("block_size", "bytes_per_block"),
    [(64, 28), (64, 32), (256, 80), (256, 112)],
)
def test_trellis_uniform_2d_storage_round_trip_and_slicing_cpu(
    block_size: int,
    bytes_per_block: int,
) -> None:
    uniform, variable = _make_uniform_trellis_2d(
        rows=16,
        blocks_per_row=2,
        block_size=block_size,
        group_size=64,
        bytes_per_block=bytes_per_block,
        with_act_scale=True,
    )
    tensors, meta = uniform.as_storage()
    assert set(tensors) == {"bitstreams", "block_scales", "scale", "act_per_tensor_scale"}
    assert tensors["bitstreams"].shape == (16, 2 * bytes_per_block)
    assert meta == {"block_size": block_size, "group_size": 64, "dtype": torch.bfloat16}
    assert torch.equal(uniform.row_offsets, torch.arange(17, dtype=torch.int32) * bytes_per_block)
    assert "row_offsets" not in _assert_zero_copy_storage_round_trip(uniform).as_storage()[0]
    torch.testing.assert_close(uniform.dequantize(), variable.dequantize(), rtol=0, atol=0)

    # Row-only CPU F.embedding parity.
    indices = torch.tensor([[0, 7, 15, 3]], dtype=torch.int64)
    torch.testing.assert_close(
        F.embedding(indices, uniform), F.embedding(indices, variable), rtol=0, atol=0
    )

    # from_quantized accepts 1-D scale, omitted row_offsets, and non-contiguous bitstreams.
    strided_bs = torch.empty((16, 4 * bytes_per_block), dtype=torch.uint8)[:, ::2]
    strided_bs.copy_(tensors["bitstreams"])
    wrapped = ConvRotTrellisTensor.from_quantized(
        strided_bs,
        tensors["block_scales"],
        tensors["scale"].squeeze(1),
        block_size=block_size,
        group_size=64,
        logical_dtype=torch.bfloat16,
        act_per_tensor_scale=tensors["act_per_tensor_scale"],
    )
    assert "row_offsets" not in wrapped.as_storage()[0]
    torch.testing.assert_close(wrapped.dequantize(), variable.dequantize(), rtol=0, atol=0)

    # O(1) validate_cpu_slots accepts empty dict (zero disk/CPU read).
    uniform.validate_cpu_slots({})
    uniform.validate_cpu_slots({"row_offsets": uniform.row_offsets})

    # Zero-CPU-I/O row_slice_plan and col_slice_plan preserve uniform storage.
    row_plan = uniform.row_slice_plan(3, 11)
    assert "row_offsets" not in row_plan.slots
    sliced_rows = _apply_slice_plan(uniform, row_plan)
    assert "row_offsets" not in sliced_rows.as_storage()[0]
    torch.testing.assert_close(
        sliced_rows.dequantize(), variable.dequantize()[3:11], rtol=0, atol=0
    )

    col_plan = uniform.col_slice_plan(block_size, 2 * block_size)
    assert "row_offsets" not in col_plan.slots
    sliced_cols = _apply_slice_plan(uniform, col_plan)
    assert "row_offsets" not in sliced_cols.as_storage()[0]
    torch.testing.assert_close(
        sliced_cols.dequantize(),
        variable.dequantize()[:, block_size : 2 * block_size],
        rtol=0,
        atol=0,
    )

    # shard_quantized_weight preserves uniform storage without row_offsets CPU sync.
    row_shard = shard_quantized_weight(uniform, dim=0, start=4, length=7)
    assert "row_offsets" not in row_shard.as_storage()[0]
    torch.testing.assert_close(row_shard.dequantize(), variable.dequantize()[4:11], rtol=0, atol=0)

    col_shard = shard_quantized_weight(uniform, dim=1, start=block_size, length=block_size)
    assert "row_offsets" not in col_shard.as_storage()[0]
    torch.testing.assert_close(
        col_shard.dequantize(),
        variable.dequantize()[:, block_size : 2 * block_size],
        rtol=0,
        atol=0,
    )

    empty_col_plan = uniform.col_slice_plan(0, 0)
    empty_col = _apply_slice_plan(uniform, empty_col_plan)
    assert empty_col.shape == (16, 0)
    _assert_zero_copy_storage_round_trip(empty_col)

    # Meta, FakeTensor, .to(dtype=...), .detach(), .t() preserve uniform export.
    meta_tensors = {k: torch.empty_like(v, device="meta") for k, v in tensors.items()}
    meta_uniform = ConvRotTrellisTensor.from_storage(meta_tensors, meta)
    assert "row_offsets" not in meta_uniform.as_storage()[0]
    assert shard_quantized_weight(meta_uniform, dim=0, start=2, length=4).shape == (
        4,
        2 * block_size,
    )
    with FakeTensorMode() as fake_mode:
        fake_tensors = {k: fake_mode.from_tensor(v) for k, v in tensors.items()}
        fake_uniform = ConvRotTrellisTensor.from_storage(fake_tensors, meta)
        assert "row_offsets" not in fake_uniform.as_storage()[0]
        assert fake_uniform.dequantize().shape == uniform.shape
    assert "row_offsets" not in uniform.to(dtype=torch.float16).as_storage()[0]
    assert "row_offsets" not in uniform.detach().as_storage()[0]
    assert "row_offsets" not in uniform.t().t().as_storage()[0]


def test_trellis_uniform_cat_copy_and_empty_shapes_cpu() -> None:
    u_a, v_a = _make_uniform_trellis_2d(rows=8, blocks_per_row=2, bytes_per_block=32, seed=201)
    u_b, v_b = _make_uniform_trellis_2d(rows=12, blocks_per_row=2, bytes_per_block=32, seed=202)
    u_c, v_c = _make_uniform_trellis_2d(rows=6, blocks_per_row=2, bytes_per_block=24, seed=203)

    # Same-rate uniform + uniform stays uniform.
    cat_same = torch.cat([u_a, u_b], dim=0)
    assert isinstance(cat_same, ConvRotTrellisTensor)
    assert "row_offsets" not in cat_same.as_storage()[0]
    torch.testing.assert_close(
        cat_same.dequantize(),
        torch.cat([v_a.dequantize(), v_b.dequantize()], dim=0),
        rtol=0,
        atol=0,
    )

    # Different-rate uniform + uniform degrades cleanly to variable-row.
    cat_mixed = torch.cat([u_a, u_c], dim=0)
    assert isinstance(cat_mixed, ConvRotTrellisTensor)
    assert "row_offsets" in cat_mixed.as_storage()[0]
    torch.testing.assert_close(
        cat_mixed.dequantize(),
        torch.cat([v_a.dequantize(), v_c.dequantize()], dim=0),
        rtol=0,
        atol=0,
    )

    # Uniform + variable-row degrades cleanly to variable-row.
    cat_uv = torch.cat([u_a, v_b], dim=0)
    assert isinstance(cat_uv, ConvRotTrellisTensor)
    assert "row_offsets" in cat_uv.as_storage()[0]
    torch.testing.assert_close(
        cat_uv.dequantize(),
        torch.cat([v_a.dequantize(), v_b.dequantize()], dim=0),
        rtol=0,
        atol=0,
    )

    # copy_ enforces storage layout match before mutating (protecting detached/dtype aliases)
    # and copies same-rate uniform storage cleanly without touching row_offsets.
    dst = u_a.to(copy=True)
    alias = dst.detach()
    dtype_view = dst.to(dtype=torch.float16)
    orig_deq = dst.dequantize()
    var_widths = torch.tensor([24, 40, 24, 40, 24, 40, 24, 40], dtype=torch.int32)
    var_offsets = torch.zeros(9, dtype=torch.int32)
    var_offsets[1:] = var_widths.cumsum(0)
    var_same_bytes = ConvRotTrellisTensor.from_storage(
        {
            "bitstreams": torch.randint(0, 256, (int(dst.bitstreams.numel()),), dtype=torch.uint8),
            "block_scales": torch.randint(1, 64, (8, 2), dtype=torch.uint8),
            "scale": torch.full((8, 1), 0.02, dtype=torch.float32),
            "row_offsets": var_offsets,
        },
        {"block_size": 64, "group_size": 64, "dtype": torch.bfloat16},
    )
    assert var_same_bytes.shape == dst.shape
    assert var_same_bytes.bitstreams.shape == dst.bitstreams.shape
    with pytest.raises(ValueError, match="storage tensors do not match"):
        dst.copy_(var_same_bytes)
    with pytest.raises(ValueError, match="storage tensors do not match"):
        var_same_bytes.copy_(dst)
    for wrapper in (dst, alias, dtype_view):
        assert "row_offsets" not in wrapper.as_storage()[0]
    torch.testing.assert_close(alias.dequantize(), orig_deq, rtol=0, atol=0)
    u_a2, _ = _make_uniform_trellis_2d(rows=8, blocks_per_row=2, bytes_per_block=32, seed=204)
    dst.copy_(u_a2)
    assert "row_offsets" not in alias.as_storage()[0]
    torch.testing.assert_close(alias.dequantize(), u_a2.dequantize(), rtol=0, atol=0)

    # Empty out=0 and in=0 round-trips.
    empty_rows, _ = _make_uniform_trellis_2d(rows=0, blocks_per_row=2, bytes_per_block=32)
    assert empty_rows.as_storage()[0]["bitstreams"].shape == (0, 64)
    _assert_zero_copy_storage_round_trip(empty_rows)
    empty_rows.validate_cpu_slots({})

    empty_cols, _ = _make_uniform_trellis_2d(rows=8, blocks_per_row=0, bytes_per_block=0)
    assert empty_cols.as_storage()[0]["bitstreams"].shape == (8, 0)
    _assert_zero_copy_storage_round_trip(empty_cols)
    empty_cols.validate_cpu_slots({})


def test_trellis_uniform_preserves_layout_through_flatten_and_fake_tensor() -> None:
    uniform_2d, _ = _make_uniform_trellis_2d(
        rows=16, blocks_per_row=2, block_size=256, bytes_per_block=112, with_act_scale=True
    )
    meta_2d = uniform_2d.as_storage()[1]
    with FakeTensorMode() as fake_mode:
        fake_2d = fake_mode.from_tensor(uniform_2d)
        assert "row_offsets" not in fake_2d.as_storage()[0]
        assert fake_2d.as_storage()[1] == meta_2d
        assert "row_offsets" not in fake_2d.row_slice_plan(2, 6).slots
        assert "row_offsets" not in fake_2d.col_slice_plan(0, 256).slots
    flat_names, flat_attrs = uniform_2d.__tensor_flatten__()
    rebuilt_2d = ConvRotTrellisTensor.__tensor_unflatten__(
        {n: getattr(uniform_2d, n) for n in flat_names}, flat_attrs
    )
    assert "row_offsets" not in rebuilt_2d.as_storage()[0]
    assert rebuilt_2d.as_storage()[1] == meta_2d
    assert "row_offsets" not in rebuilt_2d.row_slice_plan(2, 6).slots
    torch.testing.assert_close(rebuilt_2d.dequantize(), uniform_2d.dequantize(), rtol=0, atol=0)

    # 3-D outer-strided uniform slab also preserves uniform export through flatten & FakeTensor.
    gen = torch.Generator().manual_seed(305)
    bs_3d = torch.randint(0, 256, (3, 8, 224), dtype=torch.uint8, generator=gen)
    bscales_3d = torch.randint(1, 64, (3, 8, 2), dtype=torch.uint8, generator=gen)
    scale_3d = torch.rand((3, 8, 1), dtype=torch.float32, generator=gen) * 0.05 + 0.01
    _, views = _pack_uniform_trellis_3d_slab(bs_3d, bscales_3d, scale_3d)
    uniform_3d = ConvRotTrellisTensor.from_storage(
        views, {"block_size": 256, "group_size": 64, "dtype": torch.bfloat16}
    )
    meta_3d = uniform_3d.as_storage()[1]
    with FakeTensorMode() as fake_mode:
        fake_3d = fake_mode.from_tensor(uniform_3d)
        fake_3d_st, fake_3d_meta = fake_3d.as_storage()
        assert "row_offsets" not in fake_3d_st
        assert "slot_offsets" not in fake_3d_st
        assert fake_3d_st["bitstreams"].shape == (3, 8, 224)
        assert fake_3d_meta == meta_3d
    names_3d, attrs_3d = uniform_3d.__tensor_flatten__()
    rebuilt_3d = ConvRotTrellisTensor.__tensor_unflatten__(
        {n: getattr(uniform_3d, n) for n in names_3d}, attrs_3d
    )
    rebuilt_3d_st, _ = rebuilt_3d.as_storage()
    assert "row_offsets" not in rebuilt_3d_st
    assert "slot_offsets" not in rebuilt_3d_st
    assert rebuilt_3d_st["bitstreams"].stride() == views["bitstreams"].stride()
    torch.testing.assert_close(rebuilt_3d.dequantize(), uniform_3d.dequantize(), rtol=0, atol=0)


@pytest.mark.parametrize(("block_size", "bytes_per_block"), [(64, 28), (256, 112)])
def test_trellis_uniform_3d_contiguous_and_strided_slab_cpu(
    block_size: int,
    bytes_per_block: int,
) -> None:
    gen = torch.Generator().manual_seed(301)
    num_slots, rows, blocks_per_row = 4, 8, 2
    row_bytes = blocks_per_row * bytes_per_block
    bs_3d = torch.randint(0, 256, (num_slots, rows, row_bytes), dtype=torch.uint8, generator=gen)
    bscales_3d = torch.randint(
        1, 64, (num_slots, rows, blocks_per_row), dtype=torch.uint8, generator=gen
    )
    scale_3d = torch.rand((num_slots, rows, 1), dtype=torch.float32, generator=gen) * 0.05 + 0.01
    meta = {"block_size": block_size, "group_size": 64, "dtype": torch.bfloat16}

    # Reference variable-row 3-D weight.
    slot_bytes = rows * row_bytes
    row_off = (
        (torch.arange(rows + 1, dtype=torch.int32) * bytes_per_block)
        .unsqueeze(0)
        .expand(num_slots, -1)
        .contiguous()
    )
    slot_off = torch.arange(num_slots, dtype=torch.int64) * slot_bytes
    ref_3d = ConvRotTrellisTensor.from_storage(
        {
            "bitstreams": bs_3d.reshape(-1),
            "block_scales": bscales_3d,
            "scale": scale_3d,
            "row_offsets": row_off,
            "slot_offsets": slot_off,
        },
        meta,
    )
    ref_deq = ref_3d.dequantize()

    # Contiguous 3-D uniform.
    contig = ConvRotTrellisTensor.from_storage(
        {"bitstreams": bs_3d, "block_scales": bscales_3d, "scale": scale_3d}, meta
    )
    c_tensors, _ = contig.as_storage()
    assert "row_offsets" not in c_tensors
    assert "slot_offsets" not in c_tensors
    assert c_tensors["bitstreams"].shape == (num_slots, rows, row_bytes)
    _assert_zero_copy_storage_round_trip(contig)
    contig.validate_cpu_slots({})
    torch.testing.assert_close(contig.dequantize(), ref_deq, rtol=0, atol=0)

    # Interleaved outer-strided 1-DMA slab (non-zero storage_offset, zero row/slot offsets).
    slab, views = _pack_uniform_trellis_3d_slab(bs_3d, bscales_3d, scale_3d)
    strided = ConvRotTrellisTensor.from_storage(views, meta)
    assert strided.bitstreams.data_ptr() == views["bitstreams"].data_ptr()
    s_tensors, _ = strided.as_storage()
    assert "row_offsets" not in s_tensors
    assert "slot_offsets" not in s_tensors
    assert s_tensors["bitstreams"].shape == views["bitstreams"].shape
    assert s_tensors["bitstreams"].stride() == views["bitstreams"].stride()
    assert s_tensors["bitstreams"].data_ptr() == views["bitstreams"].data_ptr()
    _assert_zero_copy_storage_round_trip(strided)
    strided.validate_cpu_slots({})
    torch.testing.assert_close(strided.dequantize(), ref_deq, rtol=0, atol=0)

    # Live in-place slab slot swap reflects immediately without re-wrapping.
    row0 = slab[0].clone()
    slab[0].copy_(slab[2])
    slab[2].copy_(row0)
    swapped_deq = strided.dequantize()
    torch.testing.assert_close(swapped_deq[0], ref_deq[2], rtol=0, atol=0)
    torch.testing.assert_close(swapped_deq[2], ref_deq[0], rtol=0, atol=0)

    # Uniform 3-D copy_ between contiguous and strided slab restores original values cleanly.
    strided.copy_(contig)
    torch.testing.assert_close(strided.dequantize(), ref_deq, rtol=0, atol=0)

    # Meta and empty 3-D uniform round-trips.
    meta_views = {k: torch.empty_like(v, device="meta") for k, v in c_tensors.items()}
    meta_3d = ConvRotTrellisTensor.from_storage(meta_views, meta)
    assert "row_offsets" not in meta_3d.as_storage()[0]
    empty_3d = ConvRotTrellisTensor.from_storage(
        {
            "bitstreams": torch.empty((0, rows, row_bytes), dtype=torch.uint8),
            "block_scales": torch.empty((0, rows, blocks_per_row), dtype=torch.uint8),
            "scale": torch.empty((0, rows, 1), dtype=torch.float32),
        },
        meta,
    )
    _assert_zero_copy_storage_round_trip(empty_3d)


def test_trellis_uniform_rejects_invalid_inputs() -> None:
    uniform, variable = _make_uniform_trellis_2d(
        rows=8, blocks_per_row=2, block_size=256, bytes_per_block=112
    )
    u_tensors, u_meta = uniform.as_storage()

    # Passing slot_offsets without row_offsets is rejected.
    with pytest.raises(ValueError, match="do not accept slot_offsets"):
        ConvRotTrellisTensor.from_storage(
            {**u_tensors, "slot_offsets": torch.zeros(1, dtype=torch.int64)}, u_meta
        )
    # 2-D bitstreams WITH row_offsets is rejected (variable-row requires 1-D bitstreams).
    with pytest.raises(ValueError, match="1-D uint8"):
        ConvRotTrellisTensor.from_storage({**u_tensors, "row_offsets": uniform.row_offsets}, u_meta)
    # Non-divisible row_bytes rejected.
    with pytest.raises(ValueError, match="divisible by blocks_per_row"):
        ConvRotTrellisTensor.from_storage(
            {**u_tensors, "bitstreams": torch.zeros((8, 223), dtype=torch.uint8)}, u_meta
        )
    # Invalid bytes_per_block (not a valid TrellisLayout rung/step) rejected.
    with pytest.raises(ValueError, match="trellis blocks"):
        ConvRotTrellisTensor.from_storage(
            {**u_tensors, "bitstreams": torch.zeros((8, 2 * 24), dtype=torch.uint8)}, u_meta
        )
    with pytest.raises(ValueError, match="trellis blocks"):
        ConvRotTrellisTensor.from_storage(
            {**u_tensors, "bitstreams": torch.zeros((8, 2 * 256), dtype=torch.uint8)}, u_meta
        )
    # blocks_per_row == 0 with non-zero row_bytes rejected.
    with pytest.raises(ValueError, match="must be 0 when blocks_per_row is 0"):
        ConvRotTrellisTensor.from_storage(
            {
                "bitstreams": torch.zeros((8, 16), dtype=torch.uint8),
                "block_scales": torch.zeros((8, 0), dtype=torch.uint8),
                "scale": torch.ones((8, 1), dtype=torch.float32),
            },
            u_meta,
        )
    # Large uniform meta shells above int32 are valid for disk-backed row planning,
    # but promoting them to variable-row (materialized int32 row_offsets) is rejected.
    huge_rows = (1 << 31) // 112 + 1
    huge_meta = ConvRotTrellisTensor.from_storage(
        {
            "bitstreams": torch.empty((huge_rows, 224), dtype=torch.uint8, device="meta"),
            "block_scales": torch.empty((huge_rows, 2), dtype=torch.uint8, device="meta"),
            "scale": torch.empty((huge_rows, 1), dtype=torch.float32, device="meta"),
        },
        u_meta,
    )
    with pytest.raises(ValueError, match="exceed int32 range"):
        huge_meta.align_storage_layout_plan(variable.to("meta"))
    with pytest.raises(ValueError, match="exceed int32 range"):
        huge_meta.align_storage_layout(variable.to("meta"))
    # Misaligned storage_offset rejected.
    raw = torch.zeros(8 * 224 + 4, dtype=torch.uint8)
    unaligned_2d = raw[1 : 1 + 8 * 224].view(8, 224)
    with pytest.raises(ValueError, match="storage offset must be 4-byte aligned"):
        ConvRotTrellisTensor.from_storage({**u_tensors, "bitstreams": unaligned_2d}, u_meta)
    # Non-contiguous 2-D rejected by from_storage.
    strided_2d = torch.zeros((8, 448), dtype=torch.uint8)[:, ::2]
    with pytest.raises(ValueError, match="contiguous"):
        ConvRotTrellisTensor.from_storage({**u_tensors, "bitstreams": strided_2d}, u_meta)

    # 3-D misaligned outer stride for block_size=256 (requires 8-byte alignment).
    raw_3d = torch.zeros(3 * (8 * 224 + 4), dtype=torch.uint8)
    bad_stride_3d = torch.as_strided(raw_3d, (3, 8, 224), (8 * 224 + 4, 224, 1))
    with pytest.raises(ValueError, match="multiple of 8"):
        ConvRotTrellisTensor.from_storage(
            {
                "bitstreams": bad_stride_3d,
                "block_scales": torch.ones((3, 8, 2), dtype=torch.uint8),
                "scale": torch.ones((3, 8, 1), dtype=torch.float32),
            },
            u_meta,
        )
    # 3-D 1-D bitstreams without row_offsets rejected.
    with pytest.raises(ValueError, match="3-D uint8 tensor"):
        ConvRotTrellisTensor.from_storage(
            {
                "bitstreams": torch.zeros(3 * 8 * 224, dtype=torch.uint8),
                "block_scales": torch.ones((3, 8, 2), dtype=torch.uint8),
                "scale": torch.ones((3, 8, 1), dtype=torch.float32),
            },
            u_meta,
        )


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
def test_trellis_uniform_gpu_2d_linear_embedding_transcode_and_compile() -> None:
    u_2d, v_2d = _make_uniform_trellis_2d(
        rows=64,
        blocks_per_row=2,
        block_size=256,
        group_size=64,
        bytes_per_block=112,
        device="cuda",
        seed=401,
    )
    x = torch.randn(5, 512, device="cuda", dtype=torch.bfloat16) * 0.2
    with torch.inference_mode():
        assert torch.equal(F.linear(x, u_2d), F.linear(x, v_2d))
        idx = torch.tensor([[0, 17, 63]], device="cuda", dtype=torch.int64)
        assert torch.equal(F.embedding(idx, u_2d), F.embedding(idx, v_2d))
        t_u = u_2d.empty_active(ConvRotInt8Tensor, device="cuda")
        t_v = v_2d.empty_active(ConvRotInt8Tensor, device="cuda")
        u_2d.transcode_into(t_u)
        v_2d.transcode_into(t_v)
        assert torch.equal(t_u.qdata, t_v.qdata)
        assert torch.equal(t_u.scale, t_v.scale)
        compiled_linear = torch.compile(F.linear, fullgraph=True, dynamic=True)
        assert torch.equal(compiled_linear(x, u_2d), F.linear(x, v_2d))

    # from_hp scalar code_bits exports uniform storage; per-row tensor exports variable-row.
    if trellis_encoder_available():
        hp_2d = torch.randn(64, 512, device="cuda", dtype=torch.bfloat16) * 0.1
        enc_uniform = ConvRotTrellisTensor.from_hp(hp_2d, group_size=64, code_bits=3.5)
        enc_t, enc_m = enc_uniform.as_storage()
        assert "row_offsets" not in enc_t
        assert enc_t["bitstreams"].shape == (64, 2 * 112)
        rebuilt_enc = ConvRotTrellisTensor.from_storage(enc_t, enc_m)
        assert torch.equal(F.linear(x, rebuilt_enc), F.linear(x, enc_uniform))

        hp_3d = torch.randn(4, 64, 512, device="cuda", dtype=torch.bfloat16) * 0.1
        enc_3d = ConvRotTrellisTensor.from_hp(hp_3d, group_size=64, code_bits=4.0)
        enc_3d_t, _ = enc_3d.as_storage()
        assert "row_offsets" not in enc_3d_t
        assert "slot_offsets" not in enc_3d_t
        assert enc_3d_t["bitstreams"].shape == (4, 64, 2 * 128)

        per_row = torch.full((64,), 3.5, dtype=torch.float32)
        enc_var = ConvRotTrellisTensor.from_hp(hp_2d, group_size=64, code_bits=per_row)
        assert "row_offsets" in enc_var.as_storage()[0]


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
def test_trellis_uniform_gpu_3d_slab_moe_and_compile() -> None:
    from piper_kernels.ops import moe_ffn  # noqa: PLC0415

    gen = torch.Generator().manual_seed(402)
    num_slots, hidden, inter, block_size, bpb = 4, 256, 256, 256, 112
    meta = {"block_size": block_size, "group_size": 64, "dtype": torch.bfloat16}
    gu_bs = torch.randint(
        0, 256, (num_slots, 2 * inter, bpb), dtype=torch.uint8, generator=gen
    ).cuda()
    gu_bscales = torch.randint(
        1, 64, (num_slots, 2 * inter, 1), dtype=torch.uint8, generator=gen
    ).cuda()
    gu_scale = (torch.rand((num_slots, 2 * inter, 1), generator=gen) * 0.05 + 0.01).cuda()
    dn_bs = torch.randint(0, 256, (num_slots, hidden, bpb), dtype=torch.uint8, generator=gen).cuda()
    dn_bscales = torch.randint(
        1, 64, (num_slots, hidden, 1), dtype=torch.uint8, generator=gen
    ).cuda()
    dn_scale = (torch.rand((num_slots, hidden, 1), generator=gen) * 0.05 + 0.01).cuda()

    gu_slab, gu_views = _pack_uniform_trellis_3d_slab(gu_bs, gu_bscales, gu_scale)
    dn_slab, dn_views = _pack_uniform_trellis_3d_slab(dn_bs, dn_bscales, dn_scale)
    gu_u = ConvRotTrellisTensor.from_storage(gu_views, meta)
    dn_u = ConvRotTrellisTensor.from_storage(dn_views, meta)

    gu_ref = ConvRotTrellisTensor.from_storage(
        {
            "bitstreams": gu_bs.reshape(-1),
            "block_scales": gu_bscales,
            "scale": gu_scale,
            "row_offsets": gu_u.row_offsets.clone(),
            "slot_offsets": torch.arange(num_slots, dtype=torch.int64, device="cuda")
            * (2 * inter * bpb),
        },
        meta,
    )
    dn_ref = ConvRotTrellisTensor.from_storage(
        {
            "bitstreams": dn_bs.reshape(-1),
            "block_scales": dn_bscales,
            "scale": dn_scale,
            "row_offsets": dn_u.row_offsets.clone(),
            "slot_offsets": torch.arange(num_slots, dtype=torch.int64, device="cuda")
            * (hidden * bpb),
        },
        meta,
    )

    h = torch.randn(2, hidden, device="cuda", dtype=torch.bfloat16) * 0.1
    topk_ids = torch.tensor([[0, 2], [1, 3]], device="cuda", dtype=torch.int64)
    topk_weights = torch.tensor([[0.6, 0.4], [0.5, 0.5]], device="cuda", dtype=torch.bfloat16)
    with torch.inference_mode():
        ref_out = moe_ffn(h, gu_ref, dn_ref, topk_ids, topk_weights)
        assert torch.equal(moe_ffn(h, gu_u, dn_u, topk_ids, topk_weights), ref_out)
        compiled_moe = torch.compile(moe_ffn, fullgraph=True, dynamic=True)
        assert torch.equal(compiled_moe(h, gu_u, dn_u, topk_ids, topk_weights), ref_out)

        for slab in (gu_slab, dn_slab):
            saved = slab[0].clone()
            slab[0].copy_(slab[2])
            slab[2].copy_(saved)
        swapped_ids = torch.tensor([[2, 0], [1, 3]], device="cuda", dtype=torch.int64)
        assert torch.equal(moe_ffn(h, gu_u, dn_u, swapped_ids, topk_weights), ref_out)


# ---------------------------------------------------------------------------
# 3-D slot-slicing / unbinding and storage-layout alignment contracts (#710)
# ---------------------------------------------------------------------------


def _make_uniform_trellis_3d(
    *,
    num_slots: int = 3,
    rows: int = 8,
    blocks_per_row: int = 2,
    block_size: int = 64,
    group_size: int = 64,
    bytes_per_block: int = 28,
    dtype: torch.dtype = torch.bfloat16,
    device: str = "cpu",
    seed: int = 501,
) -> ConvRotTrellisTensor:
    return make_trellis_3d(
        num_slots,
        rows,
        blocks_per_row * block_size,
        block_size=block_size,
        group_size=group_size,
        bytes_per_block=bytes_per_block,
        uniform_3d=True,
        dtype=dtype,
        device=device,
        seed=seed,
    )


def test_slot_slice_plan_and_unbind_int8_meta_cpu_and_fake() -> None:
    for dtype, group_size in ((torch.bfloat16, 16), (torch.float16, 64)):
        int8_3d = _make_int8_3d(
            num_slots=4, out_features=16, in_features=64, group_size=group_size, dtype=dtype
        )
        meta_3d = int8_3d.to("meta")
        ref_deq = int8_3d.dequantize()

        meta_plans = meta_3d.slot_slice_plans()
        cpu_plans = int8_3d.slot_slice_plans()
        assert meta_plans == cpu_plans
        assert len(meta_plans) == 4
        assert meta_3d.slot_slice_plans(range(1, 3)) == meta_plans[1:3]
        assert meta_3d.slot_slice_plans([3, 0, 3]) == (meta_plans[3], meta_plans[0], meta_plans[3])
        assert meta_3d.slot_slice_plans(()) == ()

        for idx, plan in enumerate(meta_plans):
            assert (plan,) == meta_3d.slot_slice_plans((idx,))
            assert (plan,) == int8_3d.slot_slice_plans((idx,))
            assert plan.slots == {
                "qdata": SlotSpan(idx * 16 * 64, (16, 64)),
                "scale": SlotSpan(idx * 16, (16, 1)),
            }
            slot_w = _apply_slice_plan(int8_3d, plan, exact_keys=False)
            assert isinstance(slot_w, ConvRotInt8Tensor)
            assert slot_w.shape == (16, 64)
            torch.testing.assert_close(slot_w.dequantize(), ref_deq[idx], rtol=0, atol=0)
            _assert_zero_copy_storage_round_trip(slot_w)

        assert isinstance(meta_plans[0].metadata, dict)
        meta_plans[0].metadata["group_size"] = -1
        assert meta_plans[1].metadata["group_size"] == group_size

    with FakeTensorMode():
        fake_3d = ConvRotInt8Tensor.from_storage(
            {
                "qdata": torch.empty((3, 8, 64), dtype=torch.int8),
                "scale": torch.empty((3, 8, 1), dtype=torch.float32),
            },
            {"group_size": 16, "dtype": torch.bfloat16},
        )
        fake_plans = fake_3d.slot_slice_plans()
        assert len(fake_plans) == 3
        assert (fake_plans[2],) == fake_3d.slot_slice_plans((2,))

    empty_slots = ConvRotInt8Tensor.from_hp(
        torch.empty((0, 8, 64), dtype=torch.bfloat16), group_size=16
    )
    assert empty_slots.slot_slice_plans() == ()
    assert empty_slots.to("meta").slot_slice_plans() == ()
    assert empty_slots.slot_slice_plans(range(0)) == ()
    with pytest.raises(ValueError, match="0 <= index < 0"):
        empty_slots.slot_slice_plans((0,))

    for rows, cols in ((0, 64), (8, 0)):
        empty_inner = ConvRotInt8Tensor.from_storage(
            {
                "qdata": torch.empty((3, rows, cols), dtype=torch.int8),
                "scale": torch.empty((3, rows, 1), dtype=torch.float32),
            },
            {"group_size": 16, "dtype": torch.bfloat16},
        )
        for plan in empty_inner.to("meta").slot_slice_plans():
            assert _apply_slice_plan(empty_inner, plan, exact_keys=False).shape == (rows, cols)


def test_slot_slice_plan_and_unbind_trellis_uniform_meta_cpu_and_fake() -> None:
    for block_size, group_size, bpb in ((16, 16, 8), (256, 64, 112)):
        u3d = _make_uniform_trellis_3d(
            num_slots=3,
            rows=8,
            blocks_per_row=2,
            block_size=block_size,
            group_size=group_size,
            bytes_per_block=bpb,
        )
        u3d_meta = u3d.to("meta")
        ref_deq = u3d.dequantize()
        plans = u3d_meta.slot_slice_plans()
        assert plans == u3d.slot_slice_plans()
        assert plans == u3d_meta.slot_slice_plans(cpu_slots={})
        assert len(plans) == 3
        assert u3d_meta.slot_slice_plans(range(2, -1, -1)) == plans[::-1]
        for idx, plan in enumerate(plans):
            assert (plan,) == u3d_meta.slot_slice_plans((idx,))
            assert (plan,) == u3d.slot_slice_plans((idx,))
            assert set(plan.slots) == {"bitstreams", "block_scales", "scale"}
            slot_w = _apply_slice_plan(u3d, plan, exact_keys=False)
            assert isinstance(slot_w, ConvRotTrellisTensor)
            assert slot_w.shape == (8, 2 * block_size)
            slot_storage, _ = slot_w.as_storage()
            assert "row_offsets" not in slot_storage
            assert "slot_offsets" not in slot_storage
            torch.testing.assert_close(slot_w.dequantize(), ref_deq[idx], rtol=0, atol=0)

    with FakeTensorMode():
        fake_u3d = ConvRotTrellisTensor.from_storage(
            {
                "bitstreams": torch.empty((2, 4, 2 * 28), dtype=torch.uint8),
                "block_scales": torch.empty((2, 4, 2), dtype=torch.uint8),
                "scale": torch.empty((2, 4, 1), dtype=torch.float32),
            },
            {"block_size": 64, "group_size": 64, "dtype": torch.bfloat16},
        )
        assert len(fake_u3d.slot_slice_plans()) == 2

    empty_u = _make_uniform_trellis_3d(num_slots=0)
    assert empty_u.to("meta").slot_slice_plans() == ()
    zero_cols_u = _make_uniform_trellis_3d(num_slots=2, rows=4, blocks_per_row=0, bytes_per_block=0)
    for plan in zero_cols_u.to("meta").slot_slice_plans():
        assert _apply_slice_plan(zero_cols_u, plan, exact_keys=False).shape == (4, 0)


def _repack_variable_trellis_with_gaps(
    base_3d: ConvRotTrellisTensor,
    *,
    gap: int,
) -> ConvRotTrellisTensor:
    assert base_3d.slot_offsets is not None
    num_slots = int(base_3d.shape[0])
    blocks = int(base_3d.block_scales.shape[2])
    chunks: list[torch.Tensor] = []
    new_slot_offsets = [0] * num_slots
    cursor = 0
    for s in reversed(range(num_slots)):
        old_off = int(base_3d.slot_offsets[s].item())
        nbytes = int(base_3d.row_offsets[s, -1].item()) * blocks
        new_slot_offsets[s] = cursor
        chunks.append(base_3d.bitstreams[old_off : old_off + nbytes].clone())
        chunks.append(torch.full((gap,), 0xA5, dtype=torch.uint8))
        cursor += nbytes + gap
    chunks.append(torch.zeros((gap,), dtype=torch.uint8))
    return ConvRotTrellisTensor.from_storage(
        {
            "bitstreams": torch.cat(chunks),
            "block_scales": base_3d.block_scales.clone(),
            "scale": base_3d.scale.clone(),
            "row_offsets": base_3d.row_offsets.clone(),
            "slot_offsets": torch.tensor(new_slot_offsets, dtype=torch.int64),
        },
        {
            "block_size": base_3d.block_size,
            "group_size": base_3d.group_size,
            "dtype": base_3d.dtype,
        },
    )


def test_slot_slice_plan_and_unbind_trellis_variable_meta_and_cpu() -> None:
    for block_size, group_size, widths_per_slot, gap in (
        (16, 16, ((4, 8, 12, 8), (12, 4, 8, 4), (8, 8, 12, 12)), 12),
        (256, 256, ((64, 96, 128, 192), (32, 48, 112, 160)), 24),
    ):
        base_3d = _make_trellis_3d(
            num_slots=len(widths_per_slot),
            out_features=4,
            blocks=2,
            block_size=block_size,
            group_size=group_size,
            widths_per_slot=widths_per_slot,
        )
        repacked = _repack_variable_trellis_with_gaps(base_3d, gap=gap)
        repacked_meta = repacked.to("meta")
        storage_cpu, _ = repacked.as_storage()
        generic_cpu_slots = {
            name: storage_cpu[name]
            for name in type(repacked).cpu_validated_slots
            if name in storage_cpu
        }
        assert set(generic_cpu_slots) == {"row_offsets", "slot_offsets"}

        meta_plans = repacked_meta.slot_slice_plans(cpu_slots=generic_cpu_slots)
        assert meta_plans == repacked.slot_slice_plans()
        assert repacked_meta.slot_slice_plans((), cpu_slots=generic_cpu_slots) == ()
        ref_deq = repacked.dequantize()
        for idx, plan in enumerate(meta_plans):
            assert (plan,) == repacked_meta.slot_slice_plans((idx,), cpu_slots=generic_cpu_slots)
            assert (plan,) == repacked.slot_slice_plans((idx,))
            assert set(plan.slots) == {"bitstreams", "block_scales", "scale", "row_offsets"}
            slot_w = _apply_slice_plan(repacked, plan, exact_keys=False)
            assert isinstance(slot_w, ConvRotTrellisTensor)
            assert slot_w.shape == (4, 2 * block_size)
            slot_storage, _ = slot_w.as_storage()
            assert "row_offsets" in slot_storage
            assert "slot_offsets" not in slot_storage
            slot_w.validate_cpu_slots({"row_offsets": slot_w.row_offsets})
            torch.testing.assert_close(slot_w.dequantize(), ref_deq[idx], rtol=0, atol=0)

    empty_v = _make_trellis_3d(num_slots=0)
    assert empty_v.slot_offsets is not None
    assert (
        empty_v.to("meta").slot_slice_plans(
            cpu_slots={"row_offsets": empty_v.row_offsets, "slot_offsets": empty_v.slot_offsets}
        )
        == ()
    )
    assert empty_v.slot_slice_plans() == ()

    zero_rows_v = ConvRotTrellisTensor.from_storage(
        {
            "bitstreams": torch.zeros((16,), dtype=torch.uint8),
            "block_scales": torch.empty((2, 0, 2), dtype=torch.uint8),
            "scale": torch.empty((2, 0, 1), dtype=torch.float32),
            "row_offsets": torch.zeros((2, 1), dtype=torch.int32),
            "slot_offsets": torch.tensor([16, 16], dtype=torch.int64),
        },
        {"block_size": 16, "group_size": 16, "dtype": torch.bfloat16},
    )
    for plan in zero_rows_v.slot_slice_plans():
        assert plan.slots["bitstreams"] == SlotSpan(0, (0,))
        assert _apply_slice_plan(zero_rows_v, plan, exact_keys=False).shape == (0, 32)


def test_slot_slice_plan_rejects_invalid_ranks_and_strided_slabs() -> None:
    class _StubWeight(QuantizedWeight):
        def __new__(cls) -> _StubWeight:
            return torch.Tensor._make_wrapper_subclass(
                cls, (2, 8, 64), dtype=torch.bfloat16, device="meta", requires_grad=False
            )

    stub = _StubWeight()
    with pytest.raises(NotImplementedError, match="3-D slot slicing"):
        stub.slot_slice_plans()
    with pytest.raises(NotImplementedError, match="3-D slot slicing"):
        stub.slot_slice_plans((0,))

    for weight in (
        _make_int8_2d(),
        _make_int8_conv3d(),
        _make_trellis_variable_row(),
        _make_uniform_trellis_2d()[0],
    ):
        with pytest.raises(NotImplementedError, match="3-D"):
            weight.slot_slice_plans()
        with pytest.raises(NotImplementedError, match="3-D"):
            weight.slot_slice_plans((0,))

    int8_3d = _make_int8_3d()
    _, int8_views = _pack_int8_slab(int8_3d)
    strided_int8 = ConvRotInt8Tensor.from_storage(
        int8_views, {"group_size": int8_3d.group_size, "dtype": int8_3d.dtype}
    )
    u3d = _make_uniform_trellis_3d(
        num_slots=2, rows=4, blocks_per_row=2, block_size=64, bytes_per_block=28
    )
    u_tensors, u_meta = u3d.as_storage()
    _, u_views = _pack_uniform_trellis_3d_slab(
        u_tensors["bitstreams"], u_tensors["block_scales"], u_tensors["scale"]
    )
    strided_u = ConvRotTrellisTensor.from_storage(u_views, u_meta)
    t3d = _make_trellis_3d()
    _, _, _, t_views = _pack_trellis_split_arena(t3d)
    strided_t = ConvRotTrellisTensor.from_storage(
        t_views, {"block_size": t3d.block_size, "group_size": t3d.group_size, "dtype": t3d.dtype}
    )
    for strided in (strided_int8, strided_u, strided_t):
        with pytest.raises(ValueError, match="contiguous 3-D storage"):
            strided.slot_slice_plans()
        with pytest.raises(ValueError, match="contiguous 3-D storage"):
            strided.slot_slice_plans((0,))


def test_slot_slice_plan_rejects_invalid_indices_and_cpu_slots() -> None:
    int8_meta = _make_int8_3d().to("meta")
    u3d = _make_uniform_trellis_3d(num_slots=2, rows=4, blocks_per_row=2, block_size=64)
    t3d = _make_trellis_3d()
    assert t3d.slot_offsets is not None
    t3d_meta = t3d.to("meta")

    for bad_seq in (0, "0", b"0", {0}, torch.tensor([0])):
        with pytest.raises(TypeError, match="sequence of concrete integers"):
            int8_meta.slot_slice_plans(bad_seq)  # type: ignore[arg-type]
    for bad_idx in (True, False, 1.0, None, "0"):
        with pytest.raises(TypeError, match="concrete integers"):
            int8_meta.slot_slice_plans((bad_idx,))  # type: ignore[arg-type]
    for bad_bounds in ((-1,), (3,), (0, 10), range(-1, 2), range(1, 4)):
        with pytest.raises(ValueError, match="0 <= index < 3"):
            int8_meta.slot_slice_plans(bad_bounds)

    dummy_cpu = torch.zeros((3,), dtype=torch.int64)
    with pytest.raises(ValueError, match="unexpected CPU slots"):
        int8_meta.slot_slice_plans((0,), cpu_slots={"slot_offsets": dummy_cpu})
    with pytest.raises(ValueError, match="unexpected CPU slots"):
        u3d.to("meta").slot_slice_plans(cpu_slots={"row_offsets": u3d.row_offsets})

    with pytest.raises(ValueError, match="missing CPU slots"):
        t3d_meta.slot_slice_plans((0,))
    with pytest.raises(ValueError, match="missing CPU slots"):
        t3d_meta.slot_slice_plans(cpu_slots={"row_offsets": t3d.row_offsets})
    with pytest.raises(ValueError, match="missing CPU slots"):
        t3d_meta.slot_slice_plans((0,), cpu_slots={"slot_offsets": t3d.slot_offsets})

    bad_start = t3d.row_offsets.clone()
    bad_start[1, :] += 4
    with pytest.raises(ValueError, match="start at 0"):
        t3d_meta.slot_slice_plans(
            (), cpu_slots={"row_offsets": bad_start, "slot_offsets": t3d.slot_offsets}
        )

    bad_slot_off = t3d.slot_offsets.clone()
    bad_slot_off[0] = t3d.bitstreams.numel()
    with pytest.raises(ValueError, match="shorter than"):
        t3d_meta.slot_slice_plans(
            (0,), cpu_slots={"row_offsets": t3d.row_offsets, "slot_offsets": bad_slot_off}
        )

    empty_v = _make_trellis_3d(num_slots=0)
    with pytest.raises(ValueError, match="1-D int64"):
        empty_v.to("meta").slot_slice_plans(
            cpu_slots={
                "row_offsets": empty_v.row_offsets,
                "slot_offsets": torch.zeros((1,), dtype=torch.int64),
            }
        )


def test_align_storage_layout_int8_and_stub() -> None:
    class _StubWeight(QuantizedWeight):
        def __new__(cls) -> _StubWeight:
            return torch.Tensor._make_wrapper_subclass(
                cls, (8, 64), dtype=torch.bfloat16, device="meta", requires_grad=False
            )

    with pytest.raises(NotImplementedError, match="storage layout alignment"):
        _StubWeight().align_storage_layout(_StubWeight())

    i8_2d = _make_int8_2d(static_act=False)
    i8_2d_act = _make_int8_2d(static_act=True)
    i8_3d = _make_int8_3d(group_size=16, dtype=torch.bfloat16)
    i8_conv = _make_int8_conv3d()

    assert i8_2d.align_storage_layout(i8_2d.to("meta")) is i8_2d
    assert i8_2d.align_storage_layout(i8_3d.to("meta")) is i8_2d
    assert i8_3d.align_storage_layout(i8_2d.to("meta")) is i8_3d
    assert i8_2d_act.align_storage_layout(i8_2d_act.to("meta")) is i8_2d_act
    assert i8_conv.align_storage_layout(i8_conv.to("meta")) is i8_conv

    with pytest.raises(TypeError, match="QuantizedWeight"):
        i8_2d.align_storage_layout(torch.empty((8, 64)))  # type: ignore[arg-type]
    with pytest.raises(NotImplementedError, match="transposed"):
        i8_2d.t().align_storage_layout(i8_2d)
    with pytest.raises(NotImplementedError, match="transposed"):
        i8_2d.align_storage_layout(i8_2d.t())
    with pytest.raises(ValueError, match="act_per_tensor_scale"):
        i8_2d_act.align_storage_layout(i8_3d.to("meta"))
    with pytest.raises(ValueError, match="act_per_tensor_scale"):
        i8_2d.align_storage_layout(i8_2d_act)
    with pytest.raises(ValueError, match="cannot align 2-D weight to 5-D"):
        i8_2d_act.to(torch.float16).align_storage_layout(i8_conv)
    with pytest.raises(ValueError, match="matching quantization metadata"):
        i8_2d.align_storage_layout(_make_int8_3d(group_size=64, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="matching quantization metadata"):
        i8_2d.align_storage_layout(_make_int8_3d(group_size=16, dtype=torch.float16))


def test_align_storage_layout_trellis_promotion_and_rejections() -> None:
    u_2d, v_2d = _make_uniform_trellis_2d(
        rows=8, blocks_per_row=2, block_size=64, group_size=64, bytes_per_block=28, seed=601
    )
    u_2d_wide, _ = _make_uniform_trellis_2d(
        rows=8, blocks_per_row=2, block_size=64, group_size=64, bytes_per_block=32, seed=602
    )
    u_2d_act, v_2d_act = _make_uniform_trellis_2d(
        rows=8,
        blocks_per_row=2,
        block_size=64,
        group_size=64,
        bytes_per_block=28,
        with_act_scale=True,
        seed=603,
    )
    u_3d = _make_uniform_trellis_3d(
        num_slots=3, rows=16, blocks_per_row=2, block_size=64, group_size=64, bytes_per_block=28
    )
    v_3d = _make_trellis_3d(
        num_slots=3,
        out_features=16,
        blocks=2,
        block_size=64,
        group_size=64,
        widths_per_slot=((16, 28, 32, 24), (24, 32, 16, 28), (28, 24, 32, 16)),
    )

    assert u_2d.align_storage_layout(u_3d.to("meta")) is u_2d
    assert u_2d.align_storage_layout(u_2d.to("meta")) is u_2d
    assert v_2d.align_storage_layout(v_3d.to("meta")) is v_2d
    assert v_3d.align_storage_layout(v_2d.to("meta")) is v_3d

    # Zero-copy promotion: 2-D uniform -> variable-row against 3-D meta target.
    with torch.inference_mode():
        promoted_2d = u_2d.align_storage_layout(v_3d.to("meta"))
    assert promoted_2d is not u_2d
    assert promoted_2d.bitstreams is u_2d.bitstreams
    assert promoted_2d.block_scales is u_2d.block_scales
    assert promoted_2d.scale is u_2d.scale
    assert promoted_2d.row_offsets is u_2d.row_offsets
    promoted_storage, promoted_meta = promoted_2d.as_storage()
    assert set(promoted_storage) == {"bitstreams", "block_scales", "scale", "row_offsets"}
    assert promoted_storage["bitstreams"].ndim == 1
    assert promoted_meta == u_2d.as_storage()[1]
    promoted_2d.validate_cpu_slots({"row_offsets": promoted_2d.row_offsets})
    _assert_zero_copy_storage_round_trip(promoted_2d)
    torch.testing.assert_close(promoted_2d.dequantize(), u_2d.dequantize(), rtol=0, atol=0)

    promoted_act = u_2d_act.align_storage_layout(v_2d_act.to("meta"))
    assert promoted_act.act_per_tensor_scale is u_2d_act.act_per_tensor_scale
    assert {"act_per_tensor_scale", "row_offsets"}.issubset(promoted_act.as_storage()[0])

    # 3-D uniform -> 3-D variable-row zero-copy promotion.
    promoted_3d = u_3d.align_storage_layout(v_3d.to("meta"))
    assert promoted_3d is not u_3d
    assert promoted_3d.bitstreams is u_3d.bitstreams
    assert promoted_3d.slot_offsets is u_3d.slot_offsets
    assert promoted_3d.slot_offsets is not None
    assert set(promoted_3d.as_storage()[0]) == {
        "bitstreams",
        "block_scales",
        "scale",
        "row_offsets",
        "slot_offsets",
    }
    promoted_3d.validate_cpu_slots(
        {"row_offsets": promoted_3d.row_offsets, "slot_offsets": promoted_3d.slot_offsets}
    )
    torch.testing.assert_close(promoted_3d.dequantize(), u_3d.dequantize(), rtol=0, atol=0)

    # Rejection cases on Trellis.
    with pytest.raises(ValueError, match="uniform target"):
        u_2d_wide.align_storage_layout(u_3d.to("meta"))
    with pytest.raises(ValueError, match="variable-row weight to uniform target"):
        v_2d.align_storage_layout(u_3d.to("meta"))
    with pytest.raises(ValueError, match="matching weight format"):
        u_2d.align_storage_layout(_make_int8_3d().to("meta"))
    with pytest.raises(ValueError, match="act_per_tensor_scale"):
        u_2d_act.align_storage_layout(v_3d.to("meta"))
    with pytest.raises(ValueError, match="matching quantization metadata"):
        u_2d.align_storage_layout(_make_trellis_3d(block_size=16, group_size=16))
    with pytest.raises(NotImplementedError, match="transposed"):
        u_2d.t().align_storage_layout(v_3d)


def test_align_storage_layout_trellis_empty_fake_and_shared_expert_fusion() -> None:
    _, v_2d = _make_uniform_trellis_2d(
        rows=8, blocks_per_row=2, block_size=64, group_size=64, bytes_per_block=28, seed=604
    )
    empty_col_u = _make_uniform_trellis_2d(
        rows=4, blocks_per_row=0, block_size=64, group_size=64, bytes_per_block=0
    )[0]
    empty_col_p = empty_col_u.align_storage_layout(v_2d.to("meta"))
    empty_col_p.validate_cpu_slots({"row_offsets": empty_col_p.row_offsets})
    assert "row_offsets" in empty_col_p.as_storage()[0]

    empty_row_u = _make_uniform_trellis_2d(
        rows=0, blocks_per_row=2, block_size=64, group_size=64, bytes_per_block=28
    )[0]
    empty_row_p = empty_row_u.align_storage_layout(v_2d.to("meta"))
    empty_row_p.validate_cpu_slots({"row_offsets": empty_row_p.row_offsets})

    with FakeTensorMode():
        fake_u = ConvRotTrellisTensor.from_storage(
            {
                "bitstreams": torch.empty((8, 56), dtype=torch.uint8),
                "block_scales": torch.empty((8, 2), dtype=torch.uint8),
                "scale": torch.empty((8, 1), dtype=torch.float32),
            },
            {"block_size": 64, "group_size": 64, "dtype": torch.bfloat16},
        )
        fake_v = ConvRotTrellisTensor.from_storage(
            {
                "bitstreams": torch.empty((448,), dtype=torch.uint8),
                "block_scales": torch.empty((8, 2), dtype=torch.uint8),
                "scale": torch.empty((8, 1), dtype=torch.float32),
                "row_offsets": torch.empty((9,), dtype=torch.int32),
            },
            {"block_size": 64, "group_size": 64, "dtype": torch.bfloat16},
        )
        fake_aligned = fake_u.align_storage_layout(fake_v)
        assert set(fake_aligned.as_storage()[0]) == {
            "bitstreams",
            "block_scales",
            "scale",
            "row_offsets",
        }

    # Format-agnostic shared-expert fusion simulation (zero-I/O meta check + CPU cat + align).
    sh_gate, _ = _make_uniform_trellis_2d(
        rows=8, blocks_per_row=2, block_size=64, group_size=64, bytes_per_block=28, seed=610
    )
    sh_up, _ = _make_uniform_trellis_2d(
        rows=8, blocks_per_row=2, block_size=64, group_size=64, bytes_per_block=28, seed=611
    )
    u_2d_wide, _ = _make_uniform_trellis_2d(
        rows=8, blocks_per_row=2, block_size=64, group_size=64, bytes_per_block=32, seed=612
    )
    u_3d = _make_uniform_trellis_3d(
        num_slots=3, rows=16, blocks_per_row=2, block_size=64, group_size=64, bytes_per_block=28
    )
    v_3d = _make_trellis_3d(
        num_slots=3,
        out_features=16,
        blocks=2,
        block_size=64,
        group_size=64,
        widths_per_slot=((16, 28, 32, 24), (24, 32, 16, 28), (28, 24, 32, 16)),
    )

    meta_cat = torch.cat([sh_gate.to("meta"), sh_up.to("meta")], dim=0).align_storage_layout(
        v_3d.to("meta")
    )
    assert meta_cat.shape == v_3d.shape[1:]
    v3d_slots = v_3d.slot_slice_plans()
    assert set(meta_cat.as_storage()[0]) == set(v3d_slots[0].slots)

    cpu_cat = torch.cat([sh_gate, sh_up], dim=0).align_storage_layout(v_3d.to("meta"))
    unbound_keys = set(_apply_slice_plan(v_3d, v3d_slots[0], exact_keys=False).as_storage()[0])
    assert set(cpu_cat.as_storage()[0]) == unbound_keys
    torch.testing.assert_close(
        cpu_cat.dequantize(),
        torch.cat([sh_gate.dequantize(), sh_up.dequantize()], dim=0),
        rtol=0,
        atol=0,
    )

    cpu_cat_u = torch.cat([sh_gate, sh_up], dim=0).align_storage_layout(u_3d.to("meta"))
    assert "row_offsets" not in cpu_cat_u.as_storage()[0]
    with pytest.raises(ValueError, match="uniform target"):
        torch.cat([sh_gate, u_2d_wide], dim=0).align_storage_layout(u_3d.to("meta"))


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
def test_slot_slice_plan_and_align_storage_layout_gpu() -> None:
    from piper_kernels.ops import moe_ffn  # noqa: PLC0415

    x = torch.randn(3, 256, device="cuda", dtype=torch.bfloat16) * 0.2
    int8_3d = _make_int8_3d(
        num_slots=3, out_features=64, in_features=256, group_size=64, device="cuda"
    )
    for idx, plan in enumerate(int8_3d.to("meta").slot_slice_plans()):
        slot_w = _apply_slice_plan(int8_3d, plan, exact_keys=False)
        assert isinstance(slot_w, ConvRotInt8Tensor)
        with torch.inference_mode():
            ref_slot = ConvRotInt8Tensor.from_quantized(
                int8_3d.qdata[idx],
                int8_3d.scale[idx],
                group_size=64,
                logical_dtype=torch.bfloat16,
            )
            assert torch.equal(F.linear(x, slot_w), F.linear(x, ref_slot))

    t_var_3d = _make_trellis_3d(
        num_slots=3,
        out_features=64,
        blocks=1,
        block_size=256,
        group_size=64,
        widths_per_slot=((64, 96, 112, 128), (96, 112, 64, 80), (112, 80, 96, 64)),
        device="cuda",
    )
    assert t_var_3d.slot_offsets is not None
    t_cpu_slots = {
        "row_offsets": t_var_3d.row_offsets.cpu(),
        "slot_offsets": t_var_3d.slot_offsets.cpu(),
    }
    var_plans = t_var_3d.to("meta").slot_slice_plans(cpu_slots=t_cpu_slots)
    assert var_plans == t_var_3d.slot_slice_plans(cpu_slots=t_cpu_slots)
    for idx, plan in enumerate(var_plans):
        slot_w = _apply_slice_plan(t_var_3d, plan, exact_keys=False)
        assert isinstance(slot_w, ConvRotTrellisTensor)
        with torch.inference_mode():
            torch.testing.assert_close(
                slot_w.dequantize(), t_var_3d.dequantize()[idx], rtol=0, atol=0
            )
            assert torch.isfinite(F.linear(x, slot_w)).all()

    # GPU uniform -> variable-row align_storage_layout is zero-copy and bit-exact.
    u_2d, _ = _make_uniform_trellis_2d(
        rows=64, blocks_per_row=1, block_size=256, group_size=64, bytes_per_block=112, device="cuda"
    )
    aligned_2d = u_2d.align_storage_layout(t_var_3d.to("meta"))
    assert aligned_2d.bitstreams.data_ptr() == u_2d.bitstreams.data_ptr()
    assert "row_offsets" in aligned_2d.as_storage()[0]
    with torch.inference_mode():
        assert torch.equal(F.linear(x, aligned_2d), F.linear(x, u_2d))

    gu_u = _make_uniform_trellis_3d(
        num_slots=2,
        rows=512,
        blocks_per_row=1,
        block_size=256,
        group_size=64,
        bytes_per_block=112,
        device="cuda",
        seed=703,
    )
    dn_u = _make_uniform_trellis_3d(
        num_slots=2,
        rows=256,
        blocks_per_row=1,
        block_size=256,
        group_size=64,
        bytes_per_block=112,
        device="cuda",
        seed=702,
    )
    gu_var = gu_u.align_storage_layout(t_var_3d.to("meta"))
    dn_var = dn_u.align_storage_layout(t_var_3d.to("meta"))
    assert gu_var.bitstreams.data_ptr() == gu_u.bitstreams.data_ptr()
    assert dn_var.bitstreams.data_ptr() == dn_u.bitstreams.data_ptr()
    h = torch.randn(2, 256, device="cuda", dtype=torch.bfloat16) * 0.1
    topk_ids = torch.tensor([[0, 1], [1, 0]], device="cuda", dtype=torch.int64)
    topk_weights = torch.tensor([[0.6, 0.4], [0.5, 0.5]], device="cuda", dtype=torch.bfloat16)
    with torch.inference_mode():
        assert torch.equal(
            moe_ffn(h, gu_var, dn_var, topk_ids, topk_weights),
            moe_ffn(h, gu_u, dn_u, topk_ids, topk_weights),
        )


def _extract_plan_span(
    source: torch.Tensor, span: SlotSpan | StridedSlotSpan | GatherSlotSpan
) -> torch.Tensor:
    flat = source.reshape(-1)
    if isinstance(span, SlotSpan):
        return flat.narrow(0, span.offset, math.prod(span.shape)).view(span.shape)
    if isinstance(span, StridedSlotSpan):
        chunks = [
            flat.narrow(0, span.offset + idx * span.stride, span.chunk)
            for idx in range(span.num_chunks)
        ]
        return (torch.cat(chunks, dim=0) if chunks else flat.new_empty((0,))).view(span.shape)
    chunks = [
        flat.narrow(0, int(off), int(length))
        for off, length in zip(span.offsets.tolist(), span.lengths.tolist(), strict=True)
    ]
    return (torch.cat(chunks, dim=0) if chunks else flat.new_empty((0,))).view(span.shape)


def _apply_storage_plan(
    weights: list[QuantizedWeight],
    plan: StoragePlan,
) -> QuantizedWeight:
    exported_list = [w.as_storage()[0] for w in weights]
    out_slots: dict[str, torch.Tensor] = {}
    for name, spec in plan.slots.items():
        if isinstance(spec, torch.Tensor):
            out_slots[name] = spec.to(device=weights[0].device)
        elif isinstance(spec, ConcatSlotSpan):
            pieces: list[torch.Tensor] = []
            for idx, span in spec.parts:
                src = exported_list[idx][name]
                pieces.append(src if span is None else _extract_plan_span(src, span))
            out_slots[name] = torch.cat(pieces, dim=0).reshape(spec.shape)
        elif spec is None:
            out_slots[name] = exported_list[0][name]
        else:
            out_slots[name] = _extract_plan_span(exported_list[0][name], spec)
    return type(weights[0]).from_storage(out_slots, dict(plan.metadata))


def test_cat_plan_and_align_storage_layout_plan_int8() -> None:
    i8_a = _make_int8_2d(device="cpu", static_act=False)
    i8_b = ConvRotInt8Tensor.from_hp(torch.randn(16, 64, dtype=torch.bfloat16) * 0.2, group_size=16)
    i8_3d = _make_int8_3d(num_slots=2, out_features=48, in_features=64, group_size=16)

    i8_plan = QuantizedWeight.cat_plan([i8_a.to("meta"), i8_b.to("meta")], dim=0)
    assert i8_plan == ConvRotInt8Tensor.cat_plan([i8_a, i8_b], dim=0)
    assert i8_plan.slots["qdata"] == ConcatSlotSpan(((0, None), (1, None)), (48, 64))
    assert i8_plan.slots["scale"] == ConcatSlotSpan(((0, None), (1, None)), (48, 1))
    rebuilt_i8 = _apply_storage_plan([i8_a, i8_b], i8_plan)
    torch.testing.assert_close(
        rebuilt_i8.dequantize(), torch.cat([i8_a, i8_b], dim=0).dequantize(), rtol=0, atol=0
    )
    assert i8_a.to("meta").align_storage_layout_plan(i8_3d.to("meta")) is None

    i8_static = _make_int8_2d(device="cpu", static_act=True)
    i8_s0 = _apply_slice_plan(i8_static, i8_static.row_slice_plan(0, 16))
    i8_s1 = _apply_slice_plan(i8_static, i8_static.row_slice_plan(16, 32))
    assert isinstance(i8_s0, ConvRotInt8Tensor)
    assert isinstance(i8_s1, ConvRotInt8Tensor)
    assert i8_static.act_per_tensor_scale is not None
    shared_meta_act = torch.empty_like(i8_static.act_per_tensor_scale, device="meta")
    s0_m = ConvRotInt8Tensor.from_storage(
        {
            "qdata": torch.empty_like(i8_s0.qdata, device="meta"),
            "scale": torch.empty_like(i8_s0.scale, device="meta"),
            "act_per_tensor_scale": shared_meta_act,
        },
        i8_s0.as_storage()[1],
    )
    s1_m = ConvRotInt8Tensor.from_storage(
        {
            "qdata": torch.empty_like(i8_s1.qdata, device="meta"),
            "scale": torch.empty_like(i8_s1.scale, device="meta"),
            "act_per_tensor_scale": shared_meta_act,
        },
        i8_s1.as_storage()[1],
    )
    static_plan = QuantizedWeight.cat_plan([s0_m, s1_m], dim=0)
    assert static_plan.slots["act_per_tensor_scale"] is None
    rebuilt_static = _apply_storage_plan([i8_s0, i8_s1], static_plan)
    torch.testing.assert_close(rebuilt_static.dequantize(), i8_static.dequantize(), rtol=0, atol=0)


def test_cat_plan_and_align_storage_layout_plan_trellis() -> None:
    u_a, _ = _make_uniform_trellis_2d(
        rows=8, blocks_per_row=1, block_size=256, group_size=64, bytes_per_block=112
    )
    u_b, _ = _make_uniform_trellis_2d(
        rows=12, blocks_per_row=1, block_size=256, group_size=64, bytes_per_block=112
    )
    u_wide, _ = _make_uniform_trellis_2d(
        rows=8, blocks_per_row=1, block_size=256, group_size=64, bytes_per_block=128
    )
    v_3d = _make_trellis_3d(
        num_slots=2,
        out_features=8,
        blocks=1,
        block_size=256,
        group_size=64,
        widths_per_slot=((64, 96, 112, 128), (96, 112, 64, 80)),
    )
    v_a = _apply_slice_plan(v_3d, v_3d.slot_slice_plans([0])[0], exact_keys=False)
    assert isinstance(v_a, ConvRotTrellisTensor)
    u_3d = _make_uniform_trellis_3d(
        num_slots=2, rows=20, blocks_per_row=1, block_size=256, group_size=64, bytes_per_block=112
    )
    i8_a = _make_int8_2d(device="cpu", static_act=False)
    i8_3d = _make_int8_3d(num_slots=2, out_features=20, in_features=256, group_size=64)

    u_plan = QuantizedWeight.cat_plan([u_a.to("meta"), u_b.to("meta")], dim=0)
    assert "row_offsets" not in u_plan.slots
    rebuilt_u = _apply_storage_plan([u_a, u_b], u_plan)
    assert "row_offsets" not in rebuilt_u.as_storage()[0]
    torch.testing.assert_close(
        rebuilt_u.dequantize(), torch.cat([u_a, u_b], dim=0).dequantize(), rtol=0, atol=0
    )

    mixed_u_plan = QuantizedWeight.cat_plan([u_a.to("meta"), u_wide.to("meta")], dim=0)
    assert isinstance(mixed_u_plan.slots["row_offsets"], torch.Tensor)
    assert mixed_u_plan.slots["row_offsets"].device.type == "cpu"
    rebuilt_mixed_u = _apply_storage_plan([u_a, u_wide], mixed_u_plan)
    torch.testing.assert_close(
        rebuilt_mixed_u.dequantize(),
        torch.cat([u_a, u_wide], dim=0).dequantize(),
        rtol=0,
        atol=0,
    )

    mix_uv_plan = QuantizedWeight.cat_plan(
        [u_a.to("meta"), v_a.to("meta")],
        dim=0,
        cpu_slots=[None, {"row_offsets": v_a.row_offsets.cpu()}],
    )
    assert mix_uv_plan == QuantizedWeight.cat_plan([u_a, v_a], dim=0)
    rebuilt_uv = _apply_storage_plan([u_a, v_a], mix_uv_plan)
    torch.testing.assert_close(
        rebuilt_uv.dequantize(), torch.cat([u_a, v_a], dim=0).dequantize(), rtol=0, atol=0
    )

    assert u_a.to("meta").align_storage_layout_plan(u_3d.to("meta")) is None
    assert v_a.to("meta").align_storage_layout_plan(v_3d.to("meta")) is None
    align_2d = u_a.to("meta").align_storage_layout_plan(v_3d.to("meta"))
    assert align_2d is not None
    assert isinstance(align_2d.slots["row_offsets"], torch.Tensor)
    assert align_2d.slots["bitstreams"] == SlotSpan(0, (int(u_a.bitstreams.numel()),))
    rebuilt_align_2d = _apply_storage_plan([u_a], align_2d)
    assert "row_offsets" in rebuilt_align_2d.as_storage()[0]
    torch.testing.assert_close(rebuilt_align_2d.dequantize(), u_a.dequantize(), rtol=0, atol=0)

    align_3d = u_3d.to("meta").align_storage_layout_plan(v_3d.to("meta"))
    assert align_3d is not None
    assert isinstance(align_3d.slots["row_offsets"], torch.Tensor)
    assert isinstance(align_3d.slots["slot_offsets"], torch.Tensor)
    rebuilt_align_3d = _apply_storage_plan([u_3d], align_3d)
    assert "slot_offsets" in rebuilt_align_3d.as_storage()[0]
    torch.testing.assert_close(rebuilt_align_3d.dequantize(), u_3d.dequantize(), rtol=0, atol=0)

    for bad_call, exc_type, match in (
        (
            lambda: u_wide.to("meta").align_storage_layout_plan(u_3d.to("meta")),
            ValueError,
            "uniform target",
        ),
        (
            lambda: v_a.to("meta").align_storage_layout_plan(u_3d.to("meta")),
            ValueError,
            "variable-row weight",
        ),
        (
            lambda: u_a.to("meta").align_storage_layout_plan(i8_3d.to("meta")),
            ValueError,
            "matching weight format",
        ),
        (
            lambda: QuantizedWeight.cat_plan([u_a.to("meta"), u_b.to("meta")], dim=1),
            NotImplementedError,
            "dim=0",
        ),
        (
            lambda: QuantizedWeight.cat_plan([u_a.to("meta"), i8_a.to("meta")], dim=0),
            NotImplementedError,
            "cannot concatenate",
        ),
        (
            lambda: QuantizedWeight.cat_plan([u_a.to("meta"), v_a.to("meta")], cpu_slots=[None]),
            ValueError,
            "cpu_slots length",
        ),
        (
            lambda: QuantizedWeight.cat_plan([u_a.to("meta"), v_a.to("meta")]),
            ValueError,
            "row_offsets",
        ),
    ):
        with pytest.raises(exc_type, match=match):
            bad_call()


def test_cat_trellis_zero_col_uniform_plus_varrow_and_fake_tensor_guard() -> None:
    u_zero = ConvRotTrellisTensor.from_storage(
        {
            "bitstreams": torch.empty((4, 0), dtype=torch.uint8),
            "block_scales": torch.empty((4, 0), dtype=torch.uint8),
            "scale": torch.ones((4, 1), dtype=torch.float32),
        },
        {"block_size": 256, "group_size": 64, "dtype": torch.bfloat16},
    )
    min_b, _ = (32, 256)
    v_zero = ConvRotTrellisTensor.from_storage(
        {
            "bitstreams": torch.empty((0,), dtype=torch.uint8),
            "block_scales": torch.empty((4, 0), dtype=torch.uint8),
            "scale": torch.ones((4, 1), dtype=torch.float32),
            "row_offsets": torch.arange(0, 4 * min_b + 1, min_b, dtype=torch.int32),
        },
        {"block_size": 256, "group_size": 64, "dtype": torch.bfloat16},
    )
    merged = torch.cat([u_zero, v_zero], dim=0)
    plan = QuantizedWeight.cat_plan([u_zero, v_zero], dim=0)
    rebuilt = _apply_storage_plan([u_zero, v_zero], plan)
    assert torch.equal(merged.row_offsets, rebuilt.row_offsets)
    merged.validate_cpu_slots({"row_offsets": merged.row_offsets})
    assert merged.row_slice_plan(0, 8) == rebuilt.row_slice_plan(0, 8)

    # FakeTensor CPU variable-row weight without cpu_slots must raise ValueError,
    # not DataDependentOutputException.
    v_3d = _make_trellis_3d(
        num_slots=1,
        out_features=4,
        blocks=1,
        block_size=256,
        group_size=64,
        widths_per_slot=((64, 96),),
    )
    v_2d = _apply_slice_plan(v_3d, v_3d.slot_slice_plans([0])[0], exact_keys=False)
    with FakeTensorMode() as mode:
        v_fake = mode.from_tensor(v_2d)
        with pytest.raises(ValueError, match="row_offsets"):
            QuantizedWeight.cat_plan([v_fake, v_fake], dim=0)


def test_stack_plan_and_3d_cat_plan_int8() -> None:
    i8_a = _make_int8_2d(device="cpu", static_act=False)
    i8_b = ConvRotInt8Tensor.from_hp(torch.randn(32, 64, dtype=torch.bfloat16) * 0.2, group_size=16)
    i8_3d = _make_int8_3d(num_slots=2, out_features=32, in_features=64, group_size=16)

    stack_plan = QuantizedWeight.stack_plan([i8_a.to("meta"), i8_b.to("meta")], dim=0)
    assert stack_plan == ConvRotInt8Tensor.stack_plan([i8_a, i8_b], dim=-3)
    rebuilt_stack = _apply_storage_plan([i8_a, i8_b], stack_plan)
    torch.testing.assert_close(
        rebuilt_stack.dequantize(), torch.stack([i8_a, i8_b], dim=0).dequantize(), rtol=0, atol=0
    )

    single_plan = QuantizedWeight.stack_plan([i8_a.to("meta")], dim=0)
    rebuilt_single = _apply_storage_plan([i8_a], single_plan)
    assert rebuilt_single.shape == (1, 32, 64)
    torch.testing.assert_close(
        rebuilt_single.dequantize(), i8_a.unsqueeze(0).dequantize(), rtol=0, atol=0
    )

    cat3_plan = QuantizedWeight.cat_plan([i8_3d.to("meta"), rebuilt_single.to("meta")], dim=-3)
    assert cat3_plan == ConvRotInt8Tensor.cat_plan([i8_3d, rebuilt_single], dim=0)
    rebuilt_cat3 = _apply_storage_plan([i8_3d, rebuilt_single], cat3_plan)
    assert rebuilt_cat3.shape == (3, 32, 64)
    torch.testing.assert_close(
        rebuilt_cat3.dequantize(),
        torch.cat([i8_3d, i8_a.unsqueeze(0)], dim=0).dequantize(),
        rtol=0,
        atol=0,
    )

    i8_static = _make_int8_2d(device="cpu", static_act=True)
    with pytest.raises(ValueError, match="act_per_tensor_scale"):
        QuantizedWeight.stack_plan([i8_static.to("meta")], dim=0)


def test_stack_plan_and_3d_cat_plan_trellis_alignment_and_coalescing() -> None:
    # 1. Uniform 2-D stack (same bpw stays uniform; mixed bpw auto-promotes to variable-row).
    u_a, _ = _make_uniform_trellis_2d(
        rows=8, blocks_per_row=1, block_size=256, bytes_per_block=64, seed=601
    )
    u_b, _ = _make_uniform_trellis_2d(
        rows=8, blocks_per_row=1, block_size=256, bytes_per_block=64, seed=602
    )
    u_wide, _ = _make_uniform_trellis_2d(
        rows=8, blocks_per_row=1, block_size=256, bytes_per_block=96, seed=603
    )

    u_stack_plan = QuantizedWeight.stack_plan([u_a.to("meta"), u_b.to("meta")], dim=0)
    assert "row_offsets" not in u_stack_plan.slots
    assert "slot_offsets" not in u_stack_plan.slots
    rebuilt_u_stack = _apply_storage_plan([u_a, u_b], u_stack_plan)
    torch.testing.assert_close(
        rebuilt_u_stack.dequantize(), torch.stack([u_a, u_b], dim=0).dequantize(), rtol=0, atol=0
    )

    mix_u_plan = QuantizedWeight.stack_plan([u_a.to("meta"), u_wide.to("meta")], dim=-3)
    assert isinstance(mix_u_plan.slots["row_offsets"], torch.Tensor)
    assert isinstance(mix_u_plan.slots["slot_offsets"], torch.Tensor)
    rebuilt_mix_u = _apply_storage_plan([u_a, u_wide], mix_u_plan)
    torch.testing.assert_close(
        rebuilt_mix_u.dequantize(), torch.stack([u_a, u_wide], dim=0).dequantize(), rtol=0, atol=0
    )

    # 2. Variable-row 2-D with non-zero base row_offsets[0] (from row_slice_plan) + uniform stack.
    v_full = make_trellis_3d(
        1, 16, 256, block_size=256, group_size=64, widths_per_slot=((48, 80),), seed=604
    )
    v_2d_full = _apply_slice_plan(v_full, v_full.slot_slice_plans([0])[0], exact_keys=False)
    v_2d_sliced = _apply_slice_plan(v_2d_full, v_2d_full.row_slice_plan(4, 12), exact_keys=False)
    assert v_2d_sliced.row_offsets is not None
    assert int(v_2d_sliced.row_offsets[0].item()) > 0
    stack_uv_plan = QuantizedWeight.stack_plan(
        [u_a.to("meta"), v_2d_sliced.to("meta")],
        dim=0,
        cpu_slots=[None, {"row_offsets": v_2d_sliced.row_offsets}],
    )
    rebuilt_uv = _apply_storage_plan([u_a, v_2d_sliced], stack_uv_plan)
    assert rebuilt_uv.row_offsets is not None
    assert rebuilt_uv.slot_offsets is not None
    assert int(rebuilt_uv.row_offsets[1, 0].item()) == 0
    rebuilt_uv.validate_cpu_slots(
        {"row_offsets": rebuilt_uv.row_offsets, "slot_offsets": rebuilt_uv.slot_offsets}
    )
    torch.testing.assert_close(
        rebuilt_uv.dequantize(), torch.stack([u_a, v_2d_sliced], dim=0).dequantize(), rtol=0, atol=0
    )


def test_3d_cat_plan_trellis_alignment_and_coalescing() -> None:
    u_wide, _ = _make_uniform_trellis_2d(
        rows=8, blocks_per_row=1, block_size=256, bytes_per_block=96, seed=603
    )
    # 3-D variable-row routed (with trailing 4-byte slack + padding + out-of-order slot_offsets
    # at block_size=256) + 1-slot uniform shared expert -> auto-aligned 8-byte-aligned 3-D output.
    v_base = make_trellis_3d(
        2, 8, 256, block_size=256, group_size=64, widths_per_slot=((48, 80), (64, 96)), seed=605
    )
    assert v_base.row_offsets is not None
    assert v_base.slot_offsets is not None
    shared_1slot = _apply_storage_plan([u_wide], QuantizedWeight.stack_plan([u_wide.to("meta")]))

    # Tightly packed 3-D variable-row input coalesces its contiguous slots into 1 SlotSpan.
    tight_plan = QuantizedWeight.cat_plan(
        [v_base.to("meta"), shared_1slot.to("meta")],
        dim=0,
        cpu_slots=[
            {"row_offsets": v_base.row_offsets, "slot_offsets": v_base.slot_offsets},
            None,
        ],
    )
    tight_bs = tight_plan.slots["bitstreams"]
    assert isinstance(tight_bs, ConcatSlotSpan)
    assert len(tight_bs.parts) == 2

    s0_len = int(v_base.row_offsets[0, -1].item())
    s1_len = int(v_base.row_offsets[1, -1].item())
    # Place slot 1 at offset 0, a 64-byte gap, slot 0 at offset (s1_len + 64), and 4 bytes of slack
    # so total arena bytes % 8 == 4 (a naive arena shift breaks 8-byte alignment at block_size=256).
    padded_bs = torch.full((s1_len + 64 + s0_len + 4,), 0xCD, dtype=torch.uint8)
    padded_bs[:s1_len].copy_(v_base.bitstreams[s0_len : s0_len + s1_len])
    padded_bs[s1_len + 64 : s1_len + 64 + s0_len].copy_(v_base.bitstreams[:s0_len])
    reordered_so = torch.tensor([s1_len + 64, 0], dtype=torch.int64)
    v_padded = ConvRotTrellisTensor.from_storage(
        {
            "bitstreams": padded_bs,
            "block_scales": v_base.block_scales,
            "scale": v_base.scale,
            "row_offsets": v_base.row_offsets,
            "slot_offsets": reordered_so,
        },
        v_base.as_storage()[1],
    )
    cat3_plan = QuantizedWeight.cat_plan(
        [v_padded.to("meta"), shared_1slot.to("meta")],
        dim=0,
        cpu_slots=[{"row_offsets": v_padded.row_offsets, "slot_offsets": reordered_so}, None],
    )
    assert cat3_plan == QuantizedWeight.cat_plan([v_padded, shared_1slot], dim=0)
    padded_bs_spec = cat3_plan.slots["bitstreams"]
    assert isinstance(padded_bs_spec, ConcatSlotSpan)
    assert len(padded_bs_spec.parts) == 3
    rebuilt_3d = _apply_storage_plan([v_padded, shared_1slot], cat3_plan)
    assert rebuilt_3d.shape == (3, 8, 256)
    assert rebuilt_3d.row_offsets is not None
    assert rebuilt_3d.slot_offsets is not None
    assert bool((rebuilt_3d.slot_offsets % 8 == 0).all())
    assert int(rebuilt_3d.bitstreams.numel()) == s0_len + s1_len + 8 * 96
    rebuilt_3d.validate_cpu_slots(
        {"row_offsets": rebuilt_3d.row_offsets, "slot_offsets": rebuilt_3d.slot_offsets}
    )
    torch.testing.assert_close(
        rebuilt_3d.dequantize(),
        torch.cat([v_base, u_wide.unsqueeze(0)], dim=0).dequantize(),
        rtol=0,
        atol=0,
    )
    # Round-trip through slot_slice_plans().
    for idx, sp in enumerate(
        rebuilt_3d.to("meta").slot_slice_plans(
            cpu_slots={
                "row_offsets": rebuilt_3d.row_offsets,
                "slot_offsets": rebuilt_3d.slot_offsets,
            }
        )
    ):
        sliced = _apply_slice_plan(rebuilt_3d, sp, exact_keys=False)
        torch.testing.assert_close(
            sliced.dequantize(), rebuilt_3d.dequantize()[idx], rtol=0, atol=0
        )


def test_3d_cat_plan_and_stack_plan_zero_dims_and_errors() -> None:
    u_zero = ConvRotTrellisTensor.from_storage(
        {
            "bitstreams": torch.empty((0, 4, 64), dtype=torch.uint8),
            "block_scales": torch.empty((0, 4, 1), dtype=torch.uint8),
            "scale": torch.empty((0, 4, 1), dtype=torch.float32),
        },
        {"block_size": 256, "group_size": 64, "dtype": torch.bfloat16},
    )
    v_zero = ConvRotTrellisTensor.from_storage(
        {
            "bitstreams": torch.empty((0,), dtype=torch.uint8),
            "block_scales": torch.empty((0, 4, 1), dtype=torch.uint8),
            "scale": torch.empty((0, 4, 1), dtype=torch.float32),
            "row_offsets": torch.empty((0, 5), dtype=torch.int32),
            "slot_offsets": torch.empty((0,), dtype=torch.int64),
        },
        {"block_size": 256, "group_size": 64, "dtype": torch.bfloat16},
    )
    empty_plan = QuantizedWeight.cat_plan([u_zero, v_zero], dim=0)
    bs_spec = empty_plan.slots["bitstreams"]
    assert isinstance(bs_spec, ConcatSlotSpan)
    assert len(bs_spec.parts) == 1
    rebuilt_empty = _apply_storage_plan([u_zero, v_zero], empty_plan)
    assert rebuilt_empty.shape == (0, 4, 256)
    torch.testing.assert_close(
        rebuilt_empty.dequantize(), torch.cat([u_zero, v_zero], dim=0).dequantize(), rtol=0, atol=0
    )

    v_3d = make_trellis_3d(
        2, 4, 256, block_size=256, group_size=64, widths_per_slot=((64, 96), (48, 80)), seed=608
    )
    u_2d, _ = _make_uniform_trellis_2d(
        rows=4, blocks_per_row=1, block_size=256, bytes_per_block=64, seed=609
    )
    with pytest.raises(ValueError, match="slot_offsets"):
        QuantizedWeight.cat_plan([v_3d.to("meta"), v_3d.to("meta")], dim=0)
    with pytest.raises(ValueError, match="same ndim"):
        QuantizedWeight.cat_plan([v_3d.to("meta"), u_2d.to("meta")], dim=0)
    with pytest.raises(NotImplementedError, match="2-D"):
        QuantizedWeight.stack_plan([v_3d.to("meta")], dim=0)
    with pytest.raises(NotImplementedError, match="dim=0"):
        QuantizedWeight.stack_plan([u_2d.to("meta")], dim=1)
    with pytest.raises(ValueError, match="cpu_slots length"):
        QuantizedWeight.stack_plan([u_2d.to("meta"), u_2d.to("meta")], cpu_slots=[None])
    with FakeTensorMode() as mode:
        v_3d_fake = mode.from_tensor(v_3d)
        with pytest.raises(ValueError, match="slot_offsets"):
            QuantizedWeight.cat_plan([v_3d_fake, v_3d_fake], dim=0)


def test_trellis_uniform_large_meta_table_and_int32_guard() -> None:
    """Large uniform meta tables (>int32 row_offsets span) support planning and slicing,
    while any materialized int32 row_offsets path still fails closed."""
    meta = {"block_size": 128, "group_size": 64, "dtype": torch.bfloat16}
    bpb = 80  # 5 bpw at block_size=128
    shard_rows = 20_000_000  # 20M * 80 = 1.6 GB (< INT32_MAX per shard)
    total_rows = 2 * shard_rows  # 40M * 80 = 3.2 GB (> INT32_MAX combined)
    assert shard_rows * bpb < (1 << 31) - 1
    assert total_rows * bpb > (1 << 31) - 1

    def _meta_uniform(rows: int, blocks: int = 1, width: int = bpb) -> ConvRotTrellisTensor:
        return ConvRotTrellisTensor.from_storage(
            {
                "bitstreams": torch.empty((rows, blocks * width), dtype=torch.uint8, device="meta"),
                "block_scales": torch.empty((rows, blocks), dtype=torch.uint8, device="meta"),
                "scale": torch.empty((rows, 1), dtype=torch.float32, device="meta"),
            },
            meta,
        )

    # Shards below int32 concatenate cleanly via cat_plan and torch.cat on meta.
    shard_a = _meta_uniform(shard_rows)
    shard_b = _meta_uniform(shard_rows)
    cat_plan = QuantizedWeight.cat_plan([shard_a, shard_b], dim=0)
    assert "row_offsets" not in cat_plan.slots
    assert cat_plan.slots["bitstreams"] == ConcatSlotSpan(
        parts=((0, None), (1, None)), shape=(total_rows, bpb)
    )
    merged = torch.cat([shard_a, shard_b], dim=0)
    assert merged.shape == (total_rows, 128)
    assert "row_offsets" not in merged.as_storage()[0]

    # Direct from_storage on meta supports >int32 uniform tables (e.g. 160M-row PLE tables).
    ple_rows = 160_003_584
    huge = _meta_uniform(ple_rows)
    assert huge.shape == (ple_rows, 128)
    huge_storage, huge_meta = huge.as_storage()
    assert "row_offsets" not in huge_storage
    assert huge_storage["bitstreams"].shape == (ple_rows, bpb)
    assert huge_meta == meta
    huge.validate_cpu_slots({})

    # 64-bit row_slice_plan and col_slice_plan work past int32 byte offsets.
    p0 = huge.row_slice_plan(0, 1)
    p1 = huge.row_slice_plan(1, 2)
    p_tail = huge.row_slice_plan(ple_rows - 16, ple_rows)
    assert p0.slots["bitstreams"] == SlotSpan(0, (1, bpb))
    assert p1.slots["bitstreams"] == SlotSpan(bpb, (1, bpb))
    assert p_tail.slots["bitstreams"] == SlotSpan((ple_rows - 16) * bpb, (16, bpb))
    assert "row_offsets" not in p_tail.slots

    huge_2blk = _meta_uniform(total_rows, blocks=2)
    col_plan = huge_2blk.col_slice_plan(0, 128)
    assert col_plan.slots["bitstreams"] == StridedSlotSpan(
        offset=0, chunk=bpb, stride=2 * bpb, num_chunks=total_rows, shape=(total_rows, bpb)
    )

    # Row-sharding on meta stays uniform and preserves shape.
    tail_shard = shard_quantized_weight(huge, dim=0, start=ple_rows - 16, length=16)
    assert tail_shard.shape == (16, 128)
    assert "row_offsets" not in tail_shard.as_storage()[0]

    # FakeTensor uniform construction and cat_plan also succeed past int32.
    with FakeTensorMode():
        fake_a = ConvRotTrellisTensor.from_storage(
            {
                "bitstreams": torch.empty((shard_rows, bpb), dtype=torch.uint8),
                "block_scales": torch.empty((shard_rows, 1), dtype=torch.uint8),
                "scale": torch.empty((shard_rows, 1), dtype=torch.float32),
            },
            meta,
        )
        fake_b = ConvRotTrellisTensor.from_storage(
            {
                "bitstreams": torch.empty((shard_rows, bpb), dtype=torch.uint8),
                "block_scales": torch.empty((shard_rows, 1), dtype=torch.uint8),
                "scale": torch.empty((shard_rows, 1), dtype=torch.float32),
            },
            meta,
        )
        fake_plan = QuantizedWeight.cat_plan([fake_a, fake_b], dim=0)
        assert "row_offsets" not in fake_plan.slots
        fake_merged = torch.cat([fake_a, fake_b], dim=0)
        assert fake_merged.shape == (total_rows, 128)

    # Materializing int32 row_offsets (promotion to variable-row or mixed cat/stack_plan)
    # must still fail closed with ValueError.
    v_small = make_trellis_2d(4, 128, block_size=128, group_size=64, widths=(64, 80))
    v_meta = v_small.to("meta")
    other_width = _meta_uniform(shard_rows, width=64)
    other_width_total = _meta_uniform(total_rows, width=64)
    for bad_call in (
        lambda: huge.align_storage_layout_plan(v_meta),
        lambda: huge.align_storage_layout(v_meta),
        lambda: QuantizedWeight.cat_plan([shard_a, other_width], dim=0),
        lambda: QuantizedWeight.cat_plan(
            [huge, v_meta], dim=0, cpu_slots=[None, {"row_offsets": v_small.row_offsets}]
        ),
        lambda: QuantizedWeight.stack_plan([merged, other_width_total], dim=0),
    ):
        with pytest.raises(ValueError, match="exceed int32 range"):
            bad_call()
