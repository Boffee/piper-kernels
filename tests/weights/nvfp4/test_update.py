"""Numerics, mutation, and workspace coverage for fused NVFP4 weight updates."""

import subprocess
import sys

import pytest
import torch
from _accelerators import blackwell_cuda_available

from piper_kernels.weights.convrot._rotation import rotate_groups
from piper_kernels.weights.convrot.nvfp4 import ConvRotNVFP4Tensor
from piper_kernels.weights.nvfp4 import PiperNVFP4Tensor, _layout

_CUDA_AVAILABLE = blackwell_cuda_available()
gpu = [
    pytest.mark.gpu,
    pytest.mark.skipif(not _CUDA_AVAILABLE, reason="requires Blackwell CUDA"),
]


def _weight(
    group_size=0,
    *,
    dtype=torch.bfloat16,
    two_level=True,
    swizzled=True,
    high_first=False,
    rows=33,
    features=768,
    device="cuda",
):
    generator = torch.Generator().manual_seed(511)
    source = torch.randn(rows, features, dtype=torch.float32, generator=generator)
    source = source.to(torch.bfloat16 if dtype is torch.float16 else dtype)
    cls = ConvRotNVFP4Tensor if group_size else PiperNVFP4Tensor
    weight = cls.from_hp(
        source,
        compute_per_tensor_scale=two_level,
        is_swizzled_scales=swizzled,
        **({"group_size": group_size} if group_size else {}),
    ).to(device=device, dtype=dtype)
    if high_first:
        weight.qdata.copy_(_layout.swap_packed_pairs(weight.qdata))
        weight.high_first = True
    return weight


def _operands(weight, operation, *, rank=19, strided=False):
    generator = torch.Generator(device=weight.device).manual_seed(901)

    def operand(rows, columns):
        value = torch.randn(
            (columns, rows) if strided else (rows, columns),
            device=weight.device,
            dtype=weight.dtype,
            generator=generator,
        )
        return value.t() if strided else value

    rows, features = weight.shape
    if operation == "add":
        return (operand(rows, features),)
    return operand(rows, rank), operand(rank, features)


def _merged(weight, operands, operation, alpha, beta):
    base = PiperNVFP4Tensor.dequantize(weight, torch.float32)
    group_size = getattr(weight, "group_size", 0)
    update = rotate_groups(operands[-1].float(), group_size) if group_size else operands[-1].float()
    if operation == "addmm" and group_size and weight.device.type == "cuda":
        # The optimized dot deliberately retains native FP16/BF16 operands.
        # Model that hardware boundary, but keep dequantization and merging FP32.
        update = update.to(operands[-1].dtype).float()
    if operation == "add":
        return torch.add(base * beta, update, alpha=alpha)
    # Use FP32 accumulation as the oracle instead of inheriting cuBLAS's
    # reduced-precision BF16 GEMM choices before the NVFP4 quantization boundary.
    return torch.addmm(
        base.float(),
        operands[0].float(),
        update.float(),
        alpha=alpha,
        beta=beta,
    )


def _apply(weight, operands, operation, *, alpha=0.375, beta=0.25, seed=None):
    kwargs = {"alpha": alpha, "beta": beta}
    if seed is not None:
        kwargs["rounding_seed"] = seed
    return getattr(weight, f"{operation}_")(*operands, **kwargs)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_merge_retains_update_smaller_than_bfloat16_ulp(device):
    weight = PiperNVFP4Tensor.from_hp(
        torch.ones(1, 16, device=device, dtype=torch.bfloat16),
        compute_per_tensor_scale=True,
        is_swizzled_scales=True,
    )
    base = weight.dequantize(torch.float32)
    previous_scale = weight.per_tensor_scale.clone()
    update = torch.ones_like(base, dtype=torch.bfloat16)
    expected_scale = _layout.per_tensor_amax_to_scale((base + 2**-10).abs().amax())

    weight.add_(update, alpha=2**-10)

    assert weight.per_tensor_scale > previous_scale
    torch.testing.assert_close(weight.per_tensor_scale, expected_scale, rtol=2e-7, atol=0)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_update_retains_subnormal_block_scales_and_handles_underflow(device):
    source = torch.tensor([0.0, 0.001, 6 / 512, 1 / 32, 3 / 32, 2688.0], device=device)
    source = source.unsqueeze(1).expand(-1, 64).contiguous()
    weight = PiperNVFP4Tensor.from_hp(
        torch.zeros_like(source),
        compute_per_tensor_scale=True,
        is_swizzled_scales=True,
    )

    weight.add_(source)

    # The largest block fixes the global scale at one, while smaller blocks
    # exercise zero, underflow, subnormal, and smallest-normal E4M3 scales.
    torch.testing.assert_close(weight.per_tensor_scale, source.new_tensor(1.0), rtol=0, atol=0)
    scales = source.new_tensor([0.0, 0.0, 1 / 512, 3 / 512, 1 / 64, 448.0])
    torch.testing.assert_close(
        weight.get_hp_scales(), scales.unsqueeze(1).expand(-1, 4), rtol=0, atol=0
    )
    assert not weight.qdata[0].count_nonzero()
    assert (weight.qdata[1:] == 0x77).all()
    torch.testing.assert_close(
        weight.dequantize(), (6 * scales).unsqueeze(1).expand_as(source), rtol=0, atol=0
    )


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
@pytest.mark.parametrize("operation", ["add", "addmm"])
@pytest.mark.parametrize(
    ("group_size", "dtype"),
    [(0, torch.float32)]
    + [(group, dtype) for group in (0, 16, 64, 256) for dtype in (torch.bfloat16, torch.float16)],
)
def test_update_matches_quantized_dense_reference(device, operation, group_size, dtype):
    weight = _weight(group_size, dtype=dtype, device=device)
    operands = _operands(weight, operation, strided=True)
    merged = _merged(weight, operands, operation, 0.375, 0.25)
    global_scale = _layout.per_tensor_amax_to_scale(merged.float().abs().amax()).clamp_min(
        _layout.MIN_WEIGHT_GLOBAL_SCALE
    )
    expected = PiperNVFP4Tensor.from_hp(
        merged.float(),
        per_tensor_scale=global_scale,
        is_swizzled_scales=True,
    )
    storages = (weight.qdata, weight.scale, weight.per_tensor_scale)
    versions = tuple(value._version for value in storages)

    assert _apply(weight, operands, operation) is weight

    assert all(
        actual is old
        for actual, old in zip(
            (weight.qdata, weight.scale, weight.per_tensor_scale),
            storages,
            strict=True,
        )
    )
    assert all(value._version > version for value, version in zip(storages, versions, strict=True))
    torch.testing.assert_close(weight.per_tensor_scale, global_scale, rtol=0.008, atol=1e-7)
    actual = PiperNVFP4Tensor.dequantize(weight, torch.float32)
    expected_dense = expected.dequantize(torch.float32)
    # Different GEMM/rotation reduction orders can move a value across a code boundary.
    relative_rmse = (
        actual - expected_dense
    ).square().mean().sqrt() / expected_dense.square().mean().sqrt()
    assert relative_rmse < 0.035
    assert (weight.qdata != expected.qdata).float().mean() < 0.015


@pytest.mark.parametrize("operation", ["add", "addmm"])
@pytest.mark.parametrize("group_size", [0, 64])
@pytest.mark.parametrize("two_level", [False, True])
@pytest.mark.parametrize("swizzled", [False, True])
@pytest.mark.parametrize("high_first", [False, True])
@pytest.mark.gpu
@pytest.mark.skipif(not _CUDA_AVAILABLE, reason="requires Blackwell CUDA")
def test_seeded_updates_preserve_layout_scales_and_rng(
    operation,
    group_size,
    two_level,
    swizzled,
    high_first,
):
    weight = _weight(group_size, two_level=two_level, swizzled=swizzled, high_first=high_first)
    operands = _operands(weight, operation, rank=65, strided=True)
    replay, other, deterministic = (weight.clone() for _ in range(3))
    cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
    seed = (1 << 64) - 1

    _apply(weight, operands, operation, seed=seed)
    _apply(replay, operands, operation, seed=seed)
    _apply(other, operands, operation, seed=seed - 1)
    _apply(deterministic, operands, operation)

    assert torch.equal(torch.get_rng_state(), cpu_rng)
    assert torch.equal(torch.cuda.get_rng_state(), cuda_rng)
    assert torch.equal(weight.qdata, replay.qdata)
    assert not torch.equal(weight.qdata, other.qdata)
    assert not torch.equal(weight.qdata, deterministic.qdata)
    for result in (replay, other, deterministic):
        assert torch.equal(weight.scale.view(torch.uint8), result.scale.view(torch.uint8))
        if two_level:
            assert torch.equal(weight.per_tensor_scale, result.per_tensor_scale)
        else:
            assert result.per_tensor_scale is None
    merged = _merged(
        _weight(group_size, two_level=two_level, swizzled=swizzled, high_first=high_first),
        operands,
        operation,
        0.375,
        0.25,
    )
    actual = PiperNVFP4Tensor.dequantize(weight, torch.float32)
    assert (actual - merged).square().mean().sqrt() / merged.float().square().mean().sqrt() < 0.2


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
@pytest.mark.parametrize("operation", ["add", "addmm"])
@pytest.mark.parametrize("group_size", [0, 256])
def test_zero_coefficients_skip_nonfinite_inputs_and_no_op_preserves_versions(
    device, operation, group_size
):
    weight = _weight(group_size, device=device)
    before = weight.dequantize(torch.float32)
    operands = tuple(value.fill_(float("nan")) for value in _operands(weight, operation))
    versions = (weight.qdata._version, weight.scale._version, weight.per_tensor_scale._version)
    _apply(weight, operands, operation, alpha=0, beta=1, seed=1)
    assert versions == (
        weight.qdata._version,
        weight.scale._version,
        weight.per_tensor_scale._version,
    )
    _apply(weight, operands, operation, alpha=0, beta=-0.5, seed=1)
    torch.testing.assert_close(weight.dequantize(torch.float32), -0.5 * before)
    _apply(weight, operands, operation, alpha=0, beta=0, seed=1)
    assert torch.equal(weight.qdata, torch.zeros_like(weight.qdata))
    assert torch.isfinite(weight.per_tensor_scale).all()
    assert (weight.per_tensor_scale > 0).all()
    assert not weight.dequantize().any()


@pytest.mark.gpu
@pytest.mark.skipif(not _CUDA_AVAILABLE, reason="requires Blackwell CUDA")
def test_stochastic_rounding_is_unbiased_and_preserves_exact_codes():
    weight = _weight(two_level=False, swizzled=False, dtype=torch.float32, rows=8192, features=16)
    weight.qdata.zero_()
    levels = torch.tensor(
        [
            0.125,
            0.375,
            0.75,
            1.25,
            1.75,
            2.5,
            3.5,
            5.0,
            -0.125,
            -0.375,
            -0.75,
            -1.25,
            -2.5,
            -5.0,
            0.0,
            6.0,
        ],
        device="cuda",
    )
    weight.add_(levels.expand(weight.shape), rounding_seed=765)
    actual = weight.dequantize()
    torch.testing.assert_close(actual.mean(dim=0), levels, atol=0.04, rtol=0)
    assert (actual[:, -2] == 0).all()
    assert (actual[:, -1] == 6).all()
    assert (weight.scale.float() == 1).all()


@pytest.mark.parametrize("operation", ["add", "addmm"])
@pytest.mark.parametrize(
    ("group_size", "rows", "features"), [(0, 1, 16), (16, 17, 48), (64, 129, 192)]
)
@pytest.mark.parametrize("swizzled", [False, True])
@pytest.mark.gpu
@pytest.mark.skipif(not _CUDA_AVAILABLE, reason="requires Blackwell CUDA")
def test_partial_tiles_and_negative_coefficients(operation, group_size, rows, features, swizzled):
    weight = _weight(group_size, rows=rows, features=features, swizzled=swizzled)
    operands = _operands(weight, operation, rank=3, strided=True)
    merged = _merged(weight, operands, operation, -0.5, -1)
    expected = PiperNVFP4Tensor.from_hp(
        merged.float(),
        per_tensor_scale=_layout.per_tensor_amax_to_scale(merged.abs().amax()),
        is_swizzled_scales=swizzled,
    )

    _apply(weight, operands, operation, alpha=-0.5, beta=-1)

    actual = PiperNVFP4Tensor.dequantize(weight, torch.float32)
    error = (actual - merged.float()).square().mean().sqrt()
    expected_error = (expected.dequantize(torch.float32) - merged.float()).square().mean().sqrt()
    assert error <= expected_error * 1.05 + 1e-6
    if swizzled:
        # Both valid and padded lanes retain canonical hardware scale storage.
        assert torch.equal(weight.scale.view(torch.uint8), expected.scale.view(torch.uint8))


@pytest.mark.parametrize("group_size", [0, 64])
@pytest.mark.gpu
@pytest.mark.skipif(not _CUDA_AVAILABLE, reason="requires Blackwell CUDA")
def test_addmm_zero_rank_and_zero_beta(group_size):
    weight = _weight(group_size)
    empty = _operands(weight, "addmm", rank=0)
    before = PiperNVFP4Tensor.dequantize(weight, torch.float32)
    weight.addmm_(*empty, beta=-1)
    after = PiperNVFP4Tensor.dequantize(weight, torch.float32)
    torch.testing.assert_close(after, -before, atol=0.04, rtol=0.02)

    operands = _operands(weight, "addmm")
    weight.scale.fill_(float("nan"))
    weight.per_tensor_scale.fill_(float("nan"))
    weight.addmm_(*operands, beta=0, rounding_seed=3)
    assert torch.isfinite(weight.dequantize()).all()
    assert weight.dequantize().any()


@pytest.mark.parametrize("operation", ["add", "addmm"])
@pytest.mark.parametrize("group_size", [0, 256])
@pytest.mark.gpu
@pytest.mark.skipif(not _CUDA_AVAILABLE, reason="requires Blackwell CUDA")
def test_stochastic_workspace_does_not_materialize_dense_weights(operation, group_size):
    weight = _weight(group_size, rows=2048, features=2048)
    operands = _operands(weight, operation, rank=16)
    _apply(weight, operands, operation, seed=123)
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()

    _apply(weight, operands, operation, seed=123)
    torch.cuda.synchronize()

    peak_scratch = torch.cuda.max_memory_allocated() - baseline
    # A single BF16 weight is 8 MiB; the fused path only allocates tile maxima.
    assert peak_scratch < 256 * 1024


@pytest.mark.parametrize("operation", ["add", "addmm"])
@pytest.mark.parametrize("group_size", [0, 64])
@pytest.mark.gpu
@pytest.mark.skipif(not _CUDA_AVAILABLE, reason="requires Blackwell CUDA")
def test_compiled_update_preserves_mutation(operation, group_size):
    weight = _weight(group_size)
    expected = weight.clone()
    operands = _operands(weight, operation)

    def update(value, *inputs):
        # Dynamo recognizes Tensor.add_ with its standard PyTorch signature.
        if operation == "add":
            return value.add_(*inputs, alpha=0.375)
        return _apply(value, inputs, operation)

    update(expected, *operands)
    result = torch.compile(update, fullgraph=True)(weight, *operands)

    assert result is weight
    assert torch.equal(weight.qdata, expected.qdata)
    assert torch.equal(weight.scale.view(torch.uint8), expected.scale.view(torch.uint8))


@pytest.mark.parametrize("operation", ["add", "addmm"])
@pytest.mark.parametrize("group_size", [0, 64])
@pytest.mark.parametrize("two_level", [False, True])
@pytest.mark.gpu
@pytest.mark.skipif(not _CUDA_AVAILABLE, reason="requires Blackwell CUDA")
def test_update_custom_op_fake_and_aot_dispatch(operation, group_size, two_level):
    weight = _weight(group_size, two_level=two_level)
    operands = _operands(weight, operation, strided=True)
    # Trigger lazy registration of the update custom ops through the public API.
    _apply(weight, operands, operation, alpha=0, beta=1)
    coefficients = (0.25, 0.375) if operation == "addmm" else (0.375,)

    result = torch.library.opcheck(
        getattr(torch.ops.piper_kernels, f"nvfp4_{operation}_").default,
        (
            weight.qdata,
            weight.scale,
            weight.per_tensor_scale,
            *operands,
            group_size,
            *coefficients,
            weight.is_swizzled_scales,
            weight.high_first,
            123,
        ),
        kwargs={"beta": 0.25} if operation == "add" else {},
        # PyTorch's schema checker uses allclose, which lacks FP8 CUDA support.
        # The end-to-end update tests check storage mutation directly.
        test_utils=("test_faketensor", "test_aot_dispatch_dynamic"),
    )

    assert set(result.values()) == {"SUCCESS"}


@pytest.mark.parametrize("operation", ["add", "addmm"])
@pytest.mark.parametrize("group_size", [0, 64])
def test_aten_dispatch_and_invalid_inputs(operation, group_size):
    weight = _weight(group_size, device="cpu")
    expected = weight.clone()
    operands = _operands(weight, operation)
    _apply(expected, operands, operation, alpha=1, beta=1)
    op = torch.ops.aten.add_.Tensor if operation == "add" else torch.ops.aten.addmm_.default
    assert op(weight, *operands) is weight
    assert torch.equal(weight.qdata, expected.qdata)
    with pytest.raises(ValueError, match="logical dtype"):
        _apply(weight, tuple(value.float() for value in operands), operation)
    with pytest.raises((TypeError, ValueError), match="unsigned 64-bit"):
        _apply(weight, operands, operation, seed=-1)
    with pytest.raises(RuntimeError, match="does not support autograd"):
        _apply(weight, tuple(value.requires_grad_() for value in operands), operation)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
@pytest.mark.parametrize("seed", [(1 << 64) - 1, 1 << 63, (1 << 63) + 12345])
def test_updates_replay_for_seeds_above_the_signed_range(device, seed):
    # These cross the operator schema's int64 as a narrowed scalar. Nothing
    # below the entry point may narrow them a second time.
    def updated():
        weight = _weight(device=device)
        update = torch.randn(
            weight.shape,
            dtype=torch.bfloat16,
            device=device,
            generator=torch.Generator(device=device).manual_seed(21),
        )
        weight.add_(update, beta=-0.5, alpha=0.5, rounding_seed=seed)
        return weight.qdata.clone()

    first = updated()
    assert torch.equal(first, updated())


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
@pytest.mark.parametrize("group_size", [0, 64])
def test_add_zero_beta_ignores_base_values(device, group_size):
    weight = _weight(group_size, device=device)
    expected = weight.clone()
    (update,) = _operands(weight, "add")
    expected.add_(update, beta=0, rounding_seed=3)
    weight.scale.fill_(float("nan"))
    weight.per_tensor_scale.fill_(float("nan"))
    weight.add_(update, beta=0, rounding_seed=3)
    assert torch.equal(weight.qdata, expected.qdata)
    # Swizzled padding is not part of the logical scale data and need not be overwritten.
    torch.testing.assert_close(weight.get_hp_scales(), expected.get_hp_scales())
    torch.testing.assert_close(weight.per_tensor_scale, expected.per_tensor_scale)


@pytest.mark.parametrize("group_size", [0, 64])
@pytest.mark.parametrize(
    ("value", "error"),
    [(float("nan"), ValueError), (float("inf"), ValueError), (1j, TypeError), (None, TypeError)],
)
@pytest.mark.parametrize("coefficient", ["alpha", "beta"])
@pytest.mark.parametrize("operation", ["add", "addmm"])
def test_updates_reject_invalid_coefficients_before_mutation(
    group_size, operation, coefficient, value, error
):
    weight = _weight(group_size, device="cpu")
    versions = (weight.qdata._version, weight.scale._version, weight.per_tensor_scale._version)
    with pytest.raises(error, match=f"{coefficient} must be"):
        _apply(weight, _operands(weight, operation), operation, **{"alpha": 0, coefficient: value})
    assert versions == (
        weight.qdata._version,
        weight.scale._version,
        weight.per_tensor_scale._version,
    )


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
@pytest.mark.parametrize("operation", ["add", "addmm"])
@pytest.mark.parametrize("group_size", [0, 64])
def test_flat_1d_scale_updates_match_2d_and_reject_non_scalar_global_scale(
    device, operation, group_size
):
    weight_2d = _weight(group_size, rows=32, features=128, device=device)
    weight_1d = type(weight_2d).from_storage(
        {**weight_2d.as_storage()[0], "scale": weight_2d.scale.clone().reshape(-1)},
        weight_2d.as_storage()[1],
    )
    weight_1d.qdata = weight_2d.qdata.clone()
    assert weight_1d.per_tensor_scale is not None
    weight_1d.per_tensor_scale = weight_2d.per_tensor_scale.clone()
    operands = _operands(weight_2d, operation, rank=8)

    scale_storage = weight_1d.scale
    _apply(weight_2d, operands, operation, seed=77)
    _apply(weight_1d, operands, operation, seed=77)

    assert weight_1d.scale is scale_storage
    assert weight_1d.scale.ndim == 1
    assert torch.equal(weight_1d.qdata, weight_2d.qdata)
    assert torch.equal(
        weight_1d.scale.view(torch.uint8), weight_2d.scale.reshape(-1).view(torch.uint8)
    )
    torch.testing.assert_close(
        weight_1d.per_tensor_scale, weight_2d.per_tensor_scale, rtol=0, atol=0
    )

    bad = _weight(group_size, rows=32, features=128, device=device)
    bad.per_tensor_scale = torch.ones((1,), device=device, dtype=torch.float32)
    qdata_version = bad.qdata._version
    with pytest.raises(ValueError, match="per_tensor_scale"):
        _apply(bad, operands, operation)
    assert bad.qdata._version == qdata_version


def test_updates_register_opcheck_and_trace_under_faketensor_without_triton() -> None:
    script = """
import builtins
import importlib.util
import sys

original_import = builtins.__import__
original_find_spec = importlib.util.find_spec

def without_triton(name, *args, **kwargs):
    if name == "triton" or name.startswith("triton."):
        raise ModuleNotFoundError("Triton intentionally unavailable", name="triton")
    return original_import(name, *args, **kwargs)

def find_spec(name, *args, **kwargs):
    if name == "triton" or name.startswith("triton."):
        return None
    return original_find_spec(name, *args, **kwargs)

builtins.__import__ = without_triton
importlib.util.find_spec = find_spec

import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx
from piper_kernels.weights.convrot.nvfp4 import ConvRotNVFP4Tensor
from piper_kernels.weights.nvfp4 import PiperNVFP4Tensor

plain = PiperNVFP4Tensor.from_hp(
    torch.randn(16, 64, dtype=torch.bfloat16),
    compute_per_tensor_scale=True,
    is_swizzled_scales=True,
)
rotated = ConvRotNVFP4Tensor.from_hp(
    torch.randn(16, 64, dtype=torch.bfloat16),
    group_size=16,
    compute_per_tensor_scale=True,
    is_swizzled_scales=True,
)
for weight in (plain, rotated):
    weight.add_(torch.ones(16, 64, dtype=torch.bfloat16), alpha=0.25)
    weight.addmm_(
        torch.ones(16, 2, dtype=torch.bfloat16),
        torch.ones(2, 64, dtype=torch.bfloat16),
        alpha=0.25,
    )
assert "triton" not in sys.modules

add_op = torch.ops.piper_kernels.nvfp4_add_.default
addmm_op = torch.ops.piper_kernels.nvfp4_addmm_.default
for op, args, kwargs in (
    (
        add_op,
        (
            plain.qdata,
            plain.scale,
            plain.per_tensor_scale,
            torch.ones(16, 64, dtype=torch.bfloat16),
            0,
            0.25,
            plain.is_swizzled_scales,
            plain.high_first,
            123,
        ),
        {"beta": 0.5},
    ),
    (
        addmm_op,
        (
            rotated.qdata,
            rotated.scale,
            rotated.per_tensor_scale,
            torch.ones(16, 2, dtype=torch.bfloat16),
            torch.ones(2, 64, dtype=torch.bfloat16),
            16,
            0.5,
            0.25,
            rotated.is_swizzled_scales,
            rotated.high_first,
            123,
        ),
        {},
    ),
):
    result = torch.library.opcheck(
        op,
        args,
        kwargs=kwargs,
        test_utils=("test_faketensor", "test_aot_dispatch_dynamic"),
    )
    assert set(result.values()) == {"SUCCESS"}

torch.version.hip = None
torch.cuda.get_device_capability = lambda _device=None: (12, 0)
with FakeTensorMode() as fake_mode:
    for weight in (plain, rotated):
        fake_weight = fake_mode.from_tensor(weight).to("cuda")
        fake_update = torch.empty((16, 64), device="cuda", dtype=torch.bfloat16)
        fake_mat1 = torch.empty((16, 2), device="cuda", dtype=torch.bfloat16)
        fake_mat2 = torch.empty((2, 64), device="cuda", dtype=torch.bfloat16)
        add_graph = make_fx(lambda u: fake_weight.add_(u, beta=0.5, alpha=0.25, rounding_seed=7))(
            fake_update
        )
        addmm_graph = make_fx(
            lambda a, b: fake_weight.addmm_(a, b, beta=0.5, alpha=0.25, rounding_seed=7)
        )(fake_mat1, fake_mat2)
        assert any(node.target is add_op for node in add_graph.graph.nodes)
        assert any(node.target is addmm_op for node in addmm_graph.graph.nodes)

assert "triton" not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stdout + result.stderr
