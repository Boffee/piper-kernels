"""AMD support boundaries and on-device coverage of the shared INT8 contract."""

import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from _accelerators import (
    ensure_convrot_int8_linear_ops,
    exact_gfx1201_available,
    mock_rocm_target,
    mock_triton_driver,
)
from _compile_capture import TargetCapturePass
from _oracles import apply_activation, dynamic_quantize_rows, rotate_groups
from _triton_inspection import capture_triton_launches
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils._python_dispatch import TorchDispatchMode

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops import Activation, linear_projections
from piper_kernels.ops._linear.convrot.int8 import dispatch as int8_dispatch
from piper_kernels.ops._linear.convrot.int8 import reference
from piper_kernels.ops._linear.convrot.int8._amd import backend as amd_backend_mod
from piper_kernels.ops._linear.convrot.int8._amd import tuning as amd_tuning
from piper_kernels.weights import ConvRotInt8Tensor

amd_backend = amd_backend_mod.BACKEND

pytestmark = pytest.mark.skipif(
    sys.platform not in ("linux", "win32"), reason="requires Linux or Windows ROCm"
)

_gpu = pytest.mark.skipif(
    torch.version.hip is None or not torch.cuda.is_available(),
    reason="requires a supported ROCm GPU",
)


def _routes_updates_to_triton(rows: int = 2, width: int = 256) -> bool:
    """Return whether ``ConvRotInt8Tensor`` updates route ``(rows, width)`` to Triton custom ops."""
    add_op = torch.ops.piper_kernels.convrot_int8_add_.default
    addmm_op = torch.ops.piper_kernels.convrot_int8_addmm_.default
    dispatched: list[object] = []

    class RecordUpdateOps(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func in (add_op, addmm_op):
                dispatched.append(func)
            return func(*args, **(kwargs or {}))

    with FakeTensorMode():
        weight = ConvRotInt8Tensor.from_quantized(
            torch.empty(rows, width, dtype=torch.int8, device="cuda"),
            torch.ones(rows, 1, dtype=torch.float32, device="cuda"),
            group_size=64,
            logical_dtype=torch.bfloat16,
        )
        update = torch.empty(rows, width, dtype=torch.bfloat16, device="cuda")
        mat1 = torch.empty(rows, 4, dtype=torch.bfloat16, device="cuda")
        mat2 = torch.empty(4, width, dtype=torch.bfloat16, device="cuda")
        with RecordUpdateOps():
            weight.add_(update)
            weight.addmm_(mat1, mat2)
    return dispatched == [add_op, addmm_op]


@pytest.mark.parametrize("architecture", ["gfx1200", "gfx1201"])
@pytest.mark.parametrize("platform", ["linux", "win32", "darwin"])
def test_amd_selection_and_independent_auxiliary_support(monkeypatch, architecture, platform):
    monkeypatch.setattr(sys, "platform", platform)
    mock_rocm_target(monkeypatch, architecture)
    mock_triton_driver(monkeypatch, backend="hip", arch=architecture)
    value = SimpleNamespace(device=torch.device("cuda"), shape=(2, 256), numel=lambda: 512)
    supported = platform in ("linux", "win32")
    assert (int8_dispatch.select_linear_backend(value) is not None) is supported
    assert _routes_updates_to_triton()


@pytest.mark.parametrize(
    "target",
    [
        AcceleratorTarget("hip"),
        AcceleratorTarget("hip", "gfx942"),
        AcceleratorTarget("hip", "gfx1036"),
        AcceleratorTarget("hip", "gfx1100"),
        AcceleratorTarget("hip", "gfx1151"),
        AcceleratorTarget("hip", "gfx9999"),
        AcceleratorTarget("cuda", "sm120"),
        AcceleratorTarget("cpu"),
    ],
)
def test_amd_policy_rejects_unvalidated_targets(target):
    assert amd_tuning.resolve_arch_tuning(target) is None
    with pytest.raises(ValueError, match="no optimized tuning"):
        amd_backend.select_execution_plan(target, in_features=256)


def test_amd_unvalidated_arch_rejects_linear_and_preparation(monkeypatch):
    mock_rocm_target(monkeypatch, "gfx1036")
    value = SimpleNamespace(device=torch.device("cuda"), shape=(2, 256), numel=lambda: 512)
    assert int8_dispatch.select_linear_backend(value) is None
    with pytest.raises(ValueError, match="optimized linear is unavailable"):
        int8_dispatch.require_linear_backend(value)
    assert _routes_updates_to_triton()


@pytest.mark.parametrize("width", [256, 2048, 4096, 5376, 8192, 9216, 12288, 16384, 32768, 49152])
def test_rdna4_preparation_policy(width):
    expected_fused_warps = {
        256: 1,
        2048: 8,
        4096: 16,
        5376: 8,
        8192: 16,
        9216: 16,
        12288: 16,
        16384: 16,
        32768: 16,
        49152: 4,
    }[width]
    plan = amd_backend.select_execution_plan(AcceleratorTarget("hip", "gfx1201"), in_features=width)
    assert plan.fuse_rotation_quantization is (width <= 32768)
    assert plan.fused_num_warps == expected_fused_warps
    if width <= 32768:
        chunk_size = plan.fused_num_warps * 256
        chunk_count = (width + chunk_size - 1) // chunk_size
        assert 1 <= chunk_count <= 8
        assert 256 <= chunk_size <= 4096
    assert 1 <= plan.fused_num_warps <= 16
    assert (plan.fused_num_warps & (plan.fused_num_warps - 1)) == 0
    assert plan.gemm_block_m > 0
    assert plan.gemm_block_n > 0
    assert plan.gemm_block_k > 0
    assert plan.gemm_num_stages >= 1


@pytest.mark.parametrize(
    ("architecture", "rows", "outputs", "width", "expected_nk"),
    [
        ("gfx1201", 4096, 6144, 16384, (128, 128)),
        ("gfx1201", 4096, 6144, 16448, (256, 64)),
        ("gfx1201", 2048, 2048, 8192, (128, 128)),
        ("gfx1201", 4096, 16384, 8192, (128, 128)),
        ("gfx1201", 4096, 2048, 24576, (128, 128)),
        ("gfx1201", 1024, 1024, 16384, (256, 64)),
        ("gfx1200", 4096, 6144, 16384, (256, 64)),
    ],
)
def test_amd_matmul_selects_wide_k_for_aligned_strides(
    architecture, rows, outputs, width, expected_nk
):
    plan = amd_backend.select_execution_plan(
        AcceleratorTarget("hip", architecture), in_features=width, rows=rows, out_features=outputs
    )
    assert (plan.gemm_block_n, plan.gemm_block_k) == expected_nk
    assert plan.gemm_group_m == 8


def test_gfx1201_short_batch_matmul_schedules():
    gfx1201 = AcceleratorTarget("hip", "gfx1201")
    gfx1200 = AcceleratorTarget("hip", "gfx1200")
    short_plans = {
        rows: amd_backend.select_execution_plan(
            gfx1201, in_features=5376, rows=rows, out_features=14336
        )
        for rows in (1, 16, 17, 32, 33, 64)
    }
    for rows, plan in short_plans.items():
        # Every short batch up to 64 rows stays on one ungrouped M tile so weights stream once.
        assert plan.gemm_block_m >= rows
        assert plan.gemm_group_m == 0

    wide_plan = amd_backend.select_execution_plan(
        gfx1201, in_features=5376, rows=65, out_features=14336
    )
    assert wide_plan.gemm_block_m == 128
    assert wide_plan.gemm_group_m == 8
    assert (
        short_plans[16].gemm_block_m
        < short_plans[17].gemm_block_m
        == short_plans[32].gemm_block_m
        < short_plans[33].gemm_block_m
        == short_plans[64].gemm_block_m
        < wide_plan.gemm_block_m
    )

    for rows, outputs in ((128, 5376), (128, 8192), (129, 5376)):
        plan = amd_backend.select_execution_plan(
            gfx1201, in_features=8192, rows=rows, out_features=outputs
        )
        assert plan.gemm_block_m == 128
        assert plan.gemm_group_m == 8

    assert amd_backend.select_execution_plan(
        gfx1200, in_features=5376, rows=32, out_features=5376
    ) == amd_backend.select_execution_plan(gfx1200, in_features=5376)


def test_gfx1201_accumulator_seed_fits_every_int8_partial_sum():
    target = AcceleratorTarget("hip", "gfx1201")
    seed = amd_backend.gemm_accumulator_seed(target, 4096, 64)
    assert seed > 0
    assert amd_backend.gemm_accumulator_seed(target, 4096, 63) == 0
    last_safe_width = (2**31 - 1 - seed) // (128 * 128)
    assert amd_backend.gemm_accumulator_seed(target, last_safe_width, 64) == seed
    assert amd_backend.gemm_accumulator_seed(target, last_safe_width + 1, 64) == 0
    assert amd_backend.gemm_accumulator_seed(AcceleratorTarget("hip", "gfx1200"), 4096, 64) == 0


@pytest.mark.parametrize(
    ("arch", "dtype", "rows", "outputs", "width", "stride", "expected"),
    [
        ("gfx1201", torch.bfloat16, 4096, 14336, 5376, 28672, True),
        ("gfx1201", torch.bfloat16, 2816, 16384, 6144, 32768, True),
        ("gfx1201", torch.bfloat16, 20480, 8192, 2048, 16384, True),
        ("gfx1201", torch.bfloat16, 20480, 14336, 5376, 28672, True),
        ("gfx1201", torch.float32, 20480, 14336, 5376, 28672, False),
        ("gfx1200", torch.bfloat16, 4096, 14336, 5376, 28672, False),
        ("gfx1201", torch.bfloat16, 4096, 6144, 8192, 12288, False),
        ("gfx1201", torch.bfloat16, 4096, 320, 512, 640, False),
        ("gfx1201", torch.bfloat16, 4096, 512, 224, 1024, False),
        ("gfx1201", torch.bfloat16, 100000, 14336, 5376, 28672, False),
    ],
)
def test_gfx1201_paired_matmul_selection_boundaries(
    arch, dtype, rows, outputs, width, stride, expected
):
    target = AcceleratorTarget("hip", arch)
    plan = amd_backend.select_execution_plan(
        target, in_features=width, rows=rows, out_features=outputs
    )
    assert (
        amd_backend.supports_paired_gemm(
            target,
            plan,
            dtype,
            rows=rows,
            in_features=width,
            out_features=outputs,
            output_row_stride=stride,
        )
        is expected
    )


def test_gfx1201_paired_matmul_respects_custom_plan():
    target = AcceleratorTarget("hip", "gfx1201")
    plan = replace(
        amd_backend.select_execution_plan(target, in_features=5376, rows=4096, out_features=14336),
        gemm_block_n=128,
    )
    assert not amd_backend.supports_paired_gemm(
        target,
        plan,
        torch.bfloat16,
        rows=4096,
        in_features=5376,
        out_features=14336,
        output_row_stride=28672,
    )


@pytest.mark.parametrize(
    ("arch", "dtype", "rows", "outputs", "width", "expected"),
    [
        ("gfx1201", torch.bfloat16, None, 14336, 5376, True),
        ("gfx1201", torch.float16, None, 16384, 6144, True),
        ("gfx1201", torch.bfloat16, 65, 14336, 5376, True),
        ("gfx1201", torch.bfloat16, 64, 14336, 5376, False),
        ("gfx1201", torch.bfloat16, 200000, 14336, 5376, False),
        ("gfx1201", torch.float32, None, 14336, 5376, False),
        ("gfx1200", torch.bfloat16, None, 14336, 5376, False),
        ("gfx1201", torch.bfloat16, 4096, 6144, 8192, False),
        ("gfx1201", torch.bfloat16, 4096, 320, 512, False),
        ("gfx1201", torch.bfloat16, 4096, 512, 224, False),
    ],
)
def test_gfx1201_swiglu_epilogue_selection_boundaries(arch, dtype, rows, outputs, width, expected):
    target = AcceleratorTarget("hip", arch)
    plan = amd_backend.select_execution_plan(
        target, in_features=width, rows=4096 if rows is None else rows, out_features=outputs
    )
    assert (
        amd_backend.supports_swiglu_epilogue(
            target,
            plan,
            dtype,
            in_features=width,
            out_features=outputs,
            rows=rows,
        )
        is expected
    )


@pytest.mark.gpu
@_gpu
def test_amd_projection_recovers_integer_sum_before_fp32_rounding():
    # 2**24 - 1 is exact in FP32, but its seeded sum crosses a binade.
    width = 4096
    a = torch.zeros(1024, width, device="cuda", dtype=torch.int8)
    b = torch.zeros(2048, width, device="cuda", dtype=torch.int8)
    a[:, :2048] = -128
    b[:, :2048] = -64
    a[:, 2048] = 1
    b[:, 2048] = -1
    amd = int8_dispatch.require_linear_backend(a)
    result = amd.linear_prepared(
        a, torch.ones(1024, device="cuda"), b, torch.ones(2048, device="cuda"), None, torch.float32
    )
    assert torch.equal(result, torch.full_like(result, 2**24 - 1))


@pytest.mark.gpu
@_gpu
@pytest.mark.parametrize(
    ("rows", "width", "columns"),
    [
        (1023, 256, 335),
        (1024, 256, 335),
        (1025, 256, 335),
        (2049, 256, 335),
        (1025, 4096, 1024),
        (1025, 8192, 2049),
    ],
)
@pytest.mark.parametrize("paired", [False, True])
def test_amd_projection_crosses_cache_group_and_tail_boundaries(rows, width, columns, paired):
    torch.manual_seed(893)
    qdata = torch.randint(-127, 128, (rows, width), device="cuda", dtype=torch.int8)
    scale = torch.rand(rows, device="cuda") * 0.01
    weights = [
        (
            torch.randint(-127, 128, (columns, width), device="cuda", dtype=torch.int8),
            torch.rand(columns, device="cuda") * 0.01,
            # Zero bias keeps this indexing regression bitwise-checkable against
            # separate PyTorch ops (nonzero bias may be fused into an FP32 FMA).
            torch.zeros(columns, device="cuda"),
        )
        for _ in range(2 if paired else 1)
    ]
    expected = []
    for weight, weight_scale, bias in weights:
        padded_weight = torch.nn.functional.pad(weight, (0, 0, 0, (-columns) % 8))
        value = torch._int_mm(qdata, padded_weight.T)[:, :columns].float()
        value = value * scale[:, None] * weight_scale[None, :]
        expected.append((value + bias).bfloat16())
    storage = torch.full(
        (rows, columns * len(weights) + 7), float("nan"), device="cuda", dtype=torch.bfloat16
    )
    output = storage[:, : columns * len(weights)]
    amd = int8_dispatch.require_linear_backend(qdata)
    actual = amd.linear_prepared(
        qdata,
        scale,
        weights[0][0],
        weights[0][1],
        weights[0][2],
        torch.bfloat16,
        out=output,
        second_projection=weights[1] if paired else None,
    )
    assert actual is output
    assert torch.equal(actual, torch.cat(expected, dim=-1))
    assert storage[:, columns * len(weights) :].isnan().all()


@pytest.mark.gpu
@_gpu
@pytest.mark.parametrize(
    ("dtype", "width", "activation"),
    [
        (torch.bfloat16, 256, None),
        (torch.float16, 2048, "gelu_tanh"),
        (torch.float32, 4096, "swiglu"),
        (torch.bfloat16, 5376, "gelu_tanh"),
        (torch.float16, 8192, "swiglu"),
        (torch.bfloat16, 9216, None),
        (torch.float32, 9216, "gelu_tanh"),
        (torch.bfloat16, 12288, "swiglu"),
        (torch.float16, 16384, None),
        (torch.bfloat16, 32768, "gelu_tanh"),
        (torch.float32, 32768, "swiglu"),
    ],
)
def test_amd_preparation_matches_rotation_and_populates_storage(dtype, width, activation):
    torch.manual_seed(721)
    raw_width = width * (2 if activation == "swiglu" else 1)
    # Noncontiguous input and multidimensional leading shape.
    value = torch.randn(2, 3, raw_width * 2, device="cuda", dtype=dtype)[..., ::2]
    output = (
        torch.empty(2, 3, width, device="cuda", dtype=torch.int8),
        torch.empty(2, 3, device="cuda"),
    )
    implementation = int8_dispatch.require_linear_backend(value)
    act = None if activation is None else getattr(Activation, activation)()
    actual = implementation.prepare_input(value, 256, activation=act, out=output)
    activated = apply_activation(value, activation)
    rotated = rotate_groups(activated.float(), 256)
    _, expected_scale = dynamic_quantize_rows(rotated)
    assert actual is output
    # Nearest rounding has half a quantization step of error. Allow a small
    # margin for FP32 activation/reduction ordering, not intermediate BF16 casts.
    decoded = actual[0].float() * actual[1][..., None]
    assert ((decoded - rotated.float()).abs() <= 0.51 * actual[1][..., None] + 1e-7).all()
    torch.testing.assert_close(
        actual[1], expected_scale.squeeze(-1), rtol=3e-7 if activation is None else 2e-5, atol=1e-7
    )


@pytest.mark.gpu
@_gpu
@pytest.mark.parametrize(
    ("group_size", "dtype", "activation"),
    [
        (16, torch.bfloat16, None),
        (16, torch.float16, "swiglu"),
        (64, torch.bfloat16, "gelu_tanh"),
        (64, torch.float32, None),
        (256, torch.bfloat16, "swiglu"),
        (256, torch.float16, "gelu_tanh"),
        (256, torch.float32, "swiglu"),
    ],
)
def test_amd_public_linear_matches_reference(group_size, dtype, activation):
    torch.manual_seed(83)
    k, n = 3 * group_size, 79
    qdata = torch.randint(-127, 128, (n, k), device="cuda", dtype=torch.int8)
    scale = torch.rand(n, 1, device="cuda") * 0.01
    bias = torch.randn(n * 2, device="cuda", dtype=torch.float32)[::2]
    value = torch.randn(129, k * (2 if activation == "swiglu" else 1), device="cuda", dtype=dtype)
    weight = ConvRotInt8Tensor.from_quantized(
        qdata, scale, group_size=group_size, logical_dtype=dtype
    )
    ensure_convrot_int8_linear_ops()
    act = None if activation is None else getattr(Activation, activation)()
    (actual,) = linear_projections(value, [(weight, bias)], activation=act)
    prepared = torch.ops.piper_kernels.convrot_int8_prepare_input(value, group_size, activation)
    expected = reference.linear_prepared(*prepared, qdata, scale, dtype, bias)
    torch.testing.assert_close(actual, expected, rtol=2 * torch.finfo(dtype).eps, atol=1e-6)
    rotated = rotate_groups(apply_activation(value, activation).float(), group_size)
    _, expected_scale = dynamic_quantize_rows(rotated)
    decoded = prepared[0].float() * prepared[1][..., None]
    assert ((decoded - rotated).abs() <= 0.51 * prepared[1][..., None] + 1e-7).all()
    torch.testing.assert_close(
        prepared[1],
        expected_scale.squeeze(-1),
        rtol=3e-7 if activation is None else 2e-5,
        atol=1e-7,
    )


@pytest.mark.gpu
@_gpu
@pytest.mark.parametrize(
    ("dtype", "width", "magnitude"),
    [
        (torch.bfloat16, 256, 0.0),
        (torch.float16, 256, 1e-6),
        (torch.float32, 9216, 1e-31),
        (torch.bfloat16, 9216, 0.0),
        (torch.float16, 16384, 1e-31),
        (torch.float32, 16384, 1e-6),
        (torch.bfloat16, 32768, 1e-31),
        (torch.float16, 32768, 0.0),
    ],
)
def test_amd_preparation_zero_and_tiny_scales(dtype, width, magnitude):
    ensure_convrot_int8_linear_ops()
    value = torch.zeros(2, width, device="cuda", dtype=dtype)
    value[:, 0] = magnitude
    actual = torch.ops.piper_kernels.convrot_int8_prepare_input(value, 256)
    rotated = rotate_groups(value.float(), 256)
    expected_qdata, expected_scale = dynamic_quantize_rows(rotated)
    expected = expected_qdata, expected_scale.squeeze(-1)
    assert torch.equal(actual[0], expected[0])
    torch.testing.assert_close(actual[1], expected[1], rtol=0, atol=0)


@pytest.mark.gpu
@_gpu
@pytest.mark.parametrize("width", [256, 9216, 16384, 32768])
def test_amd_scale_matches_pytorch_scalar_reciprocal_rounding(width):
    # 3.25 / 127 and 3.25 * float32(1 / 127) differ by one FP32 ULP.
    # A regular normalized Hadamard leaves this constant input unchanged.
    value = torch.full((2, width), 3.25, dtype=torch.bfloat16, device="cuda")
    ensure_convrot_int8_linear_ops()
    actual = torch.ops.piper_kernels.convrot_int8_prepare_input(value, 256)
    expected = reference.prepare_input(value, 256)
    assert torch.equal(actual[0], expected[0])
    assert torch.equal(actual[1], expected[1])


@pytest.mark.gpu
@_gpu
def test_amd_compiled_shared_preparation():
    ensure_convrot_int8_linear_ops()
    torch.manual_seed(294)
    weight = ConvRotInt8Tensor.from_hp(
        torch.randn(79, 256, device="cuda", dtype=torch.bfloat16), group_size=256
    )
    other = ConvRotInt8Tensor.from_hp(
        torch.randn(63, 256, device="cuda", dtype=torch.bfloat16), group_size=256
    )
    value = torch.randn(17, 256, device="cuda", dtype=torch.bfloat16)

    def project(value):
        return linear_projections(value, [weight, other])

    expected = project(value)
    capture = TargetCapturePass()
    call = torch.compile(project, fullgraph=True, options={"post_grad_custom_pre_pass": capture})
    call(value)
    with capture_triton_launches() as launched:
        actual = call(value)
    assert capture.targets.count(torch.ops.piper_kernels.convrot_int8_prepare_input.default) == 1
    assert (
        capture.targets.count(torch.ops.piper_kernels.convrot_int8_linear_projections.default) == 1
    )
    assert any("quantize" in name for name in launched)
    for result, reference_result in zip(actual, expected, strict=True):
        torch.testing.assert_close(result, reference_result, rtol=0, atol=0)


@pytest.mark.gpu
@_gpu
@pytest.mark.parametrize("rows", [1, 32, 33, 63, 64, 65, 128])
@pytest.mark.parametrize("paired", [False, True])
def test_amd_short_batch_projections_match_reference(rows, paired):
    ensure_convrot_int8_linear_ops()
    torch.manual_seed(913 + rows)
    width, columns = 512, 320
    dtype = torch.bfloat16
    x = torch.randn((rows, width), device="cuda", dtype=dtype)
    qdata, scale = torch.ops.piper_kernels.convrot_int8_prepare_input(x, 256)
    amd = int8_dispatch.require_linear_backend(qdata)
    weights = [
        (
            torch.randint(-127, 128, (columns, width), device="cuda", dtype=torch.int8),
            torch.rand(columns, device="cuda") * 0.02,
            torch.randn(columns, device="cuda", dtype=dtype),
        )
        for _ in range(2 if paired else 1)
    ]
    actual = amd.linear_prepared(
        qdata,
        scale,
        weights[0][0],
        weights[0][1],
        weights[0][2],
        dtype,
        second_projection=weights[1] if paired else None,
    )
    expected = torch.cat(
        [reference.linear_prepared(qdata, scale, w, ws, dtype, b) for w, ws, b in weights],
        dim=-1,
    )
    torch.testing.assert_close(actual, expected, rtol=2 * torch.finfo(dtype).eps, atol=1e-5)
    if not paired:
        weight = ConvRotInt8Tensor.from_quantized(
            weights[0][0], weights[0][1][:, None], group_size=256, logical_dtype=dtype
        )
        end_to_end = torch.nn.functional.linear(x, weight, weights[0][2])
        torch.testing.assert_close(end_to_end, expected, rtol=2 * torch.finfo(dtype).eps, atol=1e-5)


@pytest.mark.gpu
@pytest.mark.skipif(not exact_gfx1201_available(), reason="requires ROCm gfx1201")
@pytest.mark.parametrize(
    ("rows", "width", "columns", "expected_fused"),
    [
        (64, 256, 2560, False),
        (65, 256, 2560, True),
        (1024, 8192, 2048, False),
    ],
)
def test_gfx1201_swiglu_fallback_boundaries_match_reference(rows, width, columns, expected_fused):
    torch.manual_seed(917 + rows)
    dtype = torch.bfloat16
    qdata = torch.randint(-127, 128, (rows, width), device="cuda", dtype=torch.int8)
    scale = torch.rand(rows, device="cuda") * 0.01
    weights = [
        (
            torch.randint(-127, 128, (columns, width), device="cuda", dtype=torch.int8),
            torch.rand(columns, device="cuda") * 0.01,
            torch.randn(columns, device="cuda", dtype=torch.float32),
        )
        for _ in range(2)
    ]
    amd = int8_dispatch.require_linear_backend(qdata)
    assert (
        amd.supports_prepared_swiglu(weights[0][0], weights[1][0], dtype, rows=rows)
        is expected_fused
    )
    args = (qdata, scale, weights[0][0], weights[0][1], weights[0][2])
    second = weights[1]
    paired = amd.linear_prepared(*args, dtype, second_projection=second)
    up_part, gate_part = paired.chunk(2, dim=-1)
    expected = (up_part.float() * torch.nn.functional.silu(gate_part.float())).to(dtype)
    actual = amd.linear_prepared_swiglu(*args, second, dtype)
    if expected_fused:
        torch.testing.assert_close(
            actual,
            expected,
            rtol=2 * torch.finfo(dtype).eps,
            atol=torch.finfo(dtype).smallest_normal,
        )
    else:
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.gpu
@_gpu
@pytest.mark.parametrize(
    ("width", "group_size", "activation", "up_first", "static", "dtype"),
    [
        (35328, 64, None, False, False, torch.bfloat16),
        (35328, 256, None, False, True, torch.float16),
        (40960, 64, None, False, True, torch.bfloat16),
        (35328, 64, "gelu_tanh", False, True, torch.float16),
        (35328, 256, "gelu_tanh", False, False, torch.bfloat16),
        (40960, 64, "gelu_tanh", False, False, torch.float16),
        (35328, 64, "swiglu", False, False, torch.bfloat16),
        (35328, 256, "swiglu", False, True, torch.float16),
        (40960, 64, "swiglu", True, False, torch.bfloat16),
        (35328, 64, "swiglu", True, True, torch.float16),
    ],
)
def test_amd_wide_k_split_k_preparation_matches_reference_and_preserves_storage(
    width, group_size, activation, up_first, static, dtype
):
    ensure_convrot_int8_linear_ops()
    torch.manual_seed(1103 + width + group_size)
    raw_width = width * (2 if activation == "swiglu" else 1)
    value = torch.randn(3, raw_width, device="cuda", dtype=dtype)
    q_storage = torch.full((3 * width + 7,), 77, device="cuda", dtype=torch.int8)
    s_storage = torch.full((3 + 7,), -77.0, device="cuda", dtype=torch.float32)
    output = (q_storage[3:-4].reshape(3, width), s_storage[3:-4].reshape(3))
    input_scale = torch.tensor(0.035, device="cuda", dtype=torch.float32) if static else None

    implementation = int8_dispatch.require_linear_backend(value)
    act = (
        None
        if activation is None
        else (
            Activation.swiglu(up_first=up_first)
            if activation == "swiglu"
            else Activation.gelu_tanh()
        )
    )
    with capture_triton_launches() as launched:
        actual = implementation.prepare_input(
            value,
            group_size,
            input_scale,
            activation=act,
            out=output,
        )
    assert actual is output
    assert "convrot_int8_rotate_quantize_rows_kernel" not in launched
    assert launched == (
        ["convrot_int8_rotate_quantize_split_k_kernel"]
        if static
        else [
            "convrot_int8_rotate_quantize_split_k_kernel",
            "convrot_int8_quantize_split_k_rows_kernel",
        ]
    )
    activated = apply_activation(value.float(), activation, up_first=up_first)
    expected_q, expected_s = reference.prepare_input(activated, group_size, input_scale)
    assert (actual[0].short() - expected_q.short()).abs().max().item() <= 1
    torch.testing.assert_close(
        actual[1], expected_s, rtol=3e-7 if activation is None else 2e-5, atol=1e-7
    )
    assert (q_storage[:3] == 77).all()
    assert (q_storage[-4:] == 77).all()
    assert (s_storage[:3] == -77.0).all()
    assert (s_storage[-4:] == -77.0).all()


def _device_streaming_rows() -> int:
    """Return a batch size guaranteed to exceed the active ROCm device's streaming cutoff."""
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    arch = getattr(props, "gcnArchName", "").split(":", 1)[0].lower()
    multiplier = 4 if arch.startswith(("gfx11", "gfx12")) else 2
    return max(256, multiplier * props.multi_processor_count)


@pytest.mark.gpu
@_gpu
def test_amd_wide_k_streaming_and_chunked_split_k_match_reference():
    ensure_convrot_int8_linear_ops()
    torch.manual_seed(1207)
    stream_rows = _device_streaming_rows()
    # Large batch at/above the device's streaming cutoff takes the zero-workspace 1-kernel path
    # for widths above the K <= 32768 single-pass limit.
    width = 40960
    group_size = 64
    value = torch.randn(stream_rows, 2 * width, device="cuda", dtype=torch.bfloat16)

    with capture_triton_launches() as launched:
        actual_q, actual_s = torch.ops.piper_kernels.convrot_int8_prepare_input(
            value, group_size, "swiglu"
        )
    assert launched == ["convrot_int8_rotate_quantize_streaming_rows_kernel"]
    expected_q, expected_s = reference.prepare_input(
        apply_activation(value.float(), "swiglu"), group_size
    )
    assert (actual_q.short() - expected_q.short()).abs().max().item() <= 1
    torch.testing.assert_close(actual_s, expected_s, rtol=2e-5, atol=1e-7)

    # Streaming-K also handles non-multiple-of-2048 width, up_first=True, and storage guards.
    stream_width = 35328
    stream_x = torch.randn(stream_rows, 2 * stream_width, device="cuda", dtype=torch.bfloat16)
    q_storage = torch.full((stream_rows * stream_width + 7,), 55, device="cuda", dtype=torch.int8)
    s_storage = torch.full((stream_rows + 7,), -55.0, device="cuda", dtype=torch.float32)
    stream_out = (
        q_storage[3:-4].reshape(stream_rows, stream_width),
        s_storage[3:-4].reshape(stream_rows),
    )
    implementation = int8_dispatch.require_linear_backend(stream_x)
    with capture_triton_launches() as launched:
        actual_stream = implementation.prepare_input(
            stream_x, group_size, activation=Activation.swiglu(up_first=True), out=stream_out
        )
    assert actual_stream is stream_out
    assert launched == ["convrot_int8_rotate_quantize_streaming_rows_kernel"]
    exp_stream_q, exp_stream_s = reference.prepare_input(
        apply_activation(stream_x.float(), "swiglu", up_first=True), group_size
    )
    assert (actual_stream[0].short() - exp_stream_q.short()).abs().max().item() <= 1
    torch.testing.assert_close(actual_stream[1], exp_stream_s, rtol=2e-5, atol=1e-7)
    assert (q_storage[:3] == 55).all()
    assert (q_storage[-4:] == 55).all()
    assert (s_storage[:3] == -55.0).all()
    assert (s_storage[-4:] == -55.0).all()

    # Small batch (16 < streaming cutoff on every ROCm GPU) with ultra-wide K
    # (16 * 589824 * 4 = 36 MiB > 32 MiB cap) exercises multi-chunk 2-stage Split-K batching.
    chunk_x = torch.randn(16, 589824, device="cuda", dtype=torch.bfloat16)
    with capture_triton_launches() as launched:
        chunk_q, chunk_s = torch.ops.piper_kernels.convrot_int8_prepare_input(chunk_x, 256)
    assert launched.count("convrot_int8_rotate_quantize_split_k_kernel") >= 2
    assert launched.count("convrot_int8_quantize_split_k_rows_kernel") >= 2
    exp_chunk_q, exp_chunk_s = reference.prepare_input(chunk_x.float(), 256)
    assert (chunk_q.short() - exp_chunk_q.short()).abs().max().item() <= 1
    torch.testing.assert_close(chunk_s, exp_chunk_s, rtol=3e-7, atol=1e-7)


@pytest.mark.gpu
@_gpu
def test_amd_wide_k_compile_cudagraph_and_end_to_end_linear():
    ensure_convrot_int8_linear_ops()
    torch.manual_seed(1208)
    group_size = 64
    graph_width = 35328
    stream_rows = _device_streaming_rows()

    # Fullgraph torch.compile and CUDA Graph capture/replay for both Split-K (M=8) and
    # Streaming-K (M=stream_rows) on a non-multiple-of-2048 width.
    replay_x: torch.Tensor | None = None
    replay_ref_q: torch.Tensor | None = None
    replay_ref_s: torch.Tensor | None = None
    for batch_rows in (8, stream_rows):
        graph_x = torch.randn(batch_rows, graph_width, device="cuda", dtype=torch.bfloat16)
        eager_q, eager_s = torch.ops.piper_kernels.convrot_int8_prepare_input(graph_x, group_size)
        compiled = torch.compile(
            lambda t: torch.ops.piper_kernels.convrot_int8_prepare_input(t, group_size),
            fullgraph=True,
        )
        comp_q, comp_s = compiled(graph_x)
        assert torch.equal(comp_q, eager_q)
        assert torch.equal(comp_s, eager_s)

        static_x = graph_x.clone()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            cg_q, cg_s = torch.ops.piper_kernels.convrot_int8_prepare_input(static_x, group_size)
        replay_x = torch.randn_like(static_x)
        static_x.copy_(replay_x)
        graph.replay()
        torch.cuda.synchronize()
        replay_ref_q, replay_ref_s = torch.ops.piper_kernels.convrot_int8_prepare_input(
            replay_x, group_size
        )
        assert torch.equal(cg_q, replay_ref_q)
        assert torch.equal(cg_s, replay_ref_s)

    assert replay_x is not None
    assert replay_ref_q is not None
    assert replay_ref_s is not None
    # End-to-end wide-K F.linear (dynamic Streaming-K and static single-pass).
    weight_q = torch.randint(-127, 128, (96, graph_width), device="cuda", dtype=torch.int8)
    weight_s = torch.rand(96, 1, device="cuda", dtype=torch.float32) * 0.01
    bias = torch.randn(96, device="cuda", dtype=torch.bfloat16)
    weight = ConvRotInt8Tensor.from_quantized(
        weight_q, weight_s, group_size=group_size, logical_dtype=torch.bfloat16
    )
    with capture_triton_launches() as launched:
        actual_out = torch.nn.functional.linear(replay_x, weight, bias)
    assert "convrot_int8_rotate_quantize_streaming_rows_kernel" in launched
    expected_out = reference.linear_prepared(
        replay_ref_q, replay_ref_s, weight_q, weight_s, torch.bfloat16, bias
    )
    torch.testing.assert_close(
        actual_out, expected_out, rtol=2 * torch.finfo(torch.bfloat16).eps, atol=1e-5
    )

    static_scale = torch.tensor(0.035, device="cuda", dtype=torch.float32)
    static_weight = ConvRotInt8Tensor.from_quantized(
        weight_q,
        weight_s,
        group_size=group_size,
        logical_dtype=torch.bfloat16,
        act_per_tensor_scale=static_scale,
    )
    with capture_triton_launches() as launched:
        actual_static_out = torch.nn.functional.linear(replay_x, static_weight, bias)
    assert "convrot_int8_rotate_quantize_split_k_kernel" in launched
    assert "convrot_int8_quantize_split_k_rows_kernel" not in launched
    assert "convrot_int8_rotate_quantize_streaming_rows_kernel" not in launched
    static_q, static_s = torch.ops.piper_kernels.convrot_int8_prepare_input(
        replay_x, group_size, None, static_scale
    )
    expected_static_out = reference.linear_prepared(
        static_q, static_s, weight_q, weight_s, torch.bfloat16, bias
    )
    torch.testing.assert_close(
        actual_static_out, expected_static_out, rtol=2 * torch.finfo(torch.bfloat16).eps, atol=1e-5
    )


@pytest.mark.gpu
@_gpu
@pytest.mark.parametrize("static", [False, True])
def test_amd_wide_k_large_magnitude_avoids_intermediate_overflow(static):
    ensure_convrot_int8_linear_ops()
    stream_rows = _device_streaming_rows()
    input_scale = torch.tensor(1e36, device="cuda", dtype=torch.float32) if static else None
    # Cover both small-batch Split-K (rows=2) and large-batch Streaming-K (rows=stream_rows).
    for rows in (2, stream_rows):
        value = torch.full((rows, 35328), 1e38, dtype=torch.bfloat16, device="cuda")
        actual_q, actual_s = torch.ops.piper_kernels.convrot_int8_prepare_input(
            value, 256, None, input_scale
        )
        expected_q, expected_s = reference.prepare_input(value, 256, input_scale)
        assert actual_s.isfinite().all()
        assert torch.equal(actual_q, expected_q)
        assert torch.equal(actual_s, expected_s)
