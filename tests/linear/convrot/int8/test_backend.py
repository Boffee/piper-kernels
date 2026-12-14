"""Implementation selection preserves ConvRot INT8 dispatch and fallback contracts."""

import sys
from dataclasses import replace
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, Mock, call

import pytest
import torch
from _accelerators import (
    convrot_int8_w8a8_available,
    forbid_device_probes,
    mock_cuda_target,
    mock_triton_driver,
)
from _triton_inspection import capture_triton_launches
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils._python_dispatch import TorchDispatchMode

from piper_kernels import _residual
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops import linear_projections
from piper_kernels.ops._linear.convrot.int8 import dispatch as int8_dispatch
from piper_kernels.ops._linear.convrot.int8 import kernels as linear_triton
from piper_kernels.ops._linear.convrot.int8 import ops as int8_ops
from piper_kernels.ops._linear.convrot.int8._nvidia import backend as nvidia_backend_mod
from piper_kernels.weights import ConvRotInt8Tensor

nvidia = int8_dispatch._get_nvidia_backend()
amd = int8_dispatch._get_amd_backend()
nvidia_launch = nvidia_backend_mod.launch


def _ensure_convrot_int8_update_ops() -> None:
    assert hasattr(torch.ops.piper_kernels, "convrot_int8_add_")
    assert hasattr(torch.ops.piper_kernels, "convrot_int8_addmm_")


@pytest.mark.parametrize(
    ("target", "platform", "expected"),
    [
        (AcceleratorTarget("cuda", "sm70"), "linux", None),
        (AcceleratorTarget("cuda", "sm75"), "linux", None),
        (AcceleratorTarget("cuda", "sm80"), "linux", nvidia),
        (AcceleratorTarget("cuda", "sm86"), "linux", nvidia),
        (AcceleratorTarget("cuda", "sm87"), "linux", None),
        (AcceleratorTarget("cuda", "sm89"), "linux", nvidia),
        (AcceleratorTarget("cuda", "sm90"), "linux", None),
        (AcceleratorTarget("cuda", "sm100"), "linux", None),
        (AcceleratorTarget("cuda", "sm120"), "linux", nvidia),
        (AcceleratorTarget("cuda", "sm121"), "linux", nvidia),
        (AcceleratorTarget("cuda"), "linux", None),
        (AcceleratorTarget("hip", "gfx1200"), "win32", amd),
        (AcceleratorTarget("hip", "gfx1201"), "linux", amd),
        (AcceleratorTarget("hip", "gfx1201"), "win32", amd),
        (AcceleratorTarget("hip", "gfx942"), "linux", None),
        (AcceleratorTarget("hip", "gfx1100"), "linux", None),
        (AcceleratorTarget("hip", "gfx1151"), "linux", None),
        (AcceleratorTarget("hip", "gfx1201"), "darwin", None),
        (AcceleratorTarget("hip", "gfx90a"), "linux", None),
        (AcceleratorTarget("cpu"), "linux", None),
        (AcceleratorTarget("meta"), "linux", None),
    ],
)
def test_select_backend_preserves_supported_targets(monkeypatch, target, platform, expected):
    monkeypatch.setattr(sys, "platform", platform)
    assert int8_dispatch.select_linear_backend_for_target(target) is expected
    assert int8_dispatch.select_linear_backend(torch.empty(1)) is None


@pytest.mark.parametrize(
    ("backend", "target"),
    [
        (nvidia, AcceleratorTarget("cuda", "sm120")),
        (nvidia, AcceleratorTarget("cuda", "sm89")),
        pytest.param(
            amd,
            AcceleratorTarget("hip", "gfx1201"),
            marks=pytest.mark.skipif(
                sys.platform not in ("linux", "win32"), reason="requires Linux or Windows ROCm"
            ),
        ),
    ],
)
@pytest.mark.parametrize(
    ("m", "n", "k"),
    [
        (0, 1024, 1024),
        (1024, 0, 1024),
        (1025, 1024, 1024),
        (100000, 1024, 1024),
        (1024, 1024, 1024),
        (512, 257, 256),
        (513, 257, 256),
        (513, 256, 272),
        (513, 257, 64),
    ],
)
def test_matmul_uses_one_launch_and_only_metadata(monkeypatch, backend, target, m, n, k):
    kernel = MagicMock()
    gluon_launch = Mock()
    tma_launch = Mock()
    monkeypatch.setattr(linear_triton, "int8_gemm_kernel", kernel)
    monkeypatch.setattr(linear_triton, "int8_dynamic_m_gemm_kernel", kernel)
    if backend is nvidia:
        monkeypatch.setattr(nvidia_launch, "launch_gluon_async_copy_gemm", gluon_launch)
        monkeypatch.setattr(nvidia_launch, "launch_gluon_tma_gemm", tma_launch)
    value = torch.empty(m, k, device="meta", dtype=torch.int8)
    weight = torch.empty(n, k, device="meta", dtype=torch.int8)
    row_scale = torch.empty(m, device="meta")
    scale = torch.empty(n, 1, device="meta")
    plan = backend.default_execution_plan(weight, target=target)
    result = backend.execute_prepared_linear(
        value, row_scale, weight, scale, None, torch.bfloat16, plan, target=target
    )
    assert result.shape == (m, n)
    plan_kernel = getattr(plan, "gemm_kernel", "triton")
    if plan_kernel in ("gluon_tma", "gluon_async_copy"):
        launched, unused_launches = (
            (tma_launch, (gluon_launch,))
            if plan_kernel == "gluon_tma"
            else (gluon_launch, (tma_launch,))
        )
        kernel.__getitem__.assert_not_called()
        for other in unused_launches:
            other.assert_not_called()
        if not m or not n:
            launched.assert_not_called()
        else:
            launched.assert_called_once()
            ops, spec = launched.call_args.args
            assert ops.paired is False
            assert spec.block_m == plan.gemm_block_m
            assert spec.block_n == plan.gemm_block_n
        return

    gluon_launch.assert_not_called()
    tma_launch.assert_not_called()
    if not m or not n:
        kernel.__getitem__.assert_not_called()
    else:
        row_tiles = (m + plan.gemm_block_m - 1) // plan.gemm_block_m
        column_tiles = (n + plan.gemm_block_n - 1) // plan.gemm_block_n
        assert kernel.__getitem__.call_args_list == [call((row_tiles * column_tiles,))]
        kernel.__getitem__.return_value.assert_called_once()
        flags = kernel.__getitem__.return_value.call_args.kwargs
        # SM8x branches per tile, and 128-VGPR/lane AMD tiles disable aligned_m / per_tile_tail
        # specialization to stay zero-spill under iterative-ilp.
        amd_full_vgpr = (
            target.is_amd_hip
            and (plan.gemm_block_m * plan.gemm_block_n) // (32 * plan.gemm_num_warps) >= 128
        )
        assert flags["aligned_m"] == (
            plan.gemm_specialize_m and not amd_full_vgpr and m % plan.gemm_block_m == 0
        )
        if amd_full_vgpr:
            assert flags["per_tile_tail"] is False
        assert flags["aligned_nk"] == (n % plan.gemm_block_n == k % plan.gemm_block_k == 0)


@pytest.mark.parametrize(
    ("architecture", "rows", "block_m"),
    [("sm120", None, 128), ("sm120", 512, 64), ("sm89", None, 256), ("sm86", 256, 64)],
)
def test_nvidia_planner_needs_no_device_properties_with_explicit_target(
    monkeypatch, architecture, rows, block_m
):
    weight = SimpleNamespace(shape=(1024, 1024), device=torch.device("cuda"))
    properties = Mock(side_effect=AssertionError("planner queried device properties"))
    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)
    plan = nvidia.default_execution_plan(
        weight, target=AcceleratorTarget("cuda", architecture), rows=rows
    )
    assert plan.gemm_block_m == block_m
    properties.assert_not_called()


@pytest.mark.parametrize("specialize_m", [False, True])
@pytest.mark.parametrize("explicit_bias_fma", [False, True])
def test_triton_tail_scheduling_is_independent_of_bias_rounding(
    monkeypatch, specialize_m, explicit_bias_fma
):
    kernel = MagicMock()
    monkeypatch.setattr(linear_triton, "int8_gemm_kernel", kernel)
    monkeypatch.setattr(linear_triton, "int8_dynamic_m_gemm_kernel", kernel)
    value = torch.empty(33, 256, device="meta", dtype=torch.int8)
    weight = torch.empty(64, 256, device="meta", dtype=torch.int8)
    plan = replace(
        nvidia.default_execution_plan(weight, target=AcceleratorTarget("cuda", "sm120"), rows=33),
        triton_specialize_m=specialize_m,
        triton_explicit_bias_fma=explicit_bias_fma,
    )
    nvidia.execute_prepared_linear(
        value,
        torch.empty(33, device="meta"),
        weight,
        torch.empty(64, 1, device="meta"),
        None,
        torch.bfloat16,
        plan,
    )
    flags = kernel.__getitem__.return_value.call_args.kwargs
    assert flags["explicit_bias_fma"] is explicit_bias_fma
    assert flags["per_tile_tail"] is not specialize_m


@pytest.mark.parametrize(
    ("architecture", "rows", "n", "tile", "group_m"),
    [
        # Production and explicit schedules both carry grouping in their plan.
        ("sm80", 8192, 96, None, 16),
        ("sm120", 4096, 1000, (128, 128, 128, 4, 2), 0),
        ("sm120", 64, 1000, None, 0),
        ("sm89", 8192, 96, None, 8),
        ("sm89", 256, 1000, None, 0),
        ("sm89", 4, 1000, None, 0),
        ("sm86", 8192, 96, (128, 256, 128, 8, 3), 16),
    ],
)
@pytest.mark.parametrize("paired", [False, True])
def test_nvidia_launch_grouping_follows_the_plan(
    monkeypatch, architecture, rows, n, tile, group_m, paired
):
    target = AcceleratorTarget("cuda", architecture)
    kernel = MagicMock()
    monkeypatch.setattr(linear_triton, "int8_gemm_kernel", kernel)
    monkeypatch.setattr(linear_triton, "int8_dynamic_m_gemm_kernel", kernel)
    k = 1024
    value = torch.empty(rows, k, device="meta", dtype=torch.int8)
    weight = torch.empty(n, k, device="meta", dtype=torch.int8)
    plan = nvidia.default_execution_plan(weight, target=target, rows=rows)
    if tile is not None:
        block_m, block_n, block_k, num_warps, num_stages = tile
        plan = replace(
            plan,
            gemm_block_m=block_m,
            gemm_block_n=block_n,
            gemm_block_k=block_k,
            gemm_num_warps=num_warps,
            gemm_num_stages=num_stages,
            gemm_group_m=group_m,
            gemm_kernel="triton",
        )
    second = (weight, torch.empty(n, 1, device="meta"), None) if paired else None
    nvidia.execute_prepared_linear(
        value,
        torch.empty(rows, device="meta"),
        weight,
        torch.empty(n, 1, device="meta"),
        None,
        torch.bfloat16,
        plan,
        second_projection=second,
    )
    row_tiles = (rows + plan.gemm_block_m - 1) // plan.gemm_block_m
    column_tiles = (n + plan.gemm_block_n - 1) // plan.gemm_block_n * (2 if paired else 1)
    grid = (row_tiles * column_tiles,) if group_m else (row_tiles, column_tiles)
    assert kernel.__getitem__.call_args_list == [call(grid)]
    assert kernel.__getitem__.return_value.call_args.kwargs["group_m"] == group_m


@pytest.mark.parametrize(
    ("rows", "n", "block_m", "block_n", "num_warps"),
    [(4096, 2000, 128, 256, 8), (4096, 8192, 256, 128, 8)],
)
@pytest.mark.parametrize("paired", [False, True])
def test_sm8x_wide_projections_launch_the_gluon_kernel(
    monkeypatch, rows, n, block_m, block_n, num_warps, paired
):
    target = AcceleratorTarget("cuda", "sm89")
    kernel = MagicMock()
    gluon_launch = Mock()
    monkeypatch.setattr(linear_triton, "int8_gemm_kernel", kernel)
    monkeypatch.setattr(linear_triton, "int8_dynamic_m_gemm_kernel", kernel)
    monkeypatch.setattr(nvidia_launch, "launch_gluon_async_copy_gemm", gluon_launch)
    k = 1024
    value = torch.empty(rows, k, device="meta", dtype=torch.int8)
    weight = torch.empty(n, k, device="meta", dtype=torch.int8)
    plan = nvidia.default_execution_plan(weight, target=target, rows=rows)
    second = (weight, torch.empty(n, 1, device="meta"), None) if paired else None
    nvidia.execute_prepared_linear(
        value,
        torch.empty(rows, device="meta"),
        weight,
        torch.empty(n, 1, device="meta"),
        None,
        torch.bfloat16,
        plan,
        second_projection=second,
    )
    assert plan.gemm_kernel == "gluon_async_copy"
    assert plan.gemm_block_m == block_m
    assert plan.gemm_block_n == block_n
    assert plan.gemm_num_warps == num_warps
    kernel.__getitem__.assert_not_called()
    gluon_launch.assert_called_once()
    ops, spec = gluon_launch.call_args.args
    assert ops.paired is paired
    assert spec.block_m == plan.gemm_block_m
    assert spec.block_n == plan.gemm_block_n
    assert spec.num_warps == plan.gemm_num_warps


@pytest.mark.parametrize("paired", [False, True])
@pytest.mark.parametrize("k", [1024, 1032])
def test_sm120_large_projections_launch_tma_or_fall_back_to_grouped_triton(monkeypatch, paired, k):
    target = AcceleratorTarget("cuda", "sm120")
    triton_kernel = MagicMock()
    tma_launch = Mock()
    monkeypatch.setattr(linear_triton, "int8_gemm_kernel", triton_kernel)
    monkeypatch.setattr(linear_triton, "int8_dynamic_m_gemm_kernel", triton_kernel)
    monkeypatch.setattr(nvidia_launch, "launch_gluon_tma_gemm", tma_launch)
    rows, n = 4096, 1000
    value = torch.empty(rows, k, device="meta", dtype=torch.int8)
    weight = torch.empty(n, k, device="meta", dtype=torch.int8)
    plan = nvidia.default_execution_plan(weight, target=target, rows=rows)
    second = (weight, torch.empty(n, 1, device="meta"), None) if paired else None
    nvidia.execute_prepared_linear(
        value,
        torch.empty(rows, device="meta"),
        weight,
        torch.empty(n, 1, device="meta"),
        None,
        torch.bfloat16,
        plan,
        second_projection=second,
    )
    assert plan.gemm_kernel == "gluon_tma"
    if k % 16 == 0:
        triton_kernel.__getitem__.assert_not_called()
        tma_launch.assert_called_once()
        ops, spec = tma_launch.call_args.args
        assert ops.paired is paired
        assert spec.group_m == plan.gemm_group_m
    else:
        tma_launch.assert_not_called()
        tiles = (rows + 127) // 128 * ((n + 63) // 64) * (2 if paired else 1)
        assert triton_kernel.__getitem__.call_args_list == [call((tiles,))]
        assert triton_kernel.__getitem__.return_value.call_args.kwargs["group_m"] == 16


@pytest.mark.parametrize("k", [256, 264])
def test_sm120_large_residual_launches_tma_or_falls_back_when_unaligned(monkeypatch, k):
    target = AcceleratorTarget("cuda", "sm120")
    triton_residual = MagicMock()
    tma_residual_launch = Mock()
    monkeypatch.setattr(nvidia_launch, "int8_residual_gemm_kernel", triton_residual)
    monkeypatch.setattr(
        nvidia_launch, "int8_dynamic_m_residual_gemm_nvidia_kernel", triton_residual
    )
    monkeypatch.setattr(nvidia_launch, "launch_gluon_tma_residual_gemm", tma_residual_launch)
    rows, n = 1024, 2560
    value = torch.empty(rows, k, device="meta", dtype=torch.int8)
    weight = torch.empty(n, k, device="meta", dtype=torch.int8)
    base = torch.empty(rows, n, device="meta", dtype=torch.bfloat16)
    gate = torch.empty(2, n, device="meta", dtype=torch.bfloat16)
    indices = torch.empty(rows, device="meta", dtype=torch.int64)
    residual = _residual.ResidualAdd(
        base, gate, indices, True, _residual.ReusableUpdate(torch.empty_like(base), gate)
    )
    nvidia.linear_prepared_residual(
        value,
        torch.empty(rows, device="meta"),
        weight,
        torch.empty(n, 1, device="meta"),
        None,
        residual,
        target=target,
    )
    if k % 16 == 0:
        triton_residual.__getitem__.assert_not_called()
        tma_residual_launch.assert_called_once()
        assert tma_residual_launch.call_args.args[0].row_offset == 0
    else:
        tma_residual_launch.assert_not_called()
        tiles = (rows + 127) // 128 * ((n + 63) // 64)
        assert triton_residual.__getitem__.call_args_list == [call((tiles,))]
        assert triton_residual.__getitem__.return_value.call_args.kwargs["group_m"] == 16


def test_auxiliary_operations_keep_their_own_support_rules(monkeypatch):
    forbid_device_probes(monkeypatch, "capability probe")
    mock_triton_driver(monkeypatch, backend="cuda", arch=120)
    add_op = torch.ops.piper_kernels.convrot_int8_add_.default
    addmm_op = torch.ops.piper_kernels.convrot_int8_addmm_.default

    class RecordUpdateOps(TorchDispatchMode):
        def __init__(self) -> None:
            self.dispatched: list[object] = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func in (add_op, addmm_op):
                self.dispatched.append(func)
            return func(*args, **(kwargs or {}))

    with FakeTensorMode():
        for width, expected in ((256, [add_op, addmm_op]), (16640, [])):
            weight = ConvRotInt8Tensor.from_quantized(
                torch.empty(2, width, dtype=torch.int8, device="cuda"),
                torch.ones(2, 1, dtype=torch.float32, device="cuda"),
                group_size=64,
                logical_dtype=torch.bfloat16,
            )
            update = torch.empty(2, width, dtype=torch.bfloat16, device="cuda")
            mat1 = torch.empty(2, 4, dtype=torch.bfloat16, device="cuda")
            mat2 = torch.empty(4, width, dtype=torch.bfloat16, device="cuda")
            with RecordUpdateOps() as recorder:
                weight.add_(update)
                weight.addmm_(mat1, mat2)
            assert recorder.dispatched == expected


@pytest.mark.parametrize(
    ("backend", "target"),
    [
        (nvidia, AcceleratorTarget("cuda", "sm120")),
        pytest.param(
            amd,
            AcceleratorTarget("hip", "gfx1201"),
            marks=pytest.mark.skipif(
                sys.platform not in ("linux", "win32"), reason="requires Linux or Windows ROCm"
            ),
        ),
    ],
)
@pytest.mark.parametrize("static", [False, True])
@pytest.mark.parametrize(("rows", "columns"), [(2, 7), (64, 25600)])
def test_backend_owns_plans_and_forwards_preparation_and_projection_buffers(
    backend, target, static, rows, columns
):
    value = torch.empty(rows, 64)
    prepared = (torch.empty(rows, 32, dtype=torch.int8), torch.empty(rows))
    weight = torch.empty(columns, 32, dtype=torch.int8)
    scale = torch.empty(columns, 1)
    second = (torch.empty_like(weight), torch.empty_like(scale), torch.empty(columns))
    output = torch.empty(rows, 2 * columns + 4)[:, 2:-2]
    fake_vendor = SimpleNamespace(
        select_execution_plan=backend.vendor.select_execution_plan,
        launch_prepared_linear=Mock(),
    )
    fake_prep = SimpleNamespace(fused_rotate_quantize_input=Mock())
    implementation = int8_dispatch.LinearBackend(fake_vendor, prep_kernels=fake_prep)  # type: ignore[arg-type]

    input_scale = torch.tensor(0.02) if static else None
    assert (
        implementation.prepare_input(value, 16, "swiglu", input_scale, out=prepared, target=target)
        is prepared
    )
    prep_call = fake_prep.fused_rotate_quantize_input.call_args
    assert [t.data_ptr() for t in prep_call.args[:3]] == [
        value.data_ptr(),
        prepared[0].data_ptr(),
        prepared[1].data_ptr(),
    ]
    assert [t.shape for t in prep_call.args[:3]] == [
        value.shape,
        prepared[0].shape,
        prepared[1].shape,
    ]
    assert prep_call.args[3] == 16
    expected_prep_plan = backend.default_execution_plan(weight, target=target)
    assert prep_call.kwargs == {
        "activation_fn": "swiglu",
        "input_scale": input_scale,
        "up_first": False,
        "gate_bound": None,
        "up_bound": None,
        "gate_alpha": None,
        "up_bias": None,
        "num_warps": expected_prep_plan.fused_num_warps,
        "target": target,
    }

    result = implementation.linear_prepared(
        *prepared,
        weight,
        scale,
        None,
        torch.float32,
        out=output,
        second_projection=second,
        target=target,
    )
    assert result is output
    launch_call = fake_vendor.launch_prepared_linear.call_args
    ops = launch_call.args[0]
    assert [ops.input_qdata.data_ptr(), ops.input_scale.data_ptr(), ops.output.data_ptr()] == [
        prepared[0].data_ptr(),
        prepared[1].data_ptr(),
        output.data_ptr(),
    ]
    assert all(
        a is b
        for a, b in zip(
            (
                ops.weight_qdata,
                ops.weight_scale,
                ops.bias,
                ops.second_weight,
                ops.second_scale,
                ops.second_bias,
            ),
            (weight, scale, None, *second),
            strict=True,
        )
    )
    assert ops.paired is True
    expected_gemm_plan = backend.default_execution_plan(weight, target=target, rows=rows)
    assert launch_call.kwargs == {
        "logical_dtype": torch.float32,
        "execution_plan": expected_gemm_plan,
        "target": target,
    }


def test_backend_prepared_swiglu_falls_back_when_kernels_decline() -> None:
    rows, features, width = 3, 16, 4
    qdata = torch.empty((rows, features), dtype=torch.int8)
    row_scale = torch.empty(rows)
    weight = torch.empty((width, features), dtype=torch.int8)
    second_weight = torch.empty_like(weight)
    scale = torch.empty(width, 1)
    paired_values = torch.tensor(
        [[1.0, -2.0, 0.5, 4.0, 0.25, -1.5, 2.0, -0.5]] * rows,
        dtype=torch.bfloat16,
    )

    def fake_paired_launch(operands, **kwargs) -> None:
        operands.output.copy_(paired_values)

    fake_vendor = SimpleNamespace(
        select_execution_plan=nvidia.vendor.select_execution_plan,
        supports_prepared_swiglu=Mock(return_value=False),
        try_launch_prepared_swiglu=Mock(return_value=False),
        launch_prepared_linear=Mock(side_effect=fake_paired_launch),
    )
    implementation = int8_dispatch.LinearBackend(fake_vendor)  # type: ignore[arg-type]
    target = AcceleratorTarget("cuda", "sm89")
    plan = implementation.default_execution_plan(weight, target=target, rows=rows)
    assert not implementation.supports_prepared_swiglu(
        weight, second_weight, torch.bfloat16, execution_plan=plan, target=target
    )
    up_half, gate_half = paired_values.chunk(2, dim=-1)
    expected = (up_half.float() * torch.nn.functional.silu(gate_half.float())).to(torch.bfloat16)

    actual = implementation.linear_prepared_swiglu(
        qdata,
        row_scale,
        weight,
        scale,
        None,
        (second_weight, scale, None),
        torch.bfloat16,
        execution_plan=plan,
        target=target,
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    out_buf = torch.empty((rows, width + 4), dtype=torch.bfloat16)[:, 2:-2]
    returned = implementation.linear_prepared_swiglu(
        qdata,
        row_scale,
        weight,
        scale,
        None,
        (second_weight, scale, None),
        torch.bfloat16,
        out=out_buf,
        execution_plan=plan,
        target=target,
    )
    assert returned is out_buf
    torch.testing.assert_close(out_buf, expected, rtol=0, atol=0)
    assert fake_vendor.try_launch_prepared_swiglu.call_count == 2
    assert fake_vendor.launch_prepared_linear.call_count == 2


def test_nvidia_supports_prepared_swiglu_covers_sm8x_and_sm120_alignment() -> None:
    sm89 = AcceleratorTarget("cuda", "sm89")
    sm90 = AcceleratorTarget("cuda", "sm90")
    sm120 = AcceleratorTarget("cuda", "sm120")
    sm121 = AcceleratorTarget("cuda", "sm121")
    aligned_k = 256
    small_weight = torch.empty((256, aligned_k), device="meta", dtype=torch.int8)
    medium_weight = torch.empty((1024, aligned_k), device="meta", dtype=torch.int8)
    large_weight = torch.empty((2560, aligned_k), device="meta", dtype=torch.int8)
    unaligned_weight = torch.empty((1024, 264), device="meta", dtype=torch.int8)

    assert nvidia.supports_prepared_swiglu(
        medium_weight, medium_weight, torch.bfloat16, rows=4096, target=sm89
    )
    assert nvidia.supports_prepared_swiglu(
        large_weight, large_weight, torch.float16, rows=1029, target=sm89
    )
    assert nvidia.supports_prepared_swiglu(
        large_weight, large_weight, torch.bfloat16, rows=1029, target=sm120
    )
    assert nvidia.supports_prepared_swiglu(
        large_weight, large_weight, torch.float16, rows=1029, target=sm121
    )
    assert not nvidia.supports_prepared_swiglu(
        small_weight, small_weight, torch.bfloat16, rows=160, target=sm89
    )
    assert not nvidia.supports_prepared_swiglu(
        small_weight, small_weight, torch.bfloat16, rows=160, target=sm120
    )
    assert not nvidia.supports_prepared_swiglu(
        large_weight, large_weight, torch.bfloat16, rows=1029, target=sm90
    )
    assert not nvidia.supports_prepared_swiglu(
        large_weight,
        large_weight,
        torch.bfloat16,
        rows=1029,
        target=AcceleratorTarget("cuda", "sm87"),
    )
    assert not nvidia.supports_prepared_swiglu(
        medium_weight, medium_weight, torch.bfloat16, rows=16, target=sm89
    )
    assert not nvidia.supports_prepared_swiglu(
        unaligned_weight, unaligned_weight, torch.bfloat16, rows=4096, target=sm89
    )
    assert not nvidia.supports_prepared_swiglu(
        large_weight, large_weight, torch.float32, rows=4096, target=sm89
    )
    strided_weight = torch.empty((1024, 512), device="meta", dtype=torch.int8)[:, :256]
    assert not nvidia.supports_prepared_swiglu(
        strided_weight, strided_weight, torch.bfloat16, rows=4096, target=sm89
    )
    async_plan = nvidia.default_execution_plan(medium_weight, target=sm89, rows=4096)
    assert nvidia.supports_prepared_swiglu(
        medium_weight,
        medium_weight,
        torch.bfloat16,
        execution_plan=async_plan,
        target=sm120,
    )


def test_amd_supports_prepared_swiglu_enforces_rdna4_row_and_srd_bounds() -> None:
    gfx1201 = AcceleratorTarget("hip", "gfx1201")
    gfx1200 = AcceleratorTarget("hip", "gfx1200")
    weight = torch.empty((14_336, 5_376), device="meta", dtype=torch.int8)
    ffn_weight = torch.empty((2_560, 256), device="meta", dtype=torch.int8)
    wide_k_weight = torch.empty((6_144, 8_192), device="meta", dtype=torch.int8)

    assert amd.supports_prepared_swiglu(
        ffn_weight, ffn_weight, torch.bfloat16, rows=1_029, target=gfx1201
    )
    assert not amd.supports_prepared_swiglu(
        ffn_weight, ffn_weight, torch.bfloat16, rows=1_029, target=gfx1200
    )

    assert amd.supports_prepared_swiglu(weight, weight, torch.bfloat16, rows=4_096, target=gfx1201)
    assert amd.supports_prepared_swiglu(weight, weight, torch.float16, rows=65, target=gfx1201)
    assert amd.supports_prepared_swiglu(weight, weight, torch.bfloat16, rows=None, target=gfx1201)
    assert not amd.supports_prepared_swiglu(weight, weight, torch.bfloat16, rows=64, target=gfx1201)
    assert not amd.supports_prepared_swiglu(weight, weight, torch.bfloat16, rows=0, target=gfx1201)
    assert not amd.supports_prepared_swiglu(
        weight, weight, torch.bfloat16, rows=200_000, target=gfx1201
    )
    assert not amd.supports_prepared_swiglu(
        weight, weight, torch.float32, rows=4_096, target=gfx1201
    )
    assert not amd.supports_prepared_swiglu(
        weight, weight, torch.bfloat16, rows=4_096, target=gfx1200
    )

    paired_plan = amd.default_execution_plan(weight, target=gfx1201, rows=4_096)
    assert not amd.supports_prepared_swiglu(
        weight, weight, torch.bfloat16, rows=64, execution_plan=paired_plan, target=gfx1201
    )
    assert not amd.supports_prepared_swiglu(
        weight, weight, torch.bfloat16, rows=200_000, execution_plan=paired_plan, target=gfx1201
    )
    assert amd.supports_prepared_swiglu(
        weight, weight, torch.bfloat16, rows=65, execution_plan=paired_plan, target=gfx1201
    )

    assert not amd.supports_prepared_swiglu(
        wide_k_weight, wide_k_weight, torch.bfloat16, rows=4_096, target=gfx1201
    )
    strided_weight = torch.empty((14_336, 10_752), device="meta", dtype=torch.int8)[:, :5_376]
    assert not amd.supports_prepared_swiglu(
        strided_weight, strided_weight, torch.bfloat16, rows=4_096, target=gfx1201
    )
    assert not amd.supports_prepared_swiglu(
        weight, weight[:128], torch.bfloat16, rows=4_096, target=gfx1201
    )


@pytest.mark.parametrize(
    "target",
    [
        AcceleratorTarget("cuda", "sm70"),
        AcceleratorTarget("cpu"),
        AcceleratorTarget("meta"),
        AcceleratorTarget("hip", "gfx942"),
    ],
)
def test_shared_fused_launcher_rejects_unsupported_target_before_mutating(target):
    value = torch.empty(2, 512)
    qdata, scale = torch.full((2, 512), 99, dtype=torch.int8), torch.full((2,), -99.0)
    with pytest.raises(ValueError, match="preparation has no optimized policy"):
        nvidia._prep_kernels.fused_rotate_quantize_input(
            value, qdata, scale, 16, num_warps=4, target=target
        )
    assert (qdata == 99).all()
    assert (scale == -99.0).all()


def _assert_validated_linear_calls_selected_implementation(monkeypatch, execute, implementation):
    calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    class RecordCustomOp(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            resolved_kwargs = dict(kwargs or {})
            if func is torch.ops.piper_kernels.convrot_int8_linear.default:
                calls.append((args, resolved_kwargs))
            return func(*args, **resolved_kwargs)

    with FakeTensorMode():
        qdata = torch.zeros(7, 32, device="cuda:0", dtype=torch.int8)
        scale = torch.ones(7, 1, device="cuda:0")
        activation = torch.zeros(3, 64, device="cuda:0")
        bias = torch.ones(7, device="cuda:0")
        expected_output = torch.ones(3, 7, device="cuda:0")
        execute.return_value = expected_output
        monkeypatch.setattr(int8_dispatch, "select_linear_backend", lambda _v: implementation)
        mock_cuda_target(monkeypatch, (12, 0))
        with RecordCustomOp():
            int8_ops.linear(
                activation, qdata, scale, torch.float32, 16, bias, activation_fn="swiglu"
            )
    assert len(calls) == 1
    call_args, call_kwargs = calls[0]
    assert len(call_args) == 6
    assert all(
        actual is expected
        for actual, expected in zip(call_args[:4], (activation, qdata, scale, bias), strict=True)
    )
    assert call_args[4:] == (16, "swiglu")
    assert call_kwargs == {}
    actual = int8_ops.convrot_int8_linear._init_fn(*call_args, **call_kwargs)
    assert actual is expected_output
    execute.assert_called_once_with(
        activation,
        qdata,
        scale,
        bias,
        16,
        "swiglu",
        None,
        up_first=False,
        gate_bound=None,
        up_bound=None,
        gate_alpha=None,
        up_bias=None,
    )


@pytest.mark.parametrize("operation", ["linear", "add_", "addmm_"])
def test_validated_operations_call_the_selected_implementation(monkeypatch, operation):
    execute = Mock()
    implementation = ModuleType("test_convrot_implementation")
    monkeypatch.setattr(implementation, operation, execute, raising=False)

    if operation == "linear":
        _assert_validated_linear_calls_selected_implementation(monkeypatch, execute, implementation)
        return

    _ensure_convrot_int8_update_ops()
    expected_op = getattr(torch.ops.piper_kernels, f"convrot_int8_{operation}").default
    update_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    class RecordUpdateOp(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            resolved_kwargs = dict(kwargs or {})
            if func is expected_op:
                update_calls.append((args, resolved_kwargs))
            return func(*args, **resolved_kwargs)

    is_add = operation == "add_"
    with FakeTensorMode():
        qdata = torch.zeros(7, 32, device="cuda:0", dtype=torch.int8)
        scale = torch.ones(7, 1, device="cuda:0")
        weight = ConvRotInt8Tensor.from_quantized(
            qdata, scale, group_size=16, logical_dtype=torch.float32
        )
        operands = (
            (torch.zeros(7, 32, device="cuda:0"),)
            if is_add
            else (torch.zeros(7, 3, device="cuda:0"), torch.zeros(3, 32, device="cuda:0"))
        )
        with RecordUpdateOp():
            getattr(weight, operation)(
                *operands,
                beta=0.25 if is_add else 3,
                alpha=2,
                rounding_seed=2**64 - 1,
            )
    assert len(update_calls) == 1
    call_args, call_kwargs = update_calls[0]
    expected_tensors = (qdata, scale, *operands)
    assert all(
        actual is expected
        for actual, expected in zip(
            call_args[: len(expected_tensors)], expected_tensors, strict=True
        )
    )
    assert call_args[len(expected_tensors) :] == (
        (16, 2.0, -1, 0.25) if is_add else (16, 3.0, 2.0, -1)
    )
    assert call_kwargs == {}
    cpu_qdata = torch.zeros(7, 32, dtype=torch.int8)
    cpu_scale = torch.ones(7, 1)
    cpu_operands = (torch.zeros(7, 32),) if is_add else (torch.zeros(7, 3), torch.zeros(3, 32))
    cpu_tensors = (cpu_qdata, cpu_scale, *cpu_operands)
    with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
        expected_op(*cpu_tensors, *call_args[len(expected_tensors) :], **call_kwargs)


def test_nvidia_launch_alignment_guards_fake_tensor_without_data_ptr_warning(
    recwarn: pytest.WarningsRecorder,
) -> None:
    with FakeTensorMode():
        aligned = torch.empty((64, 128), dtype=torch.int8, device="cuda")
        unaligned_cols = torch.empty((64, 24), dtype=torch.int8, device="cuda")
        non_contig = torch.empty((64, 256), dtype=torch.int8, device="cuda")[:, ::2]
        assert nvidia_launch.operands_aligned(aligned)
        assert not nvidia_launch.operands_aligned(unaligned_cols)
        assert not nvidia_launch.operands_aligned(non_contig)
        assert nvidia_launch.dp4a_operands_aligned(aligned)
        assert not nvidia_launch.dp4a_operands_aligned(non_contig)
    data_ptr_warnings = [w for w in recwarn if "data pointer of FakeTensor" in str(w.message)]
    assert data_ptr_warnings == []


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
@pytest.mark.parametrize("operation", ["linear", "add_", "addmm_"])
def test_validated_operations_launch_gpu_kernels(operation):

    if operation == "linear" and not convrot_int8_w8a8_available():
        pytest.skip("requires INT8 linear backend")
    weight = ConvRotInt8Tensor.from_hp(
        torch.randn(32, 64, device="cuda", dtype=torch.bfloat16), group_size=16
    )
    with capture_triton_launches() as launched:
        if operation == "linear":
            activation = torch.randn(3, 128, device="cuda", dtype=torch.bfloat16)
            bias = torch.randn(32, device="cuda", dtype=torch.bfloat16)
            (output,) = linear_projections(activation, [(weight, bias)], activation="swiglu")
            assert output.shape == (3, 32)
            assert output.isfinite().all()
        elif operation == "add_":
            update = torch.randn(32, 64, device="cuda", dtype=torch.bfloat16)
            result = weight.add_(update, beta=0.25, alpha=2, rounding_seed=2**64 - 1)
            assert result is weight
        else:
            mat1 = torch.randn(32, 4, device="cuda", dtype=torch.bfloat16)
            mat2 = torch.randn(4, 64, device="cuda", dtype=torch.bfloat16)
            result = weight.addmm_(mat1, mat2, beta=3, alpha=2, rounding_seed=2**64 - 1)
            assert result is weight
        torch.cuda.synchronize()
    assert launched


def test_backend_rejects_noncontiguous_3d_out_and_skips_empty_preparation() -> None:
    fake_vendor = SimpleNamespace(
        select_execution_plan=nvidia.vendor.select_execution_plan,
        launch_prepared_linear=Mock(),
    )
    fake_prep = SimpleNamespace(
        fused_rotate_quantize_input=Mock(),
        quantize_input=Mock(),
    )
    implementation = int8_dispatch.LinearBackend(fake_vendor, prep_kernels=fake_prep)  # type: ignore[arg-type]
    target = AcceleratorTarget("cuda", "sm120")
    weight = torch.empty(8, 32, dtype=torch.int8)
    plan = implementation.default_execution_plan(weight, target=target, rows=6)

    bad_3d_out = torch.empty(2, 4, 8)[:, 1:, :]
    assert not bad_3d_out.is_contiguous()
    for bad_out, pattern in (
        (torch.empty(3, 2, 8), "expected shape"),
        (torch.empty((2, 3, 8), dtype=torch.float16), "expected shape"),
        (torch.empty((2, 3, 8), device="meta"), "expected shape"),
        (torch.empty((8, 6)).t().view(2, 3, 8), "column-contiguous"),
        (bad_3d_out, "2-D row-strided matrix"),
    ):
        with pytest.raises(ValueError, match=pattern):
            implementation.execute_prepared_linear(
                torch.empty((2, 3, 32), dtype=torch.int8),
                torch.empty(2, 3),
                weight,
                torch.empty(8, 1),
                None,
                torch.float32,
                plan,
                out=bad_out,
                target=target,
            )
    fake_vendor.launch_prepared_linear.assert_not_called()

    bad_prep_q = torch.empty((2, 4, 32), dtype=torch.int8)[:, 1:, :]
    for bad_prep, pattern in (
        ((torch.empty((3, 2, 32), dtype=torch.int8), torch.empty(3, 2)), "expected shapes"),
        ((torch.empty((2, 3, 32), dtype=torch.float16), torch.empty(2, 3)), "expected shapes"),
        (
            (torch.empty((2, 3, 32), dtype=torch.int8), torch.empty((2, 3), device="meta")),
            "expected shapes",
        ),
        ((bad_prep_q, torch.empty(2, 3)), "contiguous"),
    ):
        with pytest.raises(ValueError, match=pattern):
            implementation.prepare_input_with_plan(
                torch.empty(2, 3, 32),
                32,
                16,
                activation_fn=None,
                execution_plan=plan,
                target=target,
                out=bad_prep,
            )
    fake_prep.fused_rotate_quantize_input.assert_not_called()

    empty_q, empty_s = implementation.prepare_input_with_plan(
        torch.empty(0, 32),
        32,
        16,
        activation_fn=None,
        execution_plan=plan,
        target=target,
    )
    assert empty_q.shape == (0, 32)
    assert empty_s.shape == (0,)
    provided = (torch.empty((0, 32), dtype=torch.int8), torch.empty(0))
    assert (
        implementation.prepare_input_with_plan(
            torch.empty(0, 32),
            32,
            16,
            activation_fn=None,
            execution_plan=plan,
            target=target,
            out=provided,
        )
        is provided
    )
    fake_prep.fused_rotate_quantize_input.assert_not_called()
    fake_prep.quantize_input.assert_not_called()
