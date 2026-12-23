"""Implementation selection preserves ConvRot INT8 dispatch and fallback contracts."""

import sys
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from _accelerators import (
    convrot_int8_w8a8_available,
    exact_sm120_available,
    forbid_device_probes,
    mock_cuda_target,
    mock_triton_driver,
    sm80_plus_available,
)
from _triton_inspection import capture_triton_launch_metadata, capture_triton_launches
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils._python_dispatch import TorchDispatchMode

from piper_kernels import _residual
from piper_kernels._triton.targets import AcceleratorTarget, device_sm_count
from piper_kernels.ops import Activation, linear_projections
from piper_kernels.ops._linear.convrot.int8 import dispatch as int8_dispatch
from piper_kernels.ops._linear.convrot.int8 import ops as int8_ops
from piper_kernels.ops._linear.convrot.int8 import reference as int8_ref
from piper_kernels.ops._linear.convrot.int8._nvidia import backend as nvidia_backend_mod
from piper_kernels.weights import ConvRotInt8Tensor
from piper_kernels.weights._convrot.int8 import dispatch as int8_weight_dispatch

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
    assert int8_dispatch.supports_linear_target(target) is (expected is not None)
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
        (513, 257, 272),
    ],
)
def test_matmul_uses_one_launch_and_only_metadata(monkeypatch, backend, target, m, n, k):
    forbid_device_probes(monkeypatch, "metadata execution probed device")
    fake_vendor = SimpleNamespace(
        select_execution_plan=backend.vendor.select_execution_plan,
        launch_prepared_linear=Mock(),
    )
    implementation = int8_dispatch.LinearBackend(fake_vendor)  # type: ignore[arg-type]
    value = torch.empty(m, k, device="meta", dtype=torch.int8)
    weight = torch.empty(n, k, device="meta", dtype=torch.int8)
    row_scale = torch.empty(m, device="meta")
    scale = torch.empty(n, 1, device="meta")
    plan = implementation.default_execution_plan(weight, target=target)
    result = implementation.execute_prepared_linear(
        value, row_scale, weight, scale, None, torch.bfloat16, plan, target=target
    )
    assert result.shape == (m, n)
    if not m or not n:
        fake_vendor.launch_prepared_linear.assert_not_called()
    else:
        fake_vendor.launch_prepared_linear.assert_called_once()
        (operands,) = fake_vendor.launch_prepared_linear.call_args.args
        assert operands.paired is False
        assert operands.output.shape == (m, n)
        assert fake_vendor.launch_prepared_linear.call_args.kwargs == {
            "logical_dtype": torch.bfloat16,
            "execution_plan": plan,
            "target": target,
        }


@pytest.mark.parametrize(
    ("architecture", "rows", "block_m"),
    [("sm120", None, 128), ("sm120", 512, 64), ("sm89", None, 128), ("sm86", 256, 32)],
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


def test_linear_backend_default_plan_passes_live_sm_count_when_target_is_none(monkeypatch):
    """Live callers with target=None must forward device_sm_count instead of falling back to 128."""
    recorded_sms: list[int | None] = []
    real_vendor = nvidia_backend_mod.BACKEND

    class _SpyVendor:
        def __getattr__(self, name):
            return getattr(real_vendor, name)

        def select_execution_plan(
            self,
            target,
            *,
            in_features,
            rows=None,
            out_features=None,
            num_sms=None,
        ):
            recorded_sms.append(num_sms)
            return real_vendor.select_execution_plan(
                target,
                in_features=in_features,
                rows=rows,
                out_features=out_features,
                num_sms=num_sms,
            )

    spy_backend = int8_dispatch.LinearBackend(_SpyVendor())  # type: ignore[arg-type]
    synthetic_dev = torch.device("cuda", 126)
    mock_cuda_target(monkeypatch, (12, 0))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _idx: SimpleNamespace(multi_processor_count=170),
    )

    weight = SimpleNamespace(
        shape=(2560, 256),
        device=synthetic_dev,
        dtype=torch.int8,
        ndim=2,
        is_contiguous=lambda: True,
        data_ptr=lambda: 0,
        stride=lambda d=None: (256, 1) if d is None else (256, 1)[d],
    )
    plan_live = spy_backend.default_execution_plan(weight, rows=1024, paired=True)  # type: ignore[arg-type]
    assert plan_live.gemm_kernel == "gluon_tma"
    assert spy_backend.supports_prepared_swiglu(weight, weight, torch.bfloat16, rows=1024)  # type: ignore[arg-type]
    assert recorded_sms == [170, 170]

    # Explicit target must bypass device_sm_count so offline planning stays device-independent.
    plan_explicit = spy_backend.default_execution_plan(
        weight,  # type: ignore[arg-type]
        target=AcceleratorTarget("cuda", "sm120"),
        rows=1024,
        paired=True,
    )
    assert plan_explicit.gemm_kernel == "triton"
    assert recorded_sms == [170, 170, None]


@pytest.mark.gpu
@pytest.mark.skipif(not sm80_plus_available(), reason="requires NVIDIA SM80 or newer")
def test_gpu_linear_backend_entry_points_pass_live_sm_count_when_target_is_none():
    """All live LinearBackend entry points forward device_sm_count when target is None."""
    recorded_sms: list[int | None] = []
    real_vendor = nvidia_backend_mod.BACKEND

    class _SpyVendor:
        def __getattr__(self, name):
            return getattr(real_vendor, name)

        def select_execution_plan(
            self,
            target,
            *,
            in_features,
            rows=None,
            out_features=None,
            num_sms=None,
        ):
            recorded_sms.append(num_sms)
            return real_vendor.select_execution_plan(
                target,
                in_features=in_features,
                rows=rows,
                out_features=out_features,
                num_sms=num_sms,
            )

    spy_backend = int8_dispatch.LinearBackend(_SpyVendor())  # type: ignore[arg-type]
    expected_sms = device_sm_count(torch.device("cuda"))
    assert expected_sms > 0
    rows, n, k = 32, 64, 128
    x = torch.randn((rows, k), device="cuda", dtype=torch.bfloat16)
    q = torch.randint(-127, 128, (rows, k), device="cuda", dtype=torch.int8)
    s = torch.rand(rows, device="cuda") * 0.01
    w = torch.randint(-127, 128, (n, k), device="cuda", dtype=torch.int8)
    ws = torch.rand(n, device="cuda") * 0.01
    residual = _residual.ResidualAdd(
        torch.zeros((rows, n), device="cuda", dtype=torch.bfloat16),
        torch.ones((1, n), device="cuda", dtype=torch.bfloat16),
        torch.zeros(rows, device="cuda", dtype=torch.int64),
        False,
    )

    spy_backend.linear(x, w, ws, None, 64)
    spy_backend.linear_prepared(q, s, w, ws, None, torch.bfloat16)
    spy_backend.linear_prepared_multi(q, s, [w, w], [ws, ws], [None, None], torch.bfloat16)
    spy_backend.supports_prepared_swiglu(w, w, torch.bfloat16, rows=rows)
    spy_backend.linear_prepared_swiglu(q, s, w, ws, None, (w, ws, None), torch.bfloat16)
    spy_backend.linear_prepared_residual(q, s, w, ws, None, residual)
    assert recorded_sms == [expected_sms] * 7

    explicit = AcceleratorTarget.from_device(q.device)
    recorded_sms.clear()
    spy_backend.linear_prepared(q, s, w, ws, None, torch.bfloat16, target=explicit)
    assert recorded_sms == [None]


@pytest.mark.parametrize("specialize_m", [False, True])
@pytest.mark.parametrize("explicit_bias_fma", [False, True])
def test_triton_tail_scheduling_is_independent_of_bias_rounding(specialize_m, explicit_bias_fma):
    weight = torch.empty(64, 256, device="meta", dtype=torch.int8)
    plan = replace(
        nvidia.default_execution_plan(weight, target=AcceleratorTarget("cuda", "sm120"), rows=33),
        triton_specialize_m=specialize_m,
        triton_explicit_bias_fma=explicit_bias_fma,
    )
    assert plan.gemm_kernel == "triton"
    assert plan.gemm_specialize_m is specialize_m
    assert plan.gemm_explicit_bias_fma is explicit_bias_fma


@pytest.mark.gpu
@pytest.mark.skipif(not sm80_plus_available(), reason="requires NVIDIA SM80 or newer")
@pytest.mark.parametrize("specialize_m", [False, True])
@pytest.mark.parametrize("explicit_bias_fma", [False, True])
def test_gpu_triton_tail_scheduling_and_bias_rounding(specialize_m, explicit_bias_fma):
    torch.manual_seed(71)
    n, k = 64, 256
    weight = torch.randint(-127, 128, (n, k), device="cuda", dtype=torch.int8)
    weight_scale = torch.rand(n, 1, device="cuda") * 0.02
    bias = torch.randn(n, device="cuda", dtype=torch.float32)
    plan = replace(
        nvidia.default_execution_plan(weight, rows=33),
        triton_specialize_m=specialize_m,
        triton_explicit_bias_fma=explicit_bias_fma,
        allow_dp4a_gemv=False,
    )
    assert plan.gemm_kernel == "triton"
    assert plan.gemm_group_m == 0
    block_m = plan.gemm_block_m
    row_counts = (block_m, block_m + 1) if specialize_m else (block_m + 1, block_m + 3)
    with capture_triton_launch_metadata() as records:
        for rows in row_counts:
            value = torch.randint(-127, 128, (rows, k), device="cuda", dtype=torch.int8)
            row_scale = torch.rand(rows, device="cuda") * 0.02
            actual = nvidia.execute_prepared_linear(
                value, row_scale, weight, weight_scale, bias, torch.bfloat16, plan
            )
            expected = int8_ref.linear_prepared(
                value, row_scale, weight, weight_scale, torch.bfloat16, bias
            )
            torch.testing.assert_close(actual, expected)
    gemm_launches = [meta for meta in records if meta.get("name") == "int8_gemm_kernel"]
    assert len(gemm_launches) == len(row_counts)
    unique_fns = {meta["function"] for meta in gemm_launches}
    assert len(unique_fns) == (2 if specialize_m else 1)


@pytest.mark.parametrize(
    ("architecture", "rows", "n", "expected_kernel", "expected_tile", "expected_group_m"),
    [
        ("sm80", 8192, 96, "triton", None, 0),
        ("sm120", 64, 1000, "triton", None, 0),
        ("sm89", 8192, 256, "triton", (128, 128, 8), 8),
        ("sm89", 256, 1000, "triton", None, 0),
        ("sm89", 4, 1000, "triton", None, 0),
        ("sm89", 4096, 2000, "gluon_async_copy", (128, 256, 8), 16),
        ("sm89", 4096, 8192, "gluon_async_copy", (128, 256, 8), 16),
    ],
)
def test_nvidia_planner_selects_expected_grouping_and_gluon_schedules(
    architecture, rows, n, expected_kernel, expected_tile, expected_group_m
):
    weight = torch.empty(n, 1024, device="meta", dtype=torch.int8)
    plan = nvidia.default_execution_plan(
        weight, target=AcceleratorTarget("cuda", architecture), rows=rows
    )
    assert plan.gemm_kernel == expected_kernel
    assert plan.gemm_group_m == expected_group_m
    if expected_tile is not None:
        assert (plan.gemm_block_m, plan.gemm_block_n, plan.gemm_num_warps) == expected_tile


@pytest.mark.gpu
@pytest.mark.skipif(not sm80_plus_available(), reason="requires NVIDIA SM80 or newer")
@pytest.mark.parametrize("paired", [False, True])
def test_gpu_nvidia_gluon_and_grouped_triton_dispatch(paired):
    torch.manual_seed(73)
    rows, n, k = 256, 256, 256
    value = torch.randint(-127, 128, (rows, k), device="cuda", dtype=torch.int8)
    row_scale = torch.rand(rows, device="cuda") * 0.02
    weight = torch.randint(-127, 128, (n, k), device="cuda", dtype=torch.int8)
    weight_scale = torch.rand(n, 1, device="cuda") * 0.02
    second = (weight, weight_scale, None) if paired else None

    expected_first = int8_ref.linear_prepared(
        value, row_scale, weight, weight_scale, torch.bfloat16
    )
    expected = torch.cat((expected_first, expected_first), dim=-1) if paired else expected_first

    sm89 = AcceleratorTarget("cuda", "sm89")
    for plan_n in (2000, 8192):
        async_plan = nvidia.default_execution_plan(
            torch.empty(plan_n, k, device="meta", dtype=torch.int8), target=sm89, rows=4096
        )
        assert async_plan.gemm_kernel == "gluon_async_copy"
        with capture_triton_launches() as launched:
            actual = nvidia.execute_prepared_linear(
                value,
                row_scale,
                weight,
                weight_scale,
                None,
                torch.bfloat16,
                async_plan,
                second_projection=second,
                target=sm89,
            )
        assert launched == ["int8_async_copy_gemm_nvidia_kernel"]
        torch.testing.assert_close(actual, expected)

    for group_m in (0, 16):
        triton_plan = replace(
            nvidia_backend_mod.BACKEND.grouped_triton_plan(
                nvidia_backend_mod.BACKEND.select_execution_plan(sm89, in_features=k)
            ),
            gemm_group_m=group_m,
            triton_specialize_m=False,
            triton_explicit_bias_fma=True,
        )
        with capture_triton_launches() as launched:
            actual = nvidia.execute_prepared_linear(
                value,
                row_scale,
                weight,
                weight_scale,
                None,
                torch.bfloat16,
                triton_plan,
                second_projection=second,
            )
        assert launched == ["int8_gemm_kernel"]
        torch.testing.assert_close(actual, expected)

    if exact_sm120_available():
        sm120 = AcceleratorTarget("cuda", "sm120")
        for test_k, expected_kernel in (
            (256, "int8_tma_gemm_nvidia_kernel"),
            (264, "int8_gemm_kernel"),
        ):
            in_k = torch.randint(-127, 128, (rows, test_k), device="cuda", dtype=torch.int8)
            w_k = torch.randint(-127, 128, (n, test_k), device="cuda", dtype=torch.int8)
            sec_k = (w_k, weight_scale, None) if paired else None
            tma_plan = nvidia.default_execution_plan(
                torch.empty(1000, test_k, device="meta", dtype=torch.int8), target=sm120, rows=4096
            )
            assert tma_plan.gemm_kernel == "gluon_tma"
            with capture_triton_launches() as launched:
                actual = nvidia.execute_prepared_linear(
                    in_k,
                    row_scale,
                    w_k,
                    weight_scale,
                    None,
                    torch.bfloat16,
                    tma_plan,
                    second_projection=sec_k,
                    target=sm120,
                )
            assert launched == [expected_kernel]
            ref_first = int8_ref.linear_prepared(in_k, row_scale, w_k, weight_scale, torch.bfloat16)
            ref_out = torch.cat((ref_first, ref_first), dim=-1) if paired else ref_first
            torch.testing.assert_close(actual, ref_out)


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
    swiglu = Activation.swiglu()
    assert (
        implementation.prepare_input(
            value, 16, activation=swiglu, input_scale=input_scale, out=prepared, target=target
        )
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
        "activation": swiglu,
        "input_scale": input_scale,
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
    expected_gemm_plan = backend.default_execution_plan(
        weight, target=target, rows=rows, paired=True
    )
    assert launch_call.kwargs == {
        "logical_dtype": torch.float32,
        "execution_plan": expected_gemm_plan,
        "target": target,
    }
    # Verify paired=True doubles out_features when selecting NVIDIA tiles (1024x1024 -> 1024x2048).
    pair_w = torch.empty((1024, 256), device="meta", dtype=torch.int8)
    sm120 = AcceleratorTarget("cuda", "sm120")
    single_plan = nvidia.default_execution_plan(pair_w, target=sm120, rows=1024, paired=False)
    paired_plan = nvidia.default_execution_plan(pair_w, target=sm120, rows=1024, paired=True)
    assert (single_plan.gemm_block_m, single_plan.gemm_block_n) != (
        paired_plan.gemm_block_m,
        paired_plan.gemm_block_n,
    )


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
    # Small/medium aligned shapes now fuse SwiGLU across all palette tiles on SM80-SM121.
    assert nvidia.supports_prepared_swiglu(
        small_weight, small_weight, torch.bfloat16, rows=160, target=sm89
    )
    assert nvidia.supports_prepared_swiglu(
        small_weight, small_weight, torch.bfloat16, rows=160, target=sm120
    )
    assert nvidia.supports_prepared_swiglu(
        medium_weight, medium_weight, torch.bfloat16, rows=16, target=sm89
    )
    # Wave-tail shapes stay on fused SwiGLU across all SM counts via Triton or Gluon tiles.
    for cliff_rows, cliff_inter in ((1024, 8192), (2048, 4096), (4096, 2048)):
        cliff_w = torch.empty((cliff_inter, aligned_k), device="meta", dtype=torch.int8)
        for sms in (84, 128, 170):
            plan = nvidia_backend_mod.BACKEND.select_execution_plan(
                sm120,
                in_features=aligned_k,
                rows=cliff_rows,
                out_features=2 * cliff_inter,
                num_sms=sms,
            )
            assert plan.gemm_kernel in ("triton", "gluon_tma")
            assert nvidia.supports_prepared_swiglu(
                cliff_w, cliff_w, torch.bfloat16, execution_plan=plan, target=sm120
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


@pytest.mark.gpu
@pytest.mark.skipif(not sm80_plus_available(), reason="requires NVIDIA SM80 or newer")
def test_gpu_nvidia_swiglu_dispatches_descriptor_plain_and_gluon_kernels() -> None:
    torch.manual_seed(77)
    sm89 = AcceleratorTarget("cuda", "sm89")
    for rows, width, expected_tile, expected_kernel in (
        (16, 256, (16, 32), "int8_swiglu_gemm_nvidia_kernel"),
        (64, 2560, (64, 64), "int8_swiglu_gemm_nvidia_kernel"),
        (256, 2560, (128, 128), "int8_async_copy_swiglu_gemm_nvidia_kernel"),
        (1537, 1000, (128, 256), "int8_async_copy_swiglu_gemm_nvidia_kernel"),
    ):
        q = torch.randint(-127, 128, (rows, 256), device="cuda", dtype=torch.int8)
        s = torch.rand(rows, device="cuda") * 0.02
        w0 = torch.randint(-127, 128, (width, 256), device="cuda", dtype=torch.int8)
        w1 = torch.randint(-127, 128, (width, 256), device="cuda", dtype=torch.int8)
        s0 = torch.rand(width, device="cuda") * 0.02
        s1 = torch.rand(width, device="cuda") * 0.02
        plan = nvidia.default_execution_plan(w0, target=sm89, rows=rows, paired=True)
        assert (plan.gemm_block_m, plan.gemm_block_n) == expected_tile
        with capture_triton_launches() as launched:
            actual = nvidia.linear_prepared_swiglu(
                q, s, w0, s0, None, (w1, s1, None), torch.bfloat16, target=sm89
            )
        assert launched == [expected_kernel]
        paired = nvidia.linear_prepared(
            q, s, w0, s0, None, torch.bfloat16, second_projection=(w1, s1, None), target=sm89
        )
        up_p, gate_p = paired.chunk(2, dim=-1)
        expected = (up_p.float() * torch.nn.functional.silu(gate_p.float())).to(torch.bfloat16)
        torch.testing.assert_close(
            actual,
            expected,
            rtol=2 * torch.finfo(torch.bfloat16).eps,
            atol=torch.finfo(torch.bfloat16).smallest_normal,
        )

    if exact_sm120_available():
        sm120 = AcceleratorTarget("cuda", "sm120")
        for rows, width, expected_tile, expected_kernel in (
            (16, 256, (16, 32), "int8_descriptor_swiglu_gemm_nvidia_kernel"),
            (128, 2560, (64, 128), "int8_descriptor_swiglu_gemm_nvidia_kernel"),
            (256, 2560, (128, 128), "int8_descriptor_swiglu_gemm_nvidia_kernel"),
            (1024, 4096, (128, 256), "int8_tma_swiglu_gemm_nvidia_kernel"),
        ):
            q = torch.randint(-127, 128, (rows, 256), device="cuda", dtype=torch.int8)
            s = torch.rand(rows, device="cuda") * 0.02
            w0 = torch.randint(-127, 128, (width, 256), device="cuda", dtype=torch.int8)
            w1 = torch.randint(-127, 128, (width, 256), device="cuda", dtype=torch.int8)
            s0 = torch.rand(width, device="cuda") * 0.02
            s1 = torch.rand(width, device="cuda") * 0.02
            plan = nvidia.default_execution_plan(w0, target=sm120, rows=rows, paired=True)
            assert (plan.gemm_block_m, plan.gemm_block_n) == expected_tile
            with capture_triton_launches() as launched:
                actual = nvidia.linear_prepared_swiglu(
                    q, s, w0, s0, None, (w1, s1, None), torch.bfloat16, target=sm120
                )
            assert launched == [expected_kernel]
            paired = nvidia.linear_prepared(
                q, s, w0, s0, None, torch.bfloat16, second_projection=(w1, s1, None), target=sm120
            )
            up_p, gate_p = paired.chunk(2, dim=-1)
            expected = (up_p.float() * torch.nn.functional.silu(gate_p.float())).to(torch.bfloat16)
            torch.testing.assert_close(
                actual,
                expected,
                rtol=2 * torch.finfo(torch.bfloat16).eps,
                atol=torch.finfo(torch.bfloat16).smallest_normal,
            )

        # Regression: contiguous size-1-row views with non-16B stride(0) (e.g. shape=(1, 16),
        # stride=(24, 1)) must not fail TensorDescriptor stride alignment checks.
        q1 = torch.randint(-127, 128, (4, 24), device="cuda", dtype=torch.int8)[:1, :16]
        w1_a = torch.randint(-127, 128, (4, 24), device="cuda", dtype=torch.int8)[:1, :16]
        w1_b = torch.randint(-127, 128, (4, 24), device="cuda", dtype=torch.int8)[:1, :16]
        assert q1.is_contiguous()
        assert q1.stride(0) == 24
        assert w1_a.is_contiguous()
        assert w1_a.stride(0) == 24
        s1_in = torch.rand(1, device="cuda") * 0.02
        s1_w = torch.rand(1, device="cuda") * 0.02
        with capture_triton_launches() as launched:
            actual_1r = nvidia.linear_prepared_swiglu(
                q1, s1_in, w1_a, s1_w, None, (w1_b, s1_w, None), torch.bfloat16, target=sm120
            )
        assert launched == ["int8_descriptor_swiglu_gemm_nvidia_kernel"]
        paired_1r = nvidia.linear_prepared(
            q1,
            s1_in,
            w1_a,
            s1_w,
            None,
            torch.bfloat16,
            second_projection=(w1_b, s1_w, None),
            target=sm120,
        )
        up_1r, gate_1r = paired_1r.chunk(2, dim=-1)
        exp_1r = (up_1r.float() * torch.nn.functional.silu(gate_1r.float())).to(torch.bfloat16)
        torch.testing.assert_close(
            actual_1r,
            exp_1r,
            rtol=2 * torch.finfo(torch.bfloat16).eps,
            atol=torch.finfo(torch.bfloat16).smallest_normal,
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
        int8_weight_dispatch.fused_rotate_quantize_input(
            value, qdata, scale, 16, num_warps=4, target=target
        )
    assert (qdata == 99).all()
    assert (scale == -99.0).all()


def _assert_validated_linear_dispatches_to_custom_op():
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
        activation = torch.zeros(3, 32, device="cuda:0")
        bias = torch.ones(7, device="cuda:0")
        with RecordCustomOp():
            int8_ops.linear(activation, qdata, scale, torch.float32, 16, bias)
    assert len(calls) == 1
    call_args, call_kwargs = calls[0]
    assert len(call_args) == 5
    assert all(
        actual is expected
        for actual, expected in zip(call_args[:4], (activation, qdata, scale, bias), strict=True)
    )
    assert call_args[4:] == (16,)
    assert call_kwargs == {}
    with pytest.raises(ValueError, match="optimized linear is unavailable"):
        torch.ops.piper_kernels.convrot_int8_linear.default(
            torch.zeros(3, 32),
            torch.zeros(7, 32, dtype=torch.int8),
            torch.ones(7, 1),
            torch.ones(7),
            16,
        )


@pytest.mark.parametrize("operation", ["linear", "add_", "addmm_"])
def test_validated_operations_call_the_selected_implementation(operation):
    if operation == "linear":
        _assert_validated_linear_dispatches_to_custom_op()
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


def _aligned_int8_2d(rows: int, cols: int, *, device: str = "cpu", offset: int = 0) -> torch.Tensor:
    numel = rows * cols
    storage = torch.empty((numel + offset + 16,), dtype=torch.int8, device=device)
    base = (-storage.data_ptr()) % 16
    return storage[base + offset : base + offset + numel].view(rows, cols)


def test_nvidia_launch_alignment_checks_contiguity_and_pointer_alignment() -> None:
    aligned = _aligned_int8_2d(64, 128)
    unaligned_ptr = _aligned_int8_2d(64, 128, offset=1)
    unaligned_cols = _aligned_int8_2d(64, 24)
    non_contig = _aligned_int8_2d(64, 256)[:, ::2]
    assert nvidia_launch.operands_aligned(aligned)
    assert not nvidia_launch.operands_aligned(unaligned_ptr)
    assert not nvidia_launch.operands_aligned(unaligned_cols)
    assert not nvidia_launch.operands_aligned(non_contig)
    assert not nvidia_launch.dp4a_operands_aligned(aligned)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
def test_nvidia_dp4a_launch_alignment_checks_cuda_operands() -> None:
    aligned = _aligned_int8_2d(64, 128, device="cuda")
    unaligned_ptr = _aligned_int8_2d(64, 128, device="cuda", offset=1)
    non_contig = _aligned_int8_2d(64, 256, device="cuda")[:, ::2]
    wrong_dtype = aligned.to(torch.uint8)
    assert nvidia_launch.dp4a_operands_aligned(aligned)
    assert not nvidia_launch.dp4a_operands_aligned(unaligned_ptr)
    assert not nvidia_launch.dp4a_operands_aligned(non_contig)
    assert not nvidia_launch.dp4a_operands_aligned(wrong_dtype)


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
            (output,) = linear_projections(
                activation, [(weight, bias)], activation=Activation.swiglu()
            )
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
                execution_plan=plan,
                target=target,
                out=bad_prep,
            )
    fake_prep.fused_rotate_quantize_input.assert_not_called()

    empty_q, empty_s = implementation.prepare_input_with_plan(
        torch.empty(0, 32),
        32,
        16,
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
            execution_plan=plan,
            target=target,
            out=provided,
        )
        is provided
    )
    fake_prep.fused_rotate_quantize_input.assert_not_called()
    fake_prep.quantize_input.assert_not_called()
