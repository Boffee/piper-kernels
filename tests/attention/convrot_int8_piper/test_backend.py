"""Sparse fusion owns tensor contracts; selected operations own execution."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from _accelerators import (
    forbid_device_probes,
    forbid_triton_driver,
    mock_cuda_target,
    mock_rocm_target,
)
from torch._subclasses.fake_tensor import FakeTensorMode

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention import SparsePiperConfig
from piper_kernels.attention._projected.convrot.int8_piper import (
    contracts,
    dispatch,
    ops,
    reference,
    validation,
)
from piper_kernels.attention._projected.convrot.int8_piper._amd import (
    backend as amd_backend,
)
from piper_kernels.attention._projected.convrot.int8_piper._amd import (
    tuning as amd_tuning,
)
from piper_kernels.attention._projected.convrot.int8_piper._nvidia import (
    backend as nvidia_backend,
)
from piper_kernels.attention._projected.convrot.int8_piper._nvidia import (
    tuning as nvidia_tuning,
)
from piper_kernels.ops._linear.convrot.int8 import dispatch as linear_dispatch
from piper_kernels.ops._linear.convrot.int8 import reference as linear_reference

_ = ops
_MEAN_ROUTING = 1
_MINMAX_ROUTING = 0
_DEFAULT_PROFILE = SparsePiperConfig((0.5, 0.75, 1.0))._ratio_profile


def _mock_target(
    monkeypatch,
    backend: str,
    arch: tuple[int, int] | str | None,
    *,
    platform: str = "linux",
) -> None:
    monkeypatch.setattr(sys, "platform", platform)
    if backend == "cuda":
        assert isinstance(arch, tuple)
        mock_cuda_target(monkeypatch, arch)
    elif backend == "hip":
        assert isinstance(arch, str)
        mock_rocm_target(monkeypatch, arch)


def _operands(sequence=193, heads=3, head_dim=128, input_features=272, device="cuda:1"):
    return (
        torch.empty((2, sequence, input_features), device=device, dtype=torch.int8),
        torch.empty((2, sequence), device=device),
        torch.empty((heads * head_dim, input_features), device=device, dtype=torch.int8),
        torch.empty((heads * head_dim, 1), device=device),
        torch.empty(head_dim, device=device, dtype=torch.bfloat16),
        torch.empty((sequence, head_dim * 3 // 4), device=device),
        torch.empty((sequence, head_dim * 3 // 4), device=device),
    )


def _call(
    operation,
    operands,
    routing=_MINMAX_ROUTING,
    *,
    bias=None,
):
    head_dim = operands[4].shape[0]
    if operation == "query":
        return dispatch.launch_query_projection_range(
            *operands, 1e-6, head_dim**-0.5, routing, None, head_dim=head_dim, bias=bias
        )
    if operation == "key":
        return torch.ops.piper_kernels.convrot_int8_piper_project_key.default(
            *operands, 1e-6, routing, None, head_dim=head_dim, bias=bias
        )
    qdata, scale, weight, weight_scale, *_ = operands
    return torch.ops.piper_kernels.convrot_int8_piper_project_value.default(
        qdata,
        scale,
        weight,
        weight_scale,
        None,
        head_dim=head_dim,
        bias=bias,
    )


@pytest.mark.parametrize(
    ("backend", "arch", "expected_target"),
    [
        ("cuda", (12, 0), True),
        ("cuda", (12, 1), True),
        ("cuda", (8, 9), True),
        ("cuda", (8, 6), True),
        ("cuda", (8, 0), True),
        ("cuda", (9, 0), False),
        ("hip", "gfx1201", True),
        ("hip", "gfx1200", True),
        ("hip", "gfx1100", False),
        ("cpu", None, False),
    ],
)
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("platform", ["linux", "win32", "darwin"])
def test_projection_selection_uses_operand_target_and_keeps_support_closed(
    monkeypatch, backend, arch, expected_target, head_dim, platform
):
    supported = expected_target and (backend != "hip" or platform in ("linux", "win32"))
    with FakeTensorMode():
        operand = torch.empty((1,), device="cpu" if backend == "cpu" else "cuda:0")
        _mock_target(monkeypatch, backend, arch, platform=platform)
        selected = dispatch.select_projection_backend(operand, head_dim=head_dim)
        assert (selected is not None) is supported


@pytest.mark.parametrize("is_hip", [False, True])
def test_selectors_resolve_operand_device_not_current_device(monkeypatch, is_hip):
    device = torch.device("cuda:1")
    monkeypatch.setattr(
        torch.cuda, "current_device", Mock(side_effect=AssertionError("current GPU"))
    )
    if is_hip:
        monkeypatch.setattr(sys, "platform", "linux")
        probe = mock_rocm_target(monkeypatch, "gfx1201")
    else:
        probe = mock_cuda_target(monkeypatch, (12, 0))

    with FakeTensorMode():
        operand = torch.empty((1,), device="cuda:1")
        assert dispatch.select_projection_backend(operand, head_dim=128) is not None
        assert dispatch.select_output_backend(operand) is not None
    assert probe.call_count >= 2
    assert all(call.args == (device,) for call in probe.call_args_list)


@pytest.mark.parametrize("operation", ["query", "key", "value"])
@pytest.mark.parametrize("routing", [_MINMAX_ROUTING, _MEAN_ROUTING])
def test_projection_facades_forward_shared_buffers_without_execution_plans(
    monkeypatch, operation, routing
):
    forbid_device_probes(monkeypatch, "direct target probe")
    if operation == "query":
        execute = Mock()
        backend = SimpleNamespace(project_query=execute)
        with FakeTensorMode():
            operands = _operands()
            result = dispatch.launch_query_projection_range(
                *operands,
                1e-6,
                128**-0.5,
                routing,
                chunk_start=64,
                chunk_rows=129,
                backend=backend,
            )
        execute.assert_called_once()
        assert not execute.call_args.kwargs
        call_operands = execute.call_args.args[0]
        assert isinstance(call_operands, contracts.SparseQueryOperands)
        assert call_operands.input_qdata is operands[0]
        assert all(left is right for left, right in zip(result, call_operands.out, strict=True))
        assert call_operands.bias is None
        assert call_operands.chunk_start == 64
        assert call_operands.chunk_rows == 129
        assert result[0].dtype is torch.int8
        assert all(tensor.dtype is torch.float32 for tensor in result[1:])
        assert result[0].shape == (2, 3, 192, 128)
        assert result[1].shape == (2, 3, 192)
        assert result[2].shape == (2, 3, 3, 128)
        return

    with FakeTensorMode(), forbid_triton_driver("fake op must not launch Triton"):
        operands = _operands()
        result = _call(operation, operands, routing=routing)
    assert result[0].dtype is torch.int8
    if operation == "key":
        assert [tensor.dtype for tensor in result] == [
            torch.int8,
            torch.float32,
            torch.int8,
            torch.float32,
            torch.float32,
            torch.float32,
        ]
        assert result[0].shape == (2, 3, 256, 128)
        assert result[1].shape == (2, 3, 256)
        assert result[2].shape == (2, 3, 4, 2, 128)
        assert result[3].shape == (2, 3, 4, 2)
        assert result[4].shape == (2, 3, 4, 128)
        assert result[5].shape == (2, 3, 0 if routing == _MEAN_ROUTING else 4, 128)
    else:
        assert [tensor.dtype for tensor in result] == [torch.int8, torch.float32, torch.bfloat16]
        assert result[0].shape == (2, 3, 4, 128, 64)
        assert result[1].shape == (2, 3, 256)
        assert result[2].shape == (2, 3, 4, 128)


@pytest.mark.parametrize("operation", ["query", "key", "value"])
@pytest.mark.parametrize("head_dim", [64, 128])
def test_unvalidated_projection_rejects_before_output_allocation(monkeypatch, operation, head_dim):
    operands = _operands(head_dim=head_dim, device="cpu")
    monkeypatch.setattr(torch, "empty", Mock(side_effect=AssertionError("allocated outputs")))
    with pytest.raises(ValueError, match="sparse projections are unavailable"):
        _call(operation, operands)


@pytest.mark.parametrize(
    ("rows", "overrides", "error"),
    [
        (63, {}, "at least 64 sequence rows"),
        (64, {"routing_mode": -1}, "routing mode"),
        (64, {"softmax_scale": 0.0}, "softmax scale"),
        (64, {"block_lengths": torch.empty(2, dtype=torch.int32)}, "block lengths"),
    ],
)
def test_standalone_query_rejects_invalid_metadata_before_dispatch(rows, overrides, error):
    options = {"norm_epsilon": 1e-6, "softmax_scale": 128**-0.5, "routing_mode": _MINMAX_ROUTING}
    with pytest.raises(ValueError, match=error):
        dispatch.launch_query_projection_range(
            *_operands(sequence=rows, device="cpu"), **(options | overrides)
        )


@pytest.mark.parametrize(
    "target",
    [
        AcceleratorTarget("cuda", "sm80"),
        AcceleratorTarget("cuda", "sm86"),
        AcceleratorTarget("cuda", "sm89"),
        AcceleratorTarget("cuda", "sm120"),
        AcceleratorTarget("cuda", "sm121"),
        AcceleratorTarget("hip", "gfx1200"),
        AcceleratorTarget("hip", "gfx1201"),
    ],
)
@pytest.mark.parametrize("platform", ["linux", "win32"])
def test_output_support_resolves_linear_backend_for_supported_targets(
    monkeypatch, target, platform
):
    monkeypatch.setattr(sys, "platform", platform)
    forbid_device_probes(monkeypatch, "explicit target probed hardware")
    operand = torch.empty(1)
    expected = linear_dispatch.select_linear_backend(operand, target=target)
    assert expected is not None
    assert dispatch.select_output_backend(operand, target=target) is expected


@pytest.mark.parametrize(
    ("platform", "target"),
    [
        ("linux", AcceleratorTarget("hip", "gfx1100")),
        ("linux", AcceleratorTarget("cuda", "sm90")),
        ("win32", AcceleratorTarget("cuda", "sm90")),
        ("linux", AcceleratorTarget("cpu")),
        ("win32", AcceleratorTarget("hip", "gfx1100")),
        ("win32", AcceleratorTarget("cpu")),
        ("darwin", AcceleratorTarget("hip", "gfx1200")),
        ("darwin", AcceleratorTarget("hip", "gfx1201")),
    ],
)
def test_unvalidated_output_integration_is_rejected(monkeypatch, platform, target):
    monkeypatch.setattr(sys, "platform", platform)
    forbid_device_probes(monkeypatch, "resolved unsupported device")
    assert dispatch.select_output_backend(torch.empty(1), target=target) is None


@pytest.mark.parametrize("missing", ["output", "projection"])
def test_output_fusion_rejects_before_attention_preparation_or_allocation(monkeypatch, missing):
    if missing == "output":
        mock_cuda_target(monkeypatch, (12, 0))
        capabilities = iter([(12, 0), (9, 0)])
        monkeypatch.setattr(
            torch.cuda,
            "get_device_capability",
            lambda _dev=None: next(capabilities, (9, 0)),
        )
        operand_device = "cuda:0"
    else:
        mock_cuda_target(monkeypatch, (9, 0))
        operand_device = "cuda:1"
    with FakeTensorMode():
        operands = _operands(device=operand_device)
        storage = torch.empty((2, 3, 256, 128), device=operand_device, dtype=torch.int8)
        weight_qdata = torch.empty((384, 3 * 128), device=operand_device, dtype=torch.int8)
        weight_scale = torch.empty((384, 1), device=operand_device, dtype=torch.float32)
        allocate = Mock(side_effect=AssertionError("allocated unsupported workspace"))
        monkeypatch.setattr(torch, "empty", allocate)
        message = (
            "sparse projections are unavailable"
            if missing == "projection"
            else "sparse output fusion is unavailable"
        )
        with (
            forbid_triton_driver("prepared unsupported attention"),
            pytest.raises(ValueError, match=message),
        ):
            ops.projected_query_attention_output_op._init_fn(
                *operands,
                1e-6,
                128**-0.5,
                storage,
                storage,
                storage,
                storage,
                storage,
                storage,
                storage,
                storage,
                storage,
                _DEFAULT_PROFILE,
                4,
                193,
                _MINMAX_ROUTING,
                weight_qdata,
                weight_scale,
                None,
                64,
                128,
            )
    allocate.assert_not_called()


@pytest.mark.parametrize(
    ("chunk_start", "chunk_rows"),
    [
        (-64, 64),
        (1, 64),
        (True, 64),
        (0, 0),
        (0, True),
        (128, 66),
    ],
)
def test_query_projection_range_validation_rejects_invalid_windows(
    monkeypatch, chunk_start, chunk_rows
):
    mock_cuda_target(monkeypatch, (12, 0))
    with FakeTensorMode():
        operands = _operands(sequence=193, device="cuda:0")
        allocate = Mock(side_effect=AssertionError("allocated storage for invalid window"))
        monkeypatch.setattr(torch, "empty", allocate)
        with (
            forbid_triton_driver("compiled projection for invalid window"),
            pytest.raises(
                ValueError, match="Q projection range must be a nonempty aligned sequence window"
            ),
        ):
            dispatch.launch_query_projection_range(
                *operands,
                1e-6,
                128**-0.5,
                _MINMAX_ROUTING,
                chunk_start=chunk_start,
                chunk_rows=chunk_rows,
                head_dim=128,
            )
    allocate.assert_not_called()


def _call_impl(
    operation,
    operands,
    routing=_MINMAX_ROUTING,
    *,
    bias=None,
):
    head_dim = operands[4].shape[0]
    if operation == "query":
        return dispatch.launch_query_projection_range(
            *operands,
            1e-6,
            head_dim**-0.5,
            routing,
            chunk_start=64,
            chunk_rows=129,
            bias=bias,
        )
    if operation == "key":
        return dispatch.launch_key_projection(*operands, 1e-6, routing, bias=bias)
    qdata, scale, weight, weight_scale, *_ = operands
    return dispatch.launch_value_projection(
        qdata,
        scale,
        weight,
        weight_scale,
        None,
        head_dim=head_dim,
        bias=bias,
    )


@pytest.mark.parametrize("operation", ["query", "key", "value"])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize(
    "target",
    [
        AcceleratorTarget("cuda", "sm120"),
        AcceleratorTarget("cuda", "sm89"),
        AcceleratorTarget("hip", "gfx1201"),
    ],
)
def test_backend_launch_schedule_and_fp32_math_are_preserved(operation, head_dim, target):
    is_amd = target.is_amd_hip
    backend = amd_backend.BACKEND if is_amd else nvidia_backend.BACKEND
    plan = backend.plan_projection(
        target,
        contracts.SparseProjectionInputs(
            operation=operation,
            head_dim=head_dim,
            input_features=272,
            heads=3,
            rotary_dim=0 if operation == "value" else head_dim * 3 // 4,
            operands_aligned=False,
        ),
    )
    assert not plan.uses_gluon
    assert plan.block_m in (64, 128)
    assert plan.heads_per_program in (1, 2)
    if operation == "query":
        assert plan.block_m == 64
    assert plan.block_k in (32, 64, 128)
    assert plan.group_m >= 0
    assert plan.num_warps in (2, 4, 8)
    assert 1 <= plan.num_stages <= 4
    assert plan.round_rsqrt_to_nearest is (not is_amd)

    rows = 129 if operation == "query" else 193
    launches = plan.to_execution_plan().iter_row_block_launches(2, rows, 272, 3)
    assert len(launches) == 2
    grid_heads = (3 + plan.heads_per_program - 1) // plan.heads_per_program
    assert [grid for grid, *_ in launches] == [
        (rows // plan.block_m, grid_heads, 2),
        (1, grid_heads, 2),
    ]
    assert [offset for _, offset, _, _ in launches] == [0, rows // plan.block_m]
    assert [aligned_rows for _, _, aligned_rows, _ in launches] == [True, False]
    assert [aligned_proj for _, _, _, aligned_proj in launches] == [False, False]


def test_amd_policy_and_gluon_eligibility_contracts():
    rdna4 = AcceleratorTarget("hip", "gfx1201")
    backend = amd_backend.make_backend(amd_tuning.ARCH_TUNINGS["gfx1201"])

    def _uses_gluon(
        operation,
        *,
        head_dim,
        input_features,
        heads,
        rotary_dim=0,
        operands_aligned=True,
    ):
        return backend.plan_projection(
            rdna4,
            contracts.SparseProjectionInputs(
                operation=operation,
                head_dim=head_dim,
                input_features=input_features,
                heads=heads,
                rotary_dim=rotary_dim,
                operands_aligned=operands_aligned,
            ),
        ).uses_gluon

    assert _uses_gluon("query", head_dim=64, input_features=192, heads=2, rotary_dim=48)
    assert _uses_gluon("key", head_dim=128, input_features=256, heads=1, rotary_dim=96)
    assert _uses_gluon("value", head_dim=64, input_features=64, heads=2)
    # Unsupported shapes, counts, rotary widths, or alignment fall back to Triton.
    assert not _uses_gluon("query", head_dim=64, input_features=192, heads=3)
    assert not _uses_gluon("query", head_dim=64, input_features=272, heads=4)
    assert not _uses_gluon("key", head_dim=64, input_features=32, heads=2)
    assert not _uses_gluon("query", head_dim=64, input_features=256, heads=4, rotary_dim=16)
    assert not _uses_gluon("key", head_dim=128, input_features=256, heads=3, rotary_dim=48)
    with pytest.raises(ValueError, match="No matching AMD sparse projection rule"):
        _uses_gluon("query", head_dim=32, input_features=256, heads=4)
    assert not _uses_gluon(
        "query", head_dim=128, input_features=256, heads=4, operands_aligned=False
    )

    with FakeTensorMode():
        q_in = torch.empty((1, 256, 256), device="cuda:0", dtype=torch.int8)
        w_d64_even = torch.empty((4 * 64, 256), device="cuda:0", dtype=torch.int8)
        w_d64_odd = torch.empty((3 * 64, 256), device="cuda:0", dtype=torch.int8)
        w_d128 = torch.empty((3 * 128, 256), device="cuda:0", dtype=torch.int8)
        triton_key_d64_block_m = amd_tuning.match_projection_rule(
            amd_tuning.ARCH_TUNINGS["gfx1201"].key, head_dim=64, gluon_eligible=False
        ).block_m
        assert triton_key_d64_block_m != 128

        assert (
            backend.partial_row_block_size(
                q_in, w_d64_even, operation="key", head_dim=64, rotary_dim=48, target=rdna4
            )
            == 128
        )
        assert (
            backend.partial_row_block_size(
                q_in[:, ::2],
                w_d64_even,
                operation="key",
                head_dim=64,
                rotary_dim=48,
                target=rdna4,
            )
            == triton_key_d64_block_m
        )
        assert (
            backend.partial_row_block_size(
                q_in,
                w_d64_even[:, ::2],
                operation="key",
                head_dim=64,
                rotary_dim=48,
                target=rdna4,
            )
            == triton_key_d64_block_m
        )
        # Signed 32-bit FP32 byte-offset check: 8_388_608 * 64 * 4 exceeds 2**31 bytes.
        q_fits_fp32 = torch.empty((1, 4_000_000, 64), device="cuda:0", dtype=torch.int8)
        q_large_fp32 = torch.empty((1, 8_388_608, 64), device="cuda:0", dtype=torch.int8)
        w_small = torch.empty((4 * 64, 64), device="cuda:0", dtype=torch.int8)
        assert (
            backend.partial_row_block_size(
                q_fits_fp32, w_small, operation="key", head_dim=64, rotary_dim=64, target=rdna4
            )
            == 128
        )
        assert (
            backend.partial_row_block_size(
                q_large_fp32, w_small, operation="key", head_dim=64, rotary_dim=64, target=rdna4
            )
            == triton_key_d64_block_m
        )

        q_plan = backend.plan_projection(
            rdna4,
            contracts.SparseProjectionInputs(
                operation="query",
                head_dim=64,
                input_features=256,
                heads=4,
                rotary_dim=48,
                operands_aligned=True,
            ),
        )
        assert q_plan.kernel == "gluon"
        assert q_plan.block_m == 128
        assert q_plan.heads_per_program == 2
        assert q_plan.num_warps == 8

        d128_plan = backend.plan_projection(
            rdna4,
            contracts.SparseProjectionInputs(
                operation="key",
                head_dim=128,
                input_features=256,
                heads=3,
                rotary_dim=96,
                operands_aligned=True,
            ),
        )
        assert d128_plan.kernel == "gluon"
        assert d128_plan.block_m == 128
        assert d128_plan.heads_per_program == 1
        assert (
            d128_plan.waves_per_eu
            == amd_tuning.match_projection_rule(
                amd_tuning.ARCH_TUNINGS["gfx1201"].key, head_dim=128, gluon_eligible=True
            ).waves_per_eu
        )
        assert (
            backend.partial_row_block_size(
                q_in,
                w_d128,
                operation="value",
                head_dim=128,
                target=rdna4,
            )
            == 128
        )
        assert (
            backend.partial_row_block_size(
                q_in, w_d64_odd, operation="key", head_dim=64, target=rdna4
            )
            == triton_key_d64_block_m
        )


def test_vendor_tuning_rejects_illegal_configs_and_selects_sm89_async_copy():
    sm89 = AcceleratorTarget("cuda", "sm89")
    base_nv = nvidia_tuning.ARCH_TUNINGS["sm120"]

    # NVIDIA validation rejects TMA on SM89 and Gluon on D64 or gluon_eligible=False.
    with pytest.raises(ValueError, match="gluon_tma requires TMA"):
        nvidia_tuning.validate_tuning(nvidia_tuning.ARCH_TUNINGS["sm120"], arch="sm89")
    bad_nv_d64 = nvidia_tuning.NvidiaArchTuning(
        query=nvidia_tuning.NvidiaProjectionTuning(
            rules=(
                nvidia_tuning.NvidiaProjectionRule(
                    head_dim=64,
                    gluon_eligible=True,
                    cfg=nvidia_tuning.NvidiaProjectionConfig("gluon_async_copy", 128, 64, 1, 4, 3),
                ),
                *base_nv.query.rules,
            )
        ),
        key=base_nv.key,
        value=base_nv.value,
    )
    with pytest.raises(ValueError, match="requires head_dim=128"):
        nvidia_tuning.validate_tuning(bad_nv_d64, arch="sm89")
    assert (
        nvidia_backend.BACKEND.plan_projection(
            sm89,
            contracts.SparseProjectionInputs(
                operation="query",
                head_dim=128,
                input_features=256,
                heads=4,
                rotary_dim=96,
                operands_aligned=True,
            ),
        ).kernel
        == "gluon_async_copy"
    )

    base_amd = amd_tuning.ARCH_TUNINGS["gfx1201"]
    bad_amd_triton_waves = amd_tuning.AmdArchTuning(
        query=base_amd.query,
        key=amd_tuning.AmdProjectionTuning(
            rules=(
                amd_tuning.AmdProjectionRule(
                    head_dim=128,
                    gluon_eligible=False,
                    cfg=amd_tuning.AmdProjectionConfig("triton", 64, 64, 1, 4, 2, 8, True, "6,8"),
                ),
                *base_amd.key.rules,
            )
        ),
        value=base_amd.value,
    )
    with pytest.raises(ValueError, match="does not support waves_per_eu"):
        amd_tuning.validate_tuning(bad_amd_triton_waves, arch="gfx1201")


@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("routing_mode", [_MINMAX_ROUTING, _MEAN_ROUTING])
def test_reference_projections_run_on_cpu_with_expected_shapes(head_dim, routing_mode):
    torch.manual_seed(17)
    batch, seq, heads, width = 1, 65, 2, 64
    rotary = head_dim * 3 // 4
    x = torch.randint(-64, 64, (batch, seq, width), dtype=torch.int8)
    xs = torch.rand((batch, seq), dtype=torch.float32) * 0.01 + 0.001
    w = torch.randint(-64, 64, (heads * head_dim, width), dtype=torch.int8)
    ws = torch.rand((heads * head_dim, 1), dtype=torch.float32) * 0.01 + 0.001
    norm = torch.rand((head_dim,), dtype=torch.bfloat16) + 0.5
    angles = torch.rand((seq, rotary), dtype=torch.float32)
    cos, sin = angles.cos(), angles.sin()
    bias = torch.randn((heads * head_dim,), dtype=torch.bfloat16)

    q_out = reference.reference_project_query(
        x,
        xs,
        w,
        ws,
        norm,
        cos,
        sin,
        head_dim=head_dim,
        norm_epsilon=1e-5,
        softmax_scale=head_dim**-0.5,
        routing_mode=routing_mode,
        bias=bias,
    )
    assert q_out[0].shape == (batch, heads, 128, head_dim)
    assert q_out[1].shape == (batch, heads, 128)
    assert q_out[2].shape == (batch, heads, 2, head_dim)
    assert all(torch.isfinite(t.float()).all() for t in q_out)

    k_out = reference.reference_project_key(
        x,
        xs,
        w,
        ws,
        norm,
        cos,
        sin,
        head_dim=head_dim,
        norm_epsilon=1e-5,
        routing_mode=routing_mode,
        bias=bias,
    )
    assert k_out[0].shape == (batch, heads, 128, head_dim)
    assert k_out[1].shape == (batch, heads, 128)
    assert k_out[5].shape == (batch, heads, 0 if routing_mode == _MEAN_ROUTING else 2, head_dim)
    assert all(torch.isfinite(t.float()).all() for t in k_out if t.numel() > 0)

    for packed_amd in (False, True):
        v_out = reference.reference_project_value(
            x, xs, w, ws, head_dim=head_dim, bias=bias, packed_amd=packed_amd
        )
        assert v_out[0].shape == (batch, heads, 2, head_dim, 64)
        assert v_out[1].shape == (batch, heads, 128)
        assert v_out[2].shape == (batch, heads, 2, head_dim)
        assert all(torch.isfinite(t.float()).all() for t in v_out)


def test_resolve_row_block_launches_covers_full_tail_and_partial_ranges():
    exec_plan = contracts.SparseProjectionPlan(
        accel_backend="cuda",
        kernel="triton",
        block_m=128,
        block_k=64,
        heads_per_program=1,
        num_warps=4,
        num_stages=2,
    ).to_execution_plan()

    def _launches(rows, *, start_row_block=0, num_row_blocks=None):
        return tuple(
            (grid[0], offset, aligned_rows)
            for grid, offset, aligned_rows, _ in exec_plan.iter_row_block_launches(
                1,
                rows,
                128,
                1,
                start_row_block=start_row_block,
                num_row_blocks=num_row_blocks,
            )
        )

    assert _launches(0) == ()
    assert _launches(256) == ((2, 0, True),)
    assert _launches(205) == ((1, 0, True), (1, 1, False))
    assert _launches(384, start_row_block=1, num_row_blocks=None) == ((2, 1, True),)
    assert _launches(384, start_row_block=1, num_row_blocks=0) == ()
    with pytest.raises(ValueError, match="non-negative"):
        _launches(256, start_row_block=-1)
    with pytest.raises(ValueError, match="alignment"):
        _launches(205, start_row_block=1, num_row_blocks=None)
    with pytest.raises(ValueError, match="full block_m"):
        _launches(256, start_row_block=1, num_row_blocks=2)


@pytest.mark.parametrize("operation", ["query", "key", "value"])
@pytest.mark.parametrize("invalid", ["size", "rank", "dtype", "device", "strides"])
def test_projection_rejects_invalid_bias_before_backend_selection(operation, invalid):
    if invalid == "device":
        with FakeTensorMode():
            operands = _operands(device="cpu")
            bias = torch.empty(384, device="meta", dtype=torch.float32)
            with pytest.raises(ValueError, match=r"bias|device|contiguous"):
                _call_impl(operation, operands, bias=bias)
        return
    operands = _operands(device="cpu")
    bias = torch.empty(384, device="cpu", dtype=torch.float32)
    if invalid == "size":
        bias = torch.empty(383, device="cpu")
    elif invalid == "rank":
        bias = torch.empty((1, 384), device="cpu")
    elif invalid == "dtype":
        bias = bias.to(torch.int8)
    elif invalid == "strides":
        bias = torch.empty_strided((384,), (2,), device="cpu")
    with pytest.raises(ValueError, match=r"bias|device|contiguous"):
        _call(operation, operands, bias=bias)


def _linear_operations():
    # Deliberately exposes no target, execution plan, or vendor kernel utilities.
    def prepare(input, group_size, input_scale=None, *, out=None):  # noqa: A002
        prepared = linear_reference.prepare_input(input, group_size, input_scale=input_scale)
        if out is None:
            return prepared
        for destination, source in zip(out, prepared, strict=True):
            destination.copy_(source)
        return out

    def project(qdata, scale, weight, weight_scale, bias, dtype, *, out):
        result = linear_reference.linear_prepared(qdata, scale, weight, weight_scale, dtype, bias)
        out.copy_(result)
        return out

    return SimpleNamespace(
        prepare_input=Mock(side_effect=prepare),
        linear_prepared=Mock(side_effect=project),
    )


def _int8_weight(rows, width, offset=0):
    return (
        ((torch.arange(rows * width).reshape(rows, width) + offset) % 7 - 3).to(torch.int8),
        torch.full((rows, 1), 0.03),
        torch.linspace(-0.1, 0.1, rows),
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_sparse_output_uses_operations_and_preserves_output_views(monkeypatch, dtype):
    forbid_device_probes(monkeypatch, "sparse output projection probed hardware")
    backend = _linear_operations()
    sequence = 65
    value = torch.linspace(-1, 1, 2 * sequence * 128).reshape(2, sequence, 128).to(dtype)
    weight, scale, bias = _int8_weight(7, 128)
    width = validation.projection_output.validate_output_projection(
        weight,
        scale,
        bias,
        16,
        input_features=128,
        device=value.device,
        output_dtype=dtype,
        name="fused sparse Piper output",
    )
    project, prepared = validation.projection_output.prepare_chunk_projector(
        sequence,
        64,
        weight,
        scale,
        bias,
        16,
        backend=backend,
    )
    assert width == 7
    backing = torch.full((2, sequence, 9), -999, dtype=dtype)
    output = backing[..., 1:-1]
    chunk = torch.empty(2, 64, 1, 128, dtype=dtype)
    for start, rows in ((0, 64), (64, 1)):
        chunk[:, :rows, 0].copy_(value[:, start : start + rows])
        project(chunk, output, start, rows)
    expected = linear_reference.linear(value, weight, scale, 16, bias)
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    assert torch.all(backing[..., 0] == -999)
    assert torch.all(backing[..., -1] == -999)
    assert backend.prepare_input.call_count == backend.linear_prepared.call_count == 4
    for call in backend.prepare_input.call_args_list:
        assert call.kwargs["out"][0].data_ptr() == prepared[0].data_ptr()
        assert call.kwargs["out"][1].data_ptr() == prepared[1].data_ptr()


def test_sparse_gate_uses_selected_projection_operation(monkeypatch):
    forbid_device_probes(monkeypatch, "sparse gate projection probed hardware")
    backend = _linear_operations()
    value = torch.linspace(-1, 1, 2 * 5 * 16).reshape(2, 5, 16).to(torch.bfloat16)
    qdata, scale = linear_reference.prepare_input(value, 16)
    weight, weight_scale, bias = _int8_weight(128, 16)
    assert validation.validate_optional_gate_projection(
        qdata,
        scale,
        weight,
        weight_scale,
        bias,
        batch=2,
        sequence_length=5,
        output_features=128,
        device=qdata.device,
    )
    gate = dispatch._GateProjection(qdata, scale, weight, weight_scale, bias, backend)
    output = torch.full((2, 3, 1, 128), -999, dtype=torch.bfloat16)
    gate.project(output, 2, 2)
    expected = linear_reference.linear_prepared(
        qdata[:, 2:4], scale[:, 2:4], weight, weight_scale, torch.bfloat16, bias
    )
    torch.testing.assert_close(output[:, :2, 0], expected, rtol=0, atol=0)
    assert torch.all(output[:, 2] == -999)
    assert backend.prepare_input.call_count == 0
    assert backend.linear_prepared.call_count == 2


def test_dense_mode_validation_and_empty_summary_allocations(monkeypatch):
    mock_cuda_target(monkeypatch, (12, 0))
    with FakeTensorMode():
        operands = _operands(sequence=17, heads=4, head_dim=64, input_features=128, device="cuda:0")
        q_key, q_scale, q_center, q_cs, q_sum, q_aux = ops._project_key_op_fake(
            *operands, 1e-5, 0, head_dim=64, emit_summaries=False
        )
        assert q_key.shape == (2, 4, 64, 64)
        assert q_scale.shape == (2, 4, 64)
        assert q_center.shape == (2, 4, 1, 2, 64)
        assert q_cs.shape == (2, 4, 1, 2)
        assert q_sum.shape == (0,)
        assert q_aux.shape == (0,)

        v_out = ops._project_value_op_fake(*operands[:4], None, 64)
        assert v_out[0].shape == (2, 4, 1, 64, 64)

        # Cross-attention (S_q=23, S_k=17) with sliding window validates cleanly in dense mode.
        q_ops = _operands(sequence=23, heads=4, head_dim=64, input_features=128, device="cuda:0")
        w_o = torch.empty((256, 256), device="cuda:0", dtype=torch.int8)
        w_os = torch.empty((256, 1), device="cuda:0", dtype=torch.float32)
        out = ops._projected_query_attention_output_op_fake(
            *q_ops,
            1e-5,
            64**-0.5,
            q_key,
            q_scale,
            q_center,
            q_cs,
            None,
            None,
            *v_out,
            contracts.DENSE_RATIO_PROFILE,
            0,
            17,
            0,
            w_o,
            w_os,
            None,
            64,
            output_dtype=torch.bfloat16,
            is_dense=True,
            window_left=8,
            window_right=4,
        )
        assert out.shape == (2, 23, 256)
        assert out.dtype is torch.bfloat16

        # Causal dense mode rejects S_q != S_k.
        with pytest.raises(ValueError, match="equal query and key sequence lengths"):
            ops._projected_query_attention_output_op_fake(
                *q_ops,
                1e-5,
                64**-0.5,
                q_key,
                q_scale,
                q_center,
                q_cs,
                None,
                None,
                *v_out,
                contracts.DENSE_RATIO_PROFILE,
                0,
                17,
                0,
                w_o,
                w_os,
                None,
                64,
                output_dtype=torch.bfloat16,
                is_dense=True,
                is_causal=True,
            )

        # Dense mode rejects sparse-only flags and sparse mode rejects causal/window flags.
        with pytest.raises(ValueError, match="sparse_key_blocks == 0"):
            ops._projected_query_attention_output_op_fake(
                *operands,
                1e-5,
                64**-0.5,
                q_key,
                q_scale,
                q_center,
                q_cs,
                None,
                None,
                *v_out,
                contracts.DENSE_RATIO_PROFILE,
                1,
                17,
                0,
                w_o,
                w_os,
                None,
                64,
                output_dtype=torch.bfloat16,
                is_dense=True,
            )

        with pytest.raises(ValueError, match="does not support causal or sliding-window masks"):
            ops._projected_query_attention_output_op_fake(
                *operands,
                1e-5,
                64**-0.5,
                q_key,
                q_scale,
                q_center,
                q_cs,
                q_sum,
                q_aux,
                *v_out,
                _DEFAULT_PROFILE,
                1,
                17,
                0,
                w_o,
                w_os,
                None,
                64,
                output_dtype=torch.bfloat16,
                is_dense=False,
                is_causal=True,
            )


def test_reference_projections_support_dense_no_summary_mode():
    torch.manual_seed(29)
    batch, seq, heads, head_dim, width = 1, 17, 2, 64, 64
    x = torch.randint(-64, 64, (batch, seq, width), dtype=torch.int8)
    xs = torch.rand((batch, seq), dtype=torch.float32) * 0.01 + 0.001
    w = torch.randint(-64, 64, (heads * head_dim, width), dtype=torch.int8)
    ws = torch.rand((heads * head_dim, 1), dtype=torch.float32) * 0.01 + 0.001
    norm = torch.rand((head_dim,), dtype=torch.bfloat16) + 0.5
    angles = torch.rand((seq, 48), dtype=torch.float32)
    cos, sin = angles.cos(), angles.sin()

    q_out = reference.reference_project_query(
        x,
        xs,
        w,
        ws,
        norm,
        cos,
        sin,
        head_dim=head_dim,
        norm_epsilon=1e-5,
        softmax_scale=head_dim**-0.5,
        routing_mode=0,
        emit_summaries=False,
    )
    assert q_out[0].shape == (batch, heads, 64, head_dim)
    assert q_out[1].shape == (batch, heads, 64)
    assert q_out[2].shape == (0,)

    k_out = reference.reference_project_key(
        x,
        xs,
        w,
        ws,
        norm,
        cos,
        sin,
        head_dim=head_dim,
        norm_epsilon=1e-5,
        routing_mode=0,
        emit_summaries=False,
    )
    assert k_out[0].shape == (batch, heads, 64, head_dim)
    assert k_out[1].shape == (batch, heads, 64)
    assert k_out[4].shape == (0,)
    assert k_out[5].shape == (0,)
