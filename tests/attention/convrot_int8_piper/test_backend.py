"""Sparse fusion owns tensor contracts; selected operations own execution."""

import pickle
import sys
from dataclasses import replace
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
from piper_kernels._tuning import TileConfig, TraitTable
from piper_kernels.attention import SparsePiperConfig
from piper_kernels.attention._projected.convrot.int8_piper import (
    contracts,
    dispatch,
    ops,
    reference,
    validation,
)
from piper_kernels.attention._projected.convrot.int8_piper._amd import backend as amd_backend
from piper_kernels.attention._projected.convrot.int8_piper._amd import tuning as amd_tuning
from piper_kernels.attention._projected.convrot.int8_piper._nvidia import backend as nvidia_backend
from piper_kernels.attention._projected.convrot.int8_piper._nvidia import tuning as nvidia_tuning
from piper_kernels.ops._linear.convrot.int8 import dispatch as linear_dispatch
from piper_kernels.ops._linear.convrot.int8 import reference as linear_reference

_ = ops
_MINMAX, _MEAN = 0, 1
_DEFAULT_PROFILE = SparsePiperConfig((0.5, 0.75, 1.0))._ratio_profile


def _mock_target(
    monkeypatch, backend: str, arch: tuple[int, int] | str | None, *, platform: str = "linux"
) -> None:
    monkeypatch.setattr(sys, "platform", platform)
    if backend == "cuda":
        assert isinstance(arch, tuple)
        mock_cuda_target(monkeypatch, arch)
    elif backend == "hip":
        assert isinstance(arch, str)
        mock_rocm_target(monkeypatch, arch)


def _operands(sequence=193, heads=3, head_dim=128, input_features=272, device="cuda:1"):
    rot = head_dim * 3 // 4
    return (
        torch.empty((2, sequence, input_features), device=device, dtype=torch.int8),
        torch.empty((2, sequence), device=device),
        torch.empty((heads * head_dim, input_features), device=device, dtype=torch.int8),
        torch.empty((heads * head_dim, 1), device=device),
        torch.empty(head_dim, device=device, dtype=torch.bfloat16),
        torch.empty((sequence, rot), device=device),
        torch.empty((sequence, rot), device=device),
    )


def _call(operation, operands, routing=_MINMAX, *, bias=None, use_dispatch: bool = False):
    d = operands[4].shape[0]
    if operation == "query":
        extra = {"chunk_start": 64, "chunk_rows": 129} if use_dispatch else {"head_dim": d}
        return dispatch.launch_query_projection_range(
            *operands, 1e-6, d**-0.5, routing, *([] if use_dispatch else [None]), bias=bias, **extra
        )
    if operation == "key":
        if use_dispatch:
            return dispatch.launch_key_projection(*operands, 1e-6, routing, bias=bias)
        return torch.ops.piper_kernels.convrot_int8_piper_project_key.default(
            *operands[:4],
            ops.KeyProjectionConfig(norm_epsilon=1e-6, routing_mode=routing, head_dim=d),
            norm_weight=operands[4],
            cos=operands[5],
            sin=operands[6],
            bias=bias,
        )
    fn = (
        dispatch.launch_value_projection
        if use_dispatch
        else torch.ops.piper_kernels.convrot_int8_piper_project_value.default
    )
    return fn(*operands[:4], None, head_dim=d, bias=bias)


def _linear_operations():
    # Deliberately exposes no target, execution plan, or vendor kernel utilities.
    def prepare(input, group_size, input_scale=None, *, out=None):  # noqa: A002
        prepared = linear_reference.prepare_input(input, group_size, input_scale=input_scale)
        if out is None:
            return prepared
        for dst, src in zip(out, prepared, strict=True):
            dst.copy_(src)
        return out

    def project(qdata, scale, weight, weight_scale, bias, dtype, *, out):
        out.copy_(linear_reference.linear_prepared(qdata, scale, weight, weight_scale, dtype, bias))
        return out

    return SimpleNamespace(
        prepare_input=Mock(side_effect=prepare), linear_prepared=Mock(side_effect=project)
    )


def _int8_weight(rows, width, offset=0):
    return (
        ((torch.arange(rows * width).reshape(rows, width) + offset) % 7 - 3).to(torch.int8),
        torch.full((rows, 1), 0.03),
        torch.linspace(-0.1, 0.1, rows),
    )


# ---------------------------------------------------------------------------
# Backend Selection, Dispatch, Allocation Guards, and Window / Bias Validation
# ---------------------------------------------------------------------------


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
        assert (
            dispatch.supports_projection_target(
                AcceleratorTarget.from_device(operand.device), head_dim=head_dim
            )
            is supported
        )
        assert (
            dispatch.select_projection_backend(operand, head_dim=head_dim) is not None
        ) is supported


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
@pytest.mark.parametrize("routing", [_MINMAX, _MEAN])
def test_projection_facades_forward_shared_buffers_without_execution_plans(
    monkeypatch, operation, routing
):
    forbid_device_probes(monkeypatch, "direct target probe")
    if operation == "query":
        execute = Mock()
        with FakeTensorMode():
            operands = _operands()
            result = dispatch.launch_query_projection_range(
                *operands,
                1e-6,
                128**-0.5,
                routing,
                chunk_start=64,
                chunk_rows=129,
                backend=SimpleNamespace(project_query=execute),
            )
        execute.assert_called_once()
        assert not execute.call_args.kwargs
        call_ops = execute.call_args.args[0]
        assert isinstance(call_ops, contracts.SparseQueryOperands)
        assert call_ops.input_qdata is operands[0]
        assert all(left is right for left, right in zip(result, call_ops.out, strict=True))
        assert (call_ops.bias, call_ops.chunk_start, call_ops.chunk_rows) == (None, 64, 129)
        assert [t.dtype for t in result] == [torch.int8, torch.float32, torch.float32]
        assert [t.shape for t in result] == [(2, 3, 192, 128), (2, 3, 192), (2, 3, 3, 128)]
        return

    with FakeTensorMode(), forbid_triton_driver("fake op must not launch Triton"):
        result = _call(operation, _operands(), routing=routing)
    i8, f32, bf16 = torch.int8, torch.float32, torch.bfloat16
    expected_meta = {
        "key": (
            [i8, f32, i8, f32, f32, f32],
            [
                (2, 3, 256, 128),
                (2, 3, 256),
                (2, 3, 4, 2, 128),
                (2, 3, 4, 2),
                (2, 3, 4, 128),
                (2, 3, 0 if routing == _MEAN else 4, 128),
            ],
        ),
        "value": ([i8, f32, bf16], [(2, 3, 4, 128, 64), (2, 3, 256), (2, 3, 4, 128)]),
    }
    assert ([t.dtype for t in result], [t.shape for t in result]) == expected_meta[operation]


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
    opts = {"norm_epsilon": 1e-6, "softmax_scale": 128**-0.5, "routing_mode": _MINMAX}
    with pytest.raises(ValueError, match=error):
        dispatch.launch_query_projection_range(
            *_operands(sequence=rows, device="cpu"), **(opts | overrides)
        )


_OUTPUT_TARGET_CASES = [
    *(
        (p, AcceleratorTarget(be, arch), True)
        for p in ("linux", "win32")
        for be, arch in (
            ("cuda", "sm80"),
            ("cuda", "sm86"),
            ("cuda", "sm89"),
            ("cuda", "sm120"),
            ("cuda", "sm121"),
            ("hip", "gfx1200"),
            ("hip", "gfx1201"),
        )
    ),
    *(
        (p, AcceleratorTarget(*tgt), False)
        for p, tgt in (
            ("linux", ("hip", "gfx1100")),
            ("linux", ("cuda", "sm90")),
            ("win32", ("cuda", "sm90")),
            ("linux", ("cpu",)),
            ("win32", ("hip", "gfx1100")),
            ("win32", ("cpu",)),
            ("darwin", ("hip", "gfx1200")),
            ("darwin", ("hip", "gfx1201")),
        )
    ),
]


@pytest.mark.parametrize(("platform", "target", "supported"), _OUTPUT_TARGET_CASES)
def test_output_backend_selection_matches_linear_support(monkeypatch, platform, target, supported):
    monkeypatch.setattr(sys, "platform", platform)
    forbid_device_probes(monkeypatch, "explicit target probed hardware")
    operand = torch.empty(1)
    assert dispatch.supports_output_target(target) is supported
    selected = dispatch.select_output_backend(operand, target=target)
    if supported:
        expected = linear_dispatch.select_linear_backend(operand, target=target)
        assert expected is not None
        assert selected is expected
    else:
        assert selected is None


@pytest.mark.parametrize("missing", ["output", "projection"])
def test_output_fusion_rejects_before_attention_preparation_or_allocation(monkeypatch, missing):
    if missing == "output":
        mock_cuda_target(monkeypatch, (12, 0))
        caps = iter([(12, 0), (9, 0)])
        monkeypatch.setattr(
            torch.cuda, "get_device_capability", lambda _dev=None: next(caps, (9, 0))
        )
        dev, msg = "cuda:0", "sparse output fusion is unavailable"
    else:
        mock_cuda_target(monkeypatch, (9, 0))
        dev, msg = "cuda:1", "sparse projections are unavailable"

    with FakeTensorMode():
        operands = _operands(device=dev)
        key = torch.empty((2, 3, 256, 128), device=dev, dtype=torch.int8)
        key_scale = torch.empty((2, 3, 256), device=dev, dtype=torch.float32)
        key_center = torch.empty((2, 3, 4, 2, 128), device=dev, dtype=torch.int8)
        key_center_scale = torch.empty((2, 3, 4, 2), device=dev, dtype=torch.float32)
        value = torch.empty((2, 3, 4, 128, 64), device=dev, dtype=torch.int8)
        value_scale = torch.empty((2, 3, 256), device=dev, dtype=torch.float32)
        value_mean = torch.empty((2, 3, 4, 128), device=dev, dtype=torch.bfloat16)
        key_summary = torch.empty((2, 3, 4, 128), device=dev, dtype=torch.float32)
        key_aux = torch.empty((2, 3, 4, 128), device=dev, dtype=torch.float32)
        w_q = torch.empty((384, 3 * 128), device=dev, dtype=torch.int8)
        w_s = torch.empty((384, 1), device=dev, dtype=torch.float32)
        allocate = Mock(side_effect=AssertionError("allocated unsupported workspace"))
        monkeypatch.setattr(torch, "empty", allocate)
        with (
            forbid_triton_driver("prepared unsupported attention"),
            pytest.raises(ValueError, match=msg),
        ):
            ops.projected_query_attention_output_op._init_fn(
                *operands[:4],
                key,
                key_scale,
                key_center,
                key_center_scale,
                value,
                value_scale,
                value_mean,
                w_q,
                w_s,
                ops.AttentionOutputConfig(
                    softmax_scale=128**-0.5,
                    group_size=64,
                    query_norm_epsilon=1e-6,
                    routing_mode=_MINMAX,
                ),
                _DEFAULT_PROFILE,
                193,
                3,
                128,
                query_norm_weight=operands[4],
                cos=operands[5],
                sin=operands[6],
                key_summary=key_summary,
                key_aux=key_aux,
            )
    allocate.assert_not_called()


@pytest.mark.parametrize(
    ("chunk_start", "chunk_rows"), [(-64, 64), (1, 64), (True, 64), (0, 0), (0, True), (128, 66)]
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
                _MINMAX,
                chunk_start=chunk_start,
                chunk_rows=chunk_rows,
                head_dim=128,
            )
    allocate.assert_not_called()


@pytest.mark.parametrize("operation", ["query", "key", "value"])
@pytest.mark.parametrize("invalid", ["size", "rank", "dtype", "device", "strides"])
def test_projection_rejects_invalid_bias_before_backend_selection(operation, invalid):
    if invalid == "device":
        with FakeTensorMode():
            bias = torch.empty(384, device="meta", dtype=torch.float32)
            with pytest.raises(ValueError, match=r"bias|device|contiguous"):
                _call(operation, _operands(device="cpu"), bias=bias, use_dispatch=True)
        return
    bad = {
        "size": torch.empty(383),
        "rank": torch.empty((1, 384)),
        "dtype": torch.empty(384, dtype=torch.int8),
        "strides": torch.empty_strided((384,), (2,)),
    }
    with pytest.raises(ValueError, match=r"bias|device|contiguous"):
        _call(operation, _operands(device="cpu"), bias=bad[invalid])


# ---------------------------------------------------------------------------
# Vendor Planning, Tuning Policy, Row-Block Launches, and CPU Reference Contracts
# ---------------------------------------------------------------------------


def test_workspace_query_chunk_rows_and_cpu_overlap_rejection() -> None:
    """Verify explicit overlap_streams controls 2-slot vs 1-slot sizing and rejects CPU."""
    shape = (1, 16384, 32, 128)
    one_slot = dispatch.select_workspace_query_chunk_rows(
        shape, alignment=64, overlap_streams=False, workspace_bytes=16 * 1024 * 1024
    )
    two_slot = dispatch.select_workspace_query_chunk_rows(
        shape, alignment=64, overlap_streams=True, workspace_bytes=16 * 1024 * 1024
    )
    assert two_slot < one_slot
    assert one_slot % 64 == 0
    assert two_slot % 64 == 0

    with pytest.raises(ValueError, match="stream overlap requires a CUDA or HIP device"):
        dispatch.run_chunked_attention_output(
            (1, 128, 4, 64),
            torch.device("cpu"),
            256,
            64,
            lambda *_a: None,
            lambda *_a: None,
            (),
            overlap_streams=True,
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
            operation, head_dim, 272, 3, 0 if operation == "value" else head_dim * 3 // 4, False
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
    assert plan.packed_value_layout is is_amd
    assert backend.overlap_streams is (not is_amd)

    rows = 129 if operation == "query" else 193
    grid_heads = (3 + plan.heads_per_program - 1) // plan.heads_per_program
    assert plan.iter_row_block_launches(2, rows, 272, 3) == (
        ((rows // plan.block_m, grid_heads, 2), 0, True, False),
        ((1, grid_heads, 2), rows // plan.block_m, False, False),
    )


def test_amd_policy_and_gluon_eligibility_contracts():
    rdna4 = AcceleratorTarget("hip", "gfx1201")
    arch = amd_tuning.ARCH_TUNINGS["gfx1201"]
    backend = amd_backend.make_backend(arch)

    def _plan(op, head_dim, width, heads, rotary=0, aligned=True):
        return backend.plan_projection(
            rdna4, contracts.SparseProjectionInputs(op, head_dim, width, heads, rotary, aligned)
        )

    for args, expected_gluon in (
        (("query", 64, 192, 2, 48, True), True),
        (("key", 128, 256, 1, 96, True), True),
        (("value", 64, 64, 2, 0, True), True),
        (("query", 64, 192, 3, 0, True), False),
        (("query", 64, 272, 4, 0, True), False),
        (("key", 64, 32, 2, 0, True), False),
        (("query", 64, 256, 4, 16, True), False),
        (("key", 128, 256, 3, 48, True), False),
        (("query", 128, 256, 4, 0, False), False),
    ):
        assert _plan(*args).uses_gluon is expected_gluon
    with pytest.raises(ValueError, match="Unsupported AMD sparse projection head_dim"):
        _plan("query", 32, 256, 4)

    q_p = _plan("query", 64, 256, 4, 48)
    assert (q_p.kernel, q_p.block_m, q_p.heads_per_program, q_p.num_warps) == ("gluon", 128, 2, 8)
    d128_p = _plan("key", 128, 256, 3, 96)
    assert (d128_p.kernel, d128_p.block_m, d128_p.heads_per_program, d128_p.waves_per_eu) == (
        "gluon",
        128,
        1,
        amd_tuning.gluon_waves_per_eu("key"),
    )

    def _i8(*shape):
        return torch.empty(shape, device="cuda:0", dtype=torch.int8)

    with FakeTensorMode():
        q_in, w64e, w64o, w128 = _i8(1, 256, 256), _i8(256, 256), _i8(192, 256), _i8(384, 256)
        triton_bm = arch.key.select(head_dim=64).block_m
        assert triton_bm != 128
        # Signed 32-bit FP32 byte-offset check: 8_388_608 * 64 * 4 exceeds 2**31 bytes.
        q_fits, q_large, w_small = _i8(1, 4_000_000, 64), _i8(1, 8_388_608, 64), _i8(256, 64)
        for q_t, w_t, op, d, rot, exp_bm in (
            (q_in, w64e, "key", 64, 48, 128),
            (q_in[:, ::2], w64e, "key", 64, 48, triton_bm),
            (q_in, w64e[:, ::2], "key", 64, 48, triton_bm),
            (q_fits, w_small, "key", 64, 64, 128),
            (q_large, w_small, "key", 64, 64, triton_bm),
            (q_in, w128, "value", 128, 0, 128),
            (q_in, w64o, "key", 64, 0, triton_bm),
        ):
            aligned = amd_backend.check_operands_aligned(
                q_t,
                w_t,
                storage_sequence_length=((q_t.shape[1] + 63) // 64) * 64,
                rotary_dim=rot,
                head_dim=d,
            )
            assert (
                backend.plan_projection(
                    rdna4,
                    contracts.SparseProjectionInputs(
                        operation=op,
                        head_dim=d,
                        input_features=q_t.shape[2],
                        heads=w_t.shape[0] // d,
                        rotary_dim=rot,
                        operands_aligned=aligned,
                    ),
                ).block_m
                == exp_bm
            )


def test_vendor_tuning_rejects_illegal_configs_and_selects_sm89_async_copy():
    base_nv = nvidia_tuning.ARCH_TUNINGS["sm120"]
    bad_nv_table = TraitTable(
        traits=("head_dim",),
        entries={
            (64,): TileConfig(64, 256, 128, 4, 3, 0),
            (128,): base_nv.query.select(head_dim=128),
        },
    )
    with pytest.raises(ValueError, match="1 or 2 heads per program"):
        nvidia_tuning.validate_tuning(replace(base_nv, query=bad_nv_table), arch="sm89")
    smem_nv_table = TraitTable(
        traits=("head_dim",),
        entries={
            (64,): base_nv.value.select(head_dim=64),
            (128,): TileConfig(128, 256, 128, 8, 4, 0),
        },
    )
    with pytest.raises(ValueError, match="SMEM"):
        nvidia_tuning.validate_tuning(replace(base_nv, value=smem_nv_table), arch="sm89")
    assert (
        nvidia_backend.BACKEND.plan_projection(
            AcceleratorTarget("cuda", "sm89"),
            contracts.SparseProjectionInputs("query", 128, 256, 4, 96, True),
        ).kernel
        == "gluon_async_copy"
    )
    assert (
        nvidia_backend.BACKEND.plan_projection(
            AcceleratorTarget("cuda", "sm120"),
            contracts.SparseProjectionInputs("query", 128, 256, 4, 96, True),
        ).kernel
        == "gluon_tma"
    )

    base_amd = amd_tuning.ARCH_TUNINGS["gfx1201"]
    bad_amd_table = TraitTable(
        traits=("head_dim",),
        entries={
            (64,): base_amd.key.select(head_dim=64),
            (128,): TileConfig(64, 64, 64, 8, 2, 0),
        },
    )
    with pytest.raises(ValueError, match="caps block_n"):
        amd_tuning.validate_tuning(replace(base_amd, key=bad_amd_table), arch="gfx1201")
    bad_stage_table = TraitTable(
        traits=("head_dim",),
        entries={
            (64,): base_amd.value.select(head_dim=64),
            (128,): TileConfig(128, 128, 64, 8, 1, 8),
        },
    )
    with pytest.raises(ValueError, match="num_stages"):
        amd_tuning.validate_tuning(replace(base_amd, value=bad_stage_table), arch="gfx1201")


@pytest.mark.parametrize("operation", ["query", "key"])
def test_qk_validation_rejects_inconsistent_optional_norm_and_rope(operation):
    base = _operands(sequence=64, head_dim=128, device="cpu")
    input_q, input_s, weight_q, weight_s, norm_w, cos, sin = base
    cases = [
        (
            (input_q, input_s, weight_q, weight_s, norm_w, cos, sin),
            None,
            128,
            "RMSNorm weight requires norm_epsilon",
        ),
        (
            (input_q, input_s, weight_q, weight_s, None, cos, None),
            1e-5,
            128,
            "cos and sin must both be provided or both None",
        ),
        (
            (input_q, input_s, weight_q, weight_s, None, None, sin),
            1e-5,
            128,
            "cos and sin must both be provided or both None",
        ),
        (
            (input_q, input_s, weight_q, weight_s, None, None, None),
            None,
            None,
            "without norm_weight requires an explicit head_dim",
        ),
    ]
    fn = (
        dispatch.launch_query_projection_range
        if operation == "query"
        else dispatch.launch_key_projection
    )
    tail = (128**-0.5, _MINMAX) if operation == "query" else (_MINMAX,)
    for qk_args, eps, hd, msg in cases:
        with pytest.raises(ValueError, match=msg):
            fn(*qk_args, eps, *tail, head_dim=hd)


@pytest.mark.parametrize(
    ("seq", "d", "routing", "emit_summaries"),
    [
        (65, 64, _MINMAX, True),
        (65, 64, _MEAN, True),
        (65, 128, _MINMAX, True),
        (65, 128, _MEAN, True),
        (17, 64, _MINMAX, False),
    ],
)
def test_reference_projections_run_on_cpu_with_expected_shapes(seq, d, routing, emit_summaries):
    torch.manual_seed(17 if emit_summaries else 29)
    x = torch.randint(-64, 64, (1, seq, 64), dtype=torch.int8)
    xs = torch.rand((1, seq), dtype=torch.float32) * 0.01 + 0.001
    w = torch.randint(-64, 64, (2 * d, 64), dtype=torch.int8)
    ws = torch.rand((2 * d, 1), dtype=torch.float32) * 0.01 + 0.001
    norm = torch.rand((d,), dtype=torch.bfloat16) + 0.5
    ang = torch.rand((seq, d * 3 // 4), dtype=torch.float32)
    qk = (x, xs, w, ws, norm, ang.cos(), ang.sin())
    bias = torch.randn((2 * d,), dtype=torch.bfloat16) if emit_summaries else None
    tiles = (seq + 63) // 64
    pad = tiles * 64
    kw = {
        "head_dim": d,
        "norm_epsilon": 1e-5,
        "routing_mode": routing,
        "bias": bias,
        "emit_summaries": emit_summaries,
    }

    q_out = reference.reference_project_query(*qk, softmax_scale=d**-0.5, **kw)
    assert [t.shape for t in q_out] == [
        (1, 2, pad, d),
        (1, 2, pad),
        (1, 2, tiles, d) if emit_summaries else (0,),
    ]
    assert all(torch.isfinite(t.float()).all() for t in q_out if t.numel() > 0)

    k_out = reference.reference_project_key(*qk, **kw)
    assert (k_out[0].shape, k_out[1].shape) == ((1, 2, pad, d), (1, 2, pad))
    if emit_summaries:
        assert k_out[5].shape == (1, 2, 0 if routing == _MEAN else tiles, d)
        assert all(torch.isfinite(t.float()).all() for t in k_out if t.numel() > 0)
        for packed_amd in (False, True):
            v_out = reference.reference_project_value(
                x, xs, w, ws, head_dim=d, bias=bias, packed_amd=packed_amd
            )
            assert [t.shape for t in v_out] == [(1, 2, tiles, d, 64), (1, 2, pad), (1, 2, tiles, d)]
            assert all(torch.isfinite(t.float()).all() for t in v_out)
    else:
        assert (k_out[4].shape, k_out[5].shape) == ((0,), (0,))


def test_resolve_row_block_launches_covers_full_tail_and_partial_ranges():
    plan = contracts.SparseProjectionPlan("triton", 128, 64, 1, 4, 2)

    def _launches(rows, *, start_row_block=0, num_row_blocks=None):
        return tuple(
            (grid[0], offset, aligned_rows)
            for grid, offset, aligned_rows, _ in plan.iter_row_block_launches(
                1, rows, 128, 1, start_row_block=start_row_block, num_row_blocks=num_row_blocks
            )
        )

    assert _launches(0) == ()
    assert _launches(256) == ((2, 0, True),)
    assert _launches(205) == ((1, 0, True), (1, 1, False))
    assert _launches(384, start_row_block=1) == ((2, 1, True),)
    assert _launches(384, start_row_block=1, num_row_blocks=0) == ()
    for kw, msg in (
        ({"rows": 256, "start_row_block": -1}, "non-negative"),
        ({"rows": 205, "start_row_block": 1}, "alignment"),
        ({"rows": 256, "start_row_block": 1, "num_row_blocks": 2}, "full block_m"),
    ):
        with pytest.raises(ValueError, match=msg):
            _launches(**kw)


# ---------------------------------------------------------------------------
# Output / Gate Operations Plumbing and Dense Mode Fake Validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_sparse_output_uses_operations_and_preserves_output_views(monkeypatch, dtype):
    forbid_device_probes(monkeypatch, "sparse output projection probed hardware")
    backend, seq = _linear_operations(), 65
    value = torch.linspace(-1, 1, 2 * seq * 128).reshape(2, seq, 128).to(dtype)
    weight, scale, bias = _int8_weight(7, 128)
    assert (
        validation.validate_output_projection(
            weight,
            scale,
            bias,
            16,
            input_features=128,
            device=value.device,
            output_dtype=dtype,
            name="fused sparse Piper output",
        )
        == 7
    )
    project, prepared = dispatch.prepare_chunk_projector(
        seq, 64, weight, scale, bias, 16, backend=backend
    )
    backing = torch.full((2, seq, 9), -999, dtype=dtype)
    output, chunk = backing[..., 1:-1], torch.zeros(2, 64, 1, 128, dtype=dtype)
    for start, rows in ((0, 64), (64, 1)):
        chunk[:, :rows, 0].copy_(value[:, start : start + rows])
        project(chunk, output, start, rows)
    torch.testing.assert_close(
        output, linear_reference.linear(value, weight, scale, 16, bias), rtol=0, atol=0
    )
    assert torch.all(backing[..., 0] == -999)
    assert torch.all(backing[..., -1] == -999)
    assert backend.prepare_input.call_count == backend.linear_prepared.call_count == 4
    for call in backend.prepare_input.call_args_list:
        assert [t.data_ptr() for t in call.kwargs["out"]] == [t.data_ptr() for t in prepared[:2]]


def test_sparse_gate_uses_selected_projection_operation(monkeypatch):
    forbid_device_probes(monkeypatch, "sparse gate projection probed hardware")
    backend = _linear_operations()
    qdata, scale = linear_reference.prepare_input(
        torch.linspace(-1, 1, 160).reshape(2, 5, 16).to(torch.bfloat16), 16
    )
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
    output = torch.full((2, 3, 1, 128), -999, dtype=torch.bfloat16)
    dispatch._GateProjection(qdata, scale, weight, weight_scale, bias, backend).project(
        output, 2, 2
    )
    expected = linear_reference.linear_prepared(
        qdata[:, 2:4], scale[:, 2:4], weight, weight_scale, torch.bfloat16, bias
    )
    torch.testing.assert_close(output[:, :2, 0], expected, rtol=0, atol=0)
    assert torch.all(output[:, 2] == -999)
    assert (backend.prepare_input.call_count, backend.linear_prepared.call_count) == (0, 2)


def test_dense_mode_validation_and_empty_summary_allocations(monkeypatch):
    mock_cuda_target(monkeypatch, (12, 0))
    with FakeTensorMode():
        operands = _operands(sequence=17, heads=4, head_dim=64, input_features=128, device="cuda:0")
        q_key, q_scale, q_center, q_cs, q_sum, q_aux = ops._project_key_op_fake(
            *operands[:4],
            ops.KeyProjectionConfig(
                norm_epsilon=1e-5, routing_mode=0, head_dim=64, emit_summaries=False
            ),
            norm_weight=operands[4],
            cos=operands[5],
            sin=operands[6],
        )
        assert [t.shape for t in (q_key, q_scale, q_center, q_cs, q_sum, q_aux)] == [
            (2, 4, 64, 64),
            (2, 4, 64),
            (2, 4, 1, 2, 64),
            (2, 4, 1, 2),
            (0,),
            (0,),
        ]
        v_out = ops._project_value_op_fake(*operands[:4], None, 64)
        assert v_out[0].shape == (2, 4, 1, 64, 64)

        q_ops = _operands(sequence=23, heads=4, head_dim=64, input_features=128, device="cuda:0")
        w_o = torch.empty((256, 256), device="cuda:0", dtype=torch.int8)
        w_os = torch.empty((256, 1), device="cuda:0", dtype=torch.float32)

        def _fake_out(
            cur_ops,
            *,
            summaries=(None, None),
            profile=contracts.DENSE_RATIO_PROFILE,
            sparse_blocks=0,
            **cfg_kw,
        ):
            return ops._projected_query_attention_output_op_fake(
                *cur_ops[:4],
                q_key,
                q_scale,
                q_center,
                q_cs,
                *v_out,
                w_o,
                w_os,
                ops.AttentionOutputConfig(
                    softmax_scale=64**-0.5,
                    group_size=64,
                    query_norm_epsilon=1e-5,
                    routing_mode=0,
                    output_dtype=torch.bfloat16,
                    **cfg_kw,
                ),
                profile,
                17,
                sparse_blocks,
                query_norm_weight=cur_ops[4],
                cos=cur_ops[5],
                sin=cur_ops[6],
                key_summary=summaries[0],
                key_aux=summaries[1],
            )

        out = _fake_out(q_ops, is_dense=True, window_left=8, window_right=4)
        assert (out.shape, out.dtype) == ((2, 23, 256), torch.bfloat16)

        with pytest.raises(ValueError, match="head_slice_index=0"):
            _fake_out(q_ops, is_dense=True, head_slice_index=1, num_head_slices=2)
        with pytest.raises(ValueError, match="python_indexing=False"):
            _fake_out(q_ops, is_dense=True, python_indexing=True)

        # Optional norm and optional RoPE propagate cleanly through fake key/output kernels.
        k_none = ops._project_key_op_fake(
            *operands[:4],
            ops.KeyProjectionConfig(
                norm_epsilon=None, routing_mode=0, head_dim=64, emit_summaries=False
            ),
        )
        assert k_none[0].shape == (2, 4, 64, 64)
        for bad_cfg, bad_kw, msg in (
            (
                ops.KeyProjectionConfig(
                    norm_epsilon=None, routing_mode=0, head_dim=64, emit_summaries=False
                ),
                {"norm_weight": operands[4]},
                "RMSNorm weight requires norm_epsilon",
            ),
            (
                ops.KeyProjectionConfig(
                    norm_epsilon=None, routing_mode=0, head_dim=64, emit_summaries=False
                ),
                {"cos": operands[5]},
                "cos and sin must both be provided or both None",
            ),
            (
                ops.KeyProjectionConfig(
                    norm_epsilon=None, routing_mode=99, head_dim=64, emit_summaries=True
                ),
                {},
                "routing mode",
            ),
            (
                ops.KeyProjectionConfig(
                    norm_epsilon=None, routing_mode=0, head_dim=64, emit_summaries=False
                ),
                {"block_lengths": torch.empty(1, device="cuda:0", dtype=torch.int32)},
                "dense K projection does not accept block_lengths",
            ),
        ):
            with pytest.raises(ValueError, match=msg):
                ops._project_key_op_fake(*operands[:4], bad_cfg, **bad_kw)
        out_none = ops._projected_query_attention_output_op_fake(
            *q_ops[:4],
            *k_none[:4],
            *v_out,
            w_o,
            w_os,
            ops.AttentionOutputConfig(
                softmax_scale=64**-0.5,
                group_size=64,
                query_norm_epsilon=None,
                output_dtype=torch.bfloat16,
                is_dense=True,
            ),
            contracts.DENSE_RATIO_PROFILE,
            17,
        )
        assert (out_none.shape, out_none.dtype) == ((2, 23, 256), torch.bfloat16)

        sparse_kw = {
            "summaries": (q_sum, q_aux),
            "profile": _DEFAULT_PROFILE,
            "sparse_blocks": 1,
            "is_dense": False,
            "is_causal": True,
        }
        for cur_ops, kw, msg in (
            (q_ops, {"is_dense": True, "is_causal": True}, "equal query and key sequence lengths"),
            (operands, {"sparse_blocks": 1, "is_dense": True}, "sparse_key_blocks == 0"),
            (operands, sparse_kw, "does not support causal or sliding-window masks"),
        ):
            with pytest.raises(ValueError, match=msg):
                _fake_out(cur_ops, **kw)


def test_opaque_config_fake_validation_rejects_invalid_types_and_modes(monkeypatch) -> None:
    """Fake ops reject wrong PyObject types, non-bool/non-int config fields, and invalid routing."""
    mock_cuda_target(monkeypatch, (12, 0))
    with FakeTensorMode():
        dense_ops = _operands(
            sequence=17, heads=4, head_dim=64, input_features=128, device="cuda:0"
        )
        sparse_ops = _operands(
            sequence=64, heads=4, head_dim=64, input_features=128, device="cuda:0"
        )
        k_dense = ops._project_key_op_fake(
            *dense_ops[:4],
            ops.KeyProjectionConfig(head_dim=64, emit_summaries=False),
        )
        v_dense = ops._project_value_op_fake(*dense_ops[:4], None, 64)
        k_sparse = ops._project_key_op_fake(
            *sparse_ops[:4],
            ops.KeyProjectionConfig(norm_epsilon=1e-5, routing_mode=0, head_dim=64),
            norm_weight=sparse_ops[4],
            cos=sparse_ops[5],
            sin=sparse_ops[6],
        )
        v_sparse = ops._project_value_op_fake(*sparse_ops[:4], head_dim=64)
        w_o = torch.empty((256, 256), device="cuda:0", dtype=torch.int8)
        w_os = torch.empty((256, 1), device="cuda:0", dtype=torch.float32)
        valid_cfg = ops.AttentionOutputConfig(softmax_scale=64**-0.5, group_size=64, is_dense=True)
        dense_base_args = (*dense_ops[:4], *k_dense[:4], *v_dense, w_o, w_os)

        for cfg_arg, exc, msg in (
            (_DEFAULT_PROFILE, TypeError, "KeyProjectionConfig"),
            (
                ops.KeyProjectionConfig(head_dim=64, emit_summaries="no"),
                TypeError,
                "emit_summaries",
            ),  # type: ignore[arg-type]
        ):
            with pytest.raises(exc, match=msg):
                ops._project_key_op_fake(*dense_ops[:4], cfg_arg)  # type: ignore[arg-type]

        for cfg_arg, profile_arg, exc, msg in (
            (_DEFAULT_PROFILE, contracts.DENSE_RATIO_PROFILE, TypeError, "AttentionOutputConfig"),
            (valid_cfg, valid_cfg, TypeError, "_SparsePiperRatioProfile"),
            (
                replace(valid_cfg, python_indexing=0),
                contracts.DENSE_RATIO_PROFILE,
                TypeError,
                "python_indexing",
            ),  # type: ignore[arg-type]
            (
                replace(valid_cfg, head_slice_index=False),
                contracts.DENSE_RATIO_PROFILE,
                TypeError,
                "head_slice_index",
            ),  # type: ignore[arg-type]
            (
                replace(valid_cfg, window_left=False),
                contracts.DENSE_RATIO_PROFILE,
                TypeError,
                "window bounds",
            ),  # type: ignore[arg-type]
        ):
            with pytest.raises(exc, match=msg):
                ops._projected_query_attention_output_op_fake(
                    *dense_base_args,
                    cfg_arg,
                    profile_arg,
                    17,  # type: ignore[arg-type]
                )

        res_base = torch.empty((2, 17, 256), device="cuda:0", dtype=torch.bfloat16)
        res_gate = torch.empty((1, 256), device="cuda:0", dtype=torch.bfloat16)
        res_idx = torch.empty((34,), device="cuda:0", dtype=torch.int64)
        for bad_cfg, exc, msg in (
            (replace(valid_cfg, output_dtype=torch.float16), ValueError, r"config\.output_dtype"),
            (replace(valid_cfg, python_indexing="yes"), TypeError, "python_indexing"),  # type: ignore[arg-type]
            (
                replace(valid_cfg, head_slice_index=0.5, num_head_slices=2),
                TypeError,
                "head_slice_index",
            ),  # type: ignore[arg-type]
        ):
            with pytest.raises(exc, match=msg):
                ops._projected_query_attention_residual_add_op_fake(
                    res_base,
                    res_gate,
                    res_idx,
                    *dense_base_args,
                    bad_cfg,
                    contracts.DENSE_RATIO_PROFILE,
                    17,
                )

        with pytest.raises(ValueError, match="routing"):
            ops._projected_query_attention_output_op_fake(
                *sparse_ops[:4],
                *k_sparse[:4],
                *v_sparse,
                w_o,
                w_os,
                ops.AttentionOutputConfig(
                    softmax_scale=64**-0.5,
                    group_size=64,
                    query_norm_epsilon=1e-5,
                    routing_mode=99,
                    output_dtype=torch.bfloat16,
                ),
                _DEFAULT_PROFILE,
                64,
                1,
                query_norm_weight=sparse_ops[4],
                cos=sparse_ops[5],
                sin=sparse_ops[6],
                key_summary=k_sparse[4],
                key_aux=k_sparse[5],
            )


def test_opaque_projection_configs_round_trip_fx_repr() -> None:
    """Constant custom-class FX reprs reconstruct identical configs, including non-finite floats."""
    configs = (
        ops.KeyProjectionConfig(),
        ops.KeyProjectionConfig(
            norm_epsilon=1e-5, routing_mode=_MEAN, head_dim=64, emit_summaries=False
        ),
        ops.KeyProjectionConfig(norm_epsilon=float("inf"), head_dim=128),
        ops.AttentionOutputConfig(softmax_scale=128**-0.5, group_size=64),
        ops.AttentionOutputConfig(
            softmax_scale=64**-0.5,
            group_size=128,
            query_norm_epsilon=1e-6,
            routing_mode=_MEAN,
            coarse_scale=0.125,
            output_dtype=torch.float16,
            is_dense=True,
            is_causal=True,
            window_left=8,
            window_right=4,
            python_indexing=True,
            head_slice_index=1,
            num_head_slices=2,
        ),
        ops.AttentionOutputConfig(
            softmax_scale=float("-inf"), group_size=64, coarse_scale=float("nan")
        ),
    )
    for cfg in configs:
        expr, env = cfg.__fx_repr__()
        assert all(isinstance(v, type) for v in env.values())
        assert pickle.loads(pickle.dumps(env)) == env
        rebuilt = eval(expr, {"__builtins__": {"float": float}, "torch": torch}, env)
        if isinstance(cfg, ops.AttentionOutputConfig) and cfg.coarse_scale != cfg.coarse_scale:
            assert rebuilt.softmax_scale == cfg.softmax_scale
            assert rebuilt.coarse_scale != rebuilt.coarse_scale
        else:
            assert rebuilt == cfg
            assert hash(rebuilt) == hash(cfg)
