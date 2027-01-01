"""NVIDIA projects D128 heads with Gluon kernels and other shapes with the Triton launchers."""

from unittest.mock import Mock

import pytest
import torch
from _accelerators import (
    exact_sm120_available,
    forbid_triton_driver,
    sm8x_available,
)
from _triton_inspection import capture_triton_launch_metadata, capture_triton_launches
from torch._subclasses.fake_tensor import FakeTensorMode

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._projected.convrot.int8_piper import (
    contracts,
    dispatch,
    ops,
)
from piper_kernels.attention._projected.convrot.int8_piper._nvidia import (
    backend as nv_backend,
)
from piper_kernels.attention._projected.convrot.int8_piper.reference import (
    reconstruct_key_center,
)

_ = ops

_MEAN_ROUTING = 1
_MINMAX_ROUTING = 0
_CUDA_ARCHS = [(8, 0), (8, 6), (8, 9), (12, 0)]
_NVIDIA_SPARSE_PROJECTION = sm8x_available() or exact_sm120_available()


def _padded_sequence_length(rows: int) -> int:
    return ((rows + 63) // 64) * 64


def _operands(
    device, *, batch=2, sequence=193, heads=3, input_features=256, head_dim=128, rotary_dim=96
):
    input_shape, weight_shape = (
        (batch, sequence, input_features),
        (heads * head_dim, input_features),
    )
    if rotary_dim > 0:
        angles = torch.rand((sequence, rotary_dim), device=device).mul_(2 * torch.pi)
        cos, sin = angles.cos(), angles.sin()
    else:
        cos, sin = None, None
    return (
        torch.randint(-127, 128, input_shape, device=device, dtype=torch.int8),
        torch.rand((batch, sequence), device=device).mul_(0.01).add_(0.001),
        torch.randint(-127, 128, weight_shape, device=device, dtype=torch.int8),
        torch.rand((heads * head_dim, 1), device=device).mul_(0.01).add_(0.001),
        torch.rand(head_dim, device=device).add_(0.5).bfloat16(),
        cos,
        sin,
    )


def _outputs(
    operation,
    device,
    *,
    storage,
    batch=2,
    heads=3,
    head_dim=128,
    mean_routing=False,
    emit_summaries=True,
):
    """Allocate sentinel-filled outputs, so unwritten elements compare equal."""

    def filled(shape, dtype=torch.float32):
        if dtype is torch.int8:
            fill = 99
        elif dtype is torch.bfloat16:
            fill = -7.0
        else:
            fill = -7.0
        return torch.full(shape, fill, device=device, dtype=dtype)

    storage_tiles = storage // 64
    if operation == "query":
        summary_shape = (batch, heads, storage_tiles, head_dim) if emit_summaries else (0,)
        return (
            filled((batch, heads, storage, head_dim), torch.int8),
            filled((batch, heads, storage)),
            filled(summary_shape),
        )
    if operation == "key":
        summary_shape = (batch, heads, storage_tiles, head_dim) if emit_summaries else (0,)
        aux_shape = (
            (batch, heads, 0 if mean_routing else storage_tiles, head_dim)
            if emit_summaries
            else (0,)
        )
        return (
            filled((batch, heads, storage, head_dim), torch.int8),
            filled((batch, heads, storage)),
            filled((batch, heads, storage_tiles, 2, head_dim), torch.int8),
            filled((batch, heads, storage_tiles, 2)),
            filled(summary_shape),
            filled(aux_shape),
        )
    return (
        filled((batch, heads, storage_tiles, head_dim, 64), torch.int8),
        filled((batch, heads, storage)),
        filled((batch, heads, storage_tiles, head_dim), torch.bfloat16),
    )


def _gluon_plan(kernel: str) -> contracts.SparseProjectionPlan:
    return contracts.SparseProjectionPlan(
        kernel=kernel,
        block_m=128,
        block_k=64,
        heads_per_program=1,
        num_warps=4,
        num_stages=3,
        group_m=0,
        round_rsqrt_to_nearest=True,
        lds_only_fences=False,
        waves_per_eu=None,
    )


def _default_plan(
    input_qdata,
    weight_qdata,
    *,
    operation,
    head_dim,
    rotary_dim=0,
    target=None,
):
    return nv_backend.BACKEND.plan_projection(
        AcceleratorTarget.from_device(input_qdata.device) if target is None else target,
        contracts.SparseProjectionInputs(
            operation=operation,
            head_dim=head_dim,
            input_features=input_qdata.shape[2],
            heads=weight_qdata.shape[0] // head_dim,
            rotary_dim=rotary_dim,
            operands_aligned=nv_backend.check_operands_aligned(input_qdata, weight_qdata),
        ),
    )


def _launch(  # noqa: PLR0913
    launcher,
    operation,
    operands,
    out,
    *,
    routing_mode=_MINMAX_ROUTING,
    block_lengths=None,
    bias=None,
    window=(64, 129),
    plan=None,
    row_blocks=(0, None),
    emit_summaries=True,
    norm_epsilon=1e-5,
):
    start_row_block, num_row_blocks = row_blocks
    input_qdata, input_scale, weight_qdata, weight_scale, *_ = operands
    if operation == "query":
        op_operands = contracts.SparseQueryOperands(
            input_qdata=input_qdata,
            input_scale=input_scale,
            weight_qdata=weight_qdata,
            weight_scale=weight_scale,
            norm_weight=operands[4],
            cos=operands[5],
            sin=operands[6],
            norm_epsilon=norm_epsilon,
            softmax_scale=out[0].shape[3] ** -0.5,
            routing_mode=routing_mode,
            block_lengths=block_lengths,
            chunk_start=window[0],
            chunk_rows=window[1],
            out=out,
            bias=bias,
            emit_summaries=emit_summaries,
        )
        launcher.project_query(op_operands, plan=plan)
    elif operation == "key":
        op_operands = contracts.SparseKeyOperands(
            input_qdata=input_qdata,
            input_scale=input_scale,
            weight_qdata=weight_qdata,
            weight_scale=weight_scale,
            norm_weight=operands[4],
            cos=operands[5],
            sin=operands[6],
            norm_epsilon=norm_epsilon,
            routing_mode=routing_mode,
            block_lengths=block_lengths,
            out=out,
            bias=bias,
            start_row_block=start_row_block,
            num_row_blocks=num_row_blocks,
            emit_summaries=emit_summaries,
        )
        launcher.project_key(op_operands, plan=plan)
    else:
        op_operands = contracts.SparseValueOperands(
            input_qdata=input_qdata,
            input_scale=input_scale,
            weight_qdata=weight_qdata,
            weight_scale=weight_scale,
            block_lengths=block_lengths,
            out=out,
            bias=bias,
            start_row_block=start_row_block,
            num_row_blocks=num_row_blocks,
        )
        launcher.project_value(op_operands, plan=plan)


@pytest.mark.parametrize(
    ("head_dim", "input_features", "rotary_dim", "supported"),
    [
        (128, 256, 0, True),
        (128, 256, 96, True),
        (128, 320, 32, True),
        (128, 256, 128, True),
        # Feature-bit RoPE needs rotary widths in multiples of 32.
        (128, 256, 48, False),
        # cp.async copies whole K64 slices.
        (128, 272, 96, False),
        (64, 256, 32, False),
    ],
)
@pytest.mark.parametrize("operation", ["query", "key", "value"])
@pytest.mark.parametrize("capability", _CUDA_ARCHS, ids=["sm80", "sm86", "sm89", "sm120"])
def test_every_target_uses_gluon_only_for_supported_projections(
    capability, operation, head_dim, input_features, rotary_dim, supported
):
    arch_name = f"sm{capability[0]}{capability[1]}"
    plan = nv_backend.BACKEND.plan_projection(
        AcceleratorTarget("cuda", arch_name),
        contracts.SparseProjectionInputs(
            operation=operation,
            head_dim=head_dim,
            input_features=input_features,
            heads=3,
            rotary_dim=0 if operation == "value" else rotary_dim,
            operands_aligned=True,
        ),
    )
    # V has no RoPE, so only its head and input widths matter.
    gluon_eligible = supported or (
        operation == "value" and head_dim == 128 and input_features % 64 == 0
    )
    expected_kernel = (
        ("gluon_tma" if AcceleratorTarget("cuda", arch_name).supports_tma else "gluon_async_copy")
        if gluon_eligible
        else "triton"
    )
    assert plan.kernel == expected_kernel


@pytest.mark.gpu
@pytest.mark.skipif(not _NVIDIA_SPARSE_PROJECTION, reason="requires NVIDIA SM8x or exact SM120")
@pytest.mark.parametrize("operation", ["query", "key", "value"])
@pytest.mark.parametrize("with_block_lengths", [False, True])
def test_public_sparse_ops_dispatch_gluon_and_tail_launches_on_hardware(
    operation, with_block_lengths
):
    operands = _operands("cuda", batch=2, sequence=448, input_features=256, rotary_dim=96)
    block_lengths = (
        torch.full((448 // 64,), 48, device="cuda", dtype=torch.int32)
        if with_block_lengths
        else None
    )

    def run_op(op_inputs, lengths):
        if operation == "query":
            return dispatch.launch_query_projection_range(
                *op_inputs, 1e-5, 128**-0.5, _MINMAX_ROUTING, lengths, head_dim=128
            )
        if operation == "key":
            return torch.ops.piper_kernels.convrot_int8_piper_project_key.default(
                *op_inputs[:4],
                ops.KeyProjectionConfig(
                    norm_epsilon=1e-5, routing_mode=_MINMAX_ROUTING, head_dim=128
                ),
                norm_weight=op_inputs[4],
                cos=op_inputs[5],
                sin=op_inputs[6],
                block_lengths=lengths,
            )
        return torch.ops.piper_kernels.convrot_int8_piper_project_value.default(
            *op_inputs[:4], lengths, head_dim=128
        )

    def trace(ops, lengths):
        run_op(ops, lengths)
        torch.cuda.synchronize()
        with capture_triton_launches() as names:
            run_op(ops, lengths)
            torch.cuda.synchronize()
        return names

    plan = _default_plan(
        operands[0],
        operands[2],
        operation=operation,
        head_dim=128,
        rotary_dim=0 if operation == "value" else 96,
    )
    aligned_launches = trace(operands, block_lengths)
    if plan.uses_gluon:
        assert aligned_launches.count(f"int8_piper_project_{operation}_nvidia_kernel") == 2
        assert f"int8_piper_project_{operation}_kernel" not in aligned_launches
    else:
        assert f"int8_piper_project_{operation}_nvidia_kernel" not in aligned_launches
        assert f"int8_piper_project_{operation}_kernel" in aligned_launches

    unaligned_sequence = 256 if with_block_lengths else 193
    unaligned_lengths = (
        torch.full((unaligned_sequence // 64,), 48, device="cuda", dtype=torch.int32)
        if with_block_lengths
        else None
    )
    unaligned = _operands(
        "cuda", batch=2, sequence=unaligned_sequence, input_features=272, rotary_dim=96
    )
    triton_launches = trace(unaligned, unaligned_lengths)
    assert f"int8_piper_project_{operation}_nvidia_kernel" not in triton_launches
    assert f"int8_piper_project_{operation}_kernel" in triton_launches


@pytest.mark.parametrize("operation", ["query", "key", "value"])
def test_sm120_tma_skips_empty_batches_without_device_or_driver_access(monkeypatch, operation):
    guard = Mock(side_effect=AssertionError("entered device context for empty batch"))
    monkeypatch.setattr(torch.cuda, "device", guard)
    tma_plan = _gluon_plan("gluon_tma")
    with (
        FakeTensorMode(),
        forbid_triton_driver("accessed Triton driver for empty batch"),
    ):
        empty_operands = _operands("cuda:1", batch=0, sequence=128)
        empty_out = _outputs(operation, "cuda:1", storage=128, batch=0)
        _launch(
            nv_backend.BACKEND, operation, empty_operands, empty_out, window=(0, 128), plan=tma_plan
        )
    guard.assert_not_called()


def _assert_matches(actual, expected, operation):
    codes = (actual[0].to(torch.int16) - expected[0].to(torch.int16)).abs()
    if operation == "key":
        expected_scale = expected[1][..., None]
        non_trivial_tiles = expected_scale > 1e-6
        assert int(codes.masked_fill(~non_trivial_tiles, 0).max()) <= 1
        assert float(((codes > 0) & non_trivial_tiles).float().mean()) < 1e-4
        dequant_actual = actual[0].float() * actual[1][..., None]
        dequant_expected = expected[0].float() * expected_scale
        assert torch.all(
            (dequant_actual - dequant_expected).abs()
            <= torch.clamp(expected_scale * 1.05, min=1e-5)
        )
        torch.testing.assert_close(actual[1], expected[1], rtol=1e-5, atol=1e-8)
        actual_center = reconstruct_key_center(actual[2], actual[3])
        expected_center = reconstruct_key_center(expected[2], expected[3])
        scale = float(expected_center.abs().max()) if expected_center.numel() else 1.0
        torch.testing.assert_close(actual_center, expected_center, rtol=1e-4, atol=1e-4 * scale)
        tail = zip(actual[4:], expected[4:], strict=True)
    else:
        assert int(codes.max()) <= 1
        assert float((codes > 0).float().mean()) < 1e-4
        torch.testing.assert_close(actual[1], expected[1], rtol=1e-5, atol=1e-8)
        tail = zip(actual[2:], expected[2:], strict=True)
    for left, right in tail:
        left_fp32, right_fp32 = left.float(), right.float()
        # Q summaries add a block's maximum and minimum, and V means are BF16.
        scale = float(right_fp32[torch.isfinite(right_fp32)].abs().max()) if right.numel() else 1.0
        rtol = 1.6e-2 if right.dtype is torch.bfloat16 else 1e-5
        torch.testing.assert_close(
            left_fp32, right_fp32, rtol=rtol, atol=1e-6 * scale, equal_nan=True
        )


@pytest.mark.gpu
@pytest.mark.skipif(not _NVIDIA_SPARSE_PROJECTION, reason="requires NVIDIA SM8x or exact SM120")
@pytest.mark.parametrize("operation", ["query", "key", "value"])
@pytest.mark.parametrize(
    "case",
    [
        # Five K64 slices do not fill whole three-stage rounds; the Q window starts mid-sequence.
        {"batch": 2, "sequence": 1000, "input_features": 320, "window": (64, 700)},
        # The last 128-row tile ends 64 rows past the padded storage.
        {"batch": 1, "sequence": 8256, "rotary_dim": 64, "routing": "mean", "window": (0, 8256)},
        # The Q tail tile reaches 64 rows past the sequence, whose block lengths it must not read.
        {
            "batch": 2,
            "sequence": 1024,
            "rotary_dim": 128,
            "block_lengths": True,
            "bias": True,
            "affine": False,
            "window": (64, 960),
        },
        {
            "batch": 1,
            "sequence": 200,
            "rotary_dim": 32,
            "window": (0, 77),
        },
        {
            "batch": 2,
            "sequence": 193,
            "rotary_dim": 0,
            "norm": False,
            "bias": True,
            "window": (64, 129),
        },
        {
            "batch": 1,
            "sequence": 256,
            "rotary_dim": 0,
            "norm": True,
            "affine": False,
            "routing": "mean",
            "block_lengths": True,
            "window": (0, 256),
        },
        {
            "batch": 2,
            "sequence": 193,
            "rotary_dim": 96,
            "norm": False,
            "bias": True,
            "window": (64, 129),
        },
    ],
)
def test_gluon_projections_match_the_triton_launchers(operation, case):
    torch.manual_seed(1109)
    batch, sequence = case["batch"], case["sequence"]
    apply_norm = case.get("norm", True)
    operands = _operands(
        "cuda",
        batch=batch,
        sequence=sequence,
        input_features=case.get("input_features", 256),
        rotary_dim=case.get("rotary_dim", 96),
    )
    if not apply_norm or not case.get("affine", True):
        operands = (*operands[:4], None, *operands[5:])
    mean_routing = case.get("routing") == "mean"
    options = {
        "routing_mode": _MEAN_ROUTING if mean_routing else _MINMAX_ROUTING,
        "block_lengths": (
            torch.randint(1, 65, (sequence // 64,), device="cuda", dtype=torch.int32)
            if case.get("block_lengths")
            else None
        ),
        "bias": torch.randn(3 * 128, device="cuda").bfloat16() if case.get("bias") else None,
        "window": case["window"],
        "norm_epsilon": 1e-5 if apply_norm else None,
    }
    allocation = {
        "storage": _padded_sequence_length(case["window"][1] if operation == "query" else sequence),
        "batch": batch,
        "mean_routing": mean_routing,
    }
    expected = _outputs(operation, "cuda", **allocation)
    actual = _outputs(operation, "cuda", **allocation)

    triton_probe = _operands("cuda", batch=1, sequence=64, input_features=272, rotary_dim=96)
    triton_plan = _default_plan(
        triton_probe[0],
        triton_probe[2],
        operation=operation,
        head_dim=128,
        rotary_dim=0 if operation == "value" else case.get("rotary_dim", 96),
    )
    assert triton_plan.kernel == "triton"
    _launch(
        nv_backend.BACKEND,
        operation,
        operands,
        expected,
        plan=triton_plan,
        **options,
    )
    gluon_plan = _gluon_plan("gluon_tma" if exact_sm120_available() else "gluon_async_copy")
    _launch(nv_backend.BACKEND, operation, operands, actual, plan=gluon_plan, **options)

    _assert_matches(actual, expected, operation)


def _align_int8(tensor: torch.Tensor, offset: int = 0) -> torch.Tensor:
    storage = torch.empty(tensor.numel() + offset + 16, device=tensor.device, dtype=torch.int8)
    base = (-storage.data_ptr()) % 16
    return storage[base + offset : base + offset + tensor.numel()].view_as(tensor)


@pytest.mark.parametrize("capability", [(8, 9), (12, 0)], ids=["sm89", "sm120"])
@pytest.mark.parametrize("operand_index", [0, 2], ids=["input", "weight"])
@pytest.mark.parametrize("offset", [0, 1, 8, 16])
def test_execution_plan_checks_both_operand_pointer_alignments(capability, operand_index, offset):
    target = AcceleratorTarget("cuda", f"sm{capability[0]}{capability[1]}")
    operands = list(_operands("cpu", batch=1, heads=1))
    operands[0] = _align_int8(operands[0], offset if operand_index == 0 else 0)
    operands[2] = _align_int8(operands[2], offset if operand_index == 2 else 0)
    plan = _default_plan(
        operands[0],
        operands[2],
        operation="query",
        head_dim=128,
        rotary_dim=96,
        target=target,
    )
    if capability == (8, 9):
        assert _default_plan(
            operands[0],
            operands[2],
            operation="key",
            head_dim=128,
            rotary_dim=96,
            target=target,
        ).block_m == (128 if offset % 16 == 0 else 64)
    gluon_kernel = "gluon_tma" if capability == (12, 0) else "gluon_async_copy"
    assert plan.kernel == (gluon_kernel if offset % 16 == 0 else "triton")


@pytest.mark.parametrize("capability", [(8, 9), (12, 0)], ids=["sm89", "sm120"])
@pytest.mark.parametrize("operand_index", [0, 2], ids=["input", "weight"])
def test_execution_plan_requires_contiguous_operands(capability, operand_index):
    target = AcceleratorTarget("cuda", f"sm{capability[0]}{capability[1]}")
    operands = list(_operands("cpu", batch=1, sequence=192, heads=2))
    operands[0] = _align_int8(operands[0])
    operands[2] = _align_int8(operands[2])
    operands[0] = operands[0][:, ::2, :] if operand_index == 0 else operands[0]
    operands[2] = operands[2][::2, :] if operand_index == 2 else operands[2]
    assert not operands[operand_index].is_contiguous()
    plan = _default_plan(
        operands[0],
        operands[2],
        operation="query",
        head_dim=128,
        rotary_dim=96,
        target=target,
    )
    if capability == (8, 9):
        assert (
            _default_plan(
                operands[0],
                operands[2],
                operation="key",
                head_dim=128,
                rotary_dim=96,
                target=target,
            ).block_m
            == 64
        )
    assert plan.kernel == "triton"


@pytest.mark.gpu
@pytest.mark.skipif(
    not _NVIDIA_SPARSE_PROJECTION,
    reason="requires NVIDIA SM8x or exact SM120",
)
@pytest.mark.parametrize("operation", ["query", "key", "value"])
@pytest.mark.parametrize("operand_index", [0, 2], ids=["input", "weight"])
@pytest.mark.parametrize("offset", [1, 8])
def test_unaligned_projections_use_the_triton_fallback(operation, operand_index, offset):
    torch.manual_seed(1109)
    operands = list(_operands("cuda", batch=1, sequence=193, heads=1))
    original = operands[operand_index]
    storage = torch.empty(original.numel() + offset, device="cuda", dtype=torch.int8)
    operands[operand_index] = storage[offset:].view_as(original).copy_(original)
    assert operands[operand_index].is_contiguous()
    expected = _outputs(operation, "cuda", storage=256, batch=1, heads=1)
    actual = _outputs(operation, "cuda", storage=256, batch=1, heads=1)
    plan = _default_plan(
        operands[0],
        operands[2],
        operation=operation,
        head_dim=128,
        rotary_dim=0 if operation == "value" else 96,
    )
    assert plan.kernel == "triton"
    _launch(
        nv_backend.BACKEND,
        operation,
        operands,
        expected,
        plan=plan,
        window=(0, 193),
    )
    with capture_triton_launches() as launched:
        _launch(nv_backend.BACKEND, operation, operands, actual, window=(0, 193))
        torch.cuda.synchronize()
    assert f"int8_piper_project_{operation}_nvidia_kernel" not in launched
    assert f"int8_piper_project_{operation}_kernel" in launched
    for left, right in zip(actual, expected, strict=True):
        torch.testing.assert_close(left, right, rtol=0, atol=0)


@pytest.mark.gpu
@pytest.mark.skipif(
    not _NVIDIA_SPARSE_PROJECTION,
    reason="requires NVIDIA SM8x or exact SM120",
)
@pytest.mark.parametrize("routing_mode", [_MEAN_ROUTING, _MINMAX_ROUTING])
@pytest.mark.parametrize("rows", [31, 32, 33, 64, 77, 128])
@pytest.mark.parametrize("lengths", [(64, 64, 64), (64, 17, 51)])
def test_gluon_query_window_intersects_block_lengths(routing_mode, rows, lengths):
    torch.manual_seed(1109)
    operands = _operands("cuda", batch=1, sequence=192, heads=1)
    start, storage = 64, _padded_sequence_length(rows)
    actual = _outputs("query", "cuda", storage=storage, batch=1, heads=1)
    expected = _outputs("query", "cuda", storage=storage, batch=1, heads=1)
    effective_lengths = list(lengths)
    if rows % 64:
        final_block = (start + rows) // 64
        effective_lengths[final_block] = min(effective_lengths[final_block], rows % 64)
    for out, window_rows, valid_prefixes in (
        (actual, rows, lengths),
        (expected, storage, effective_lengths),
    ):
        _launch(
            nv_backend.BACKEND,
            "query",
            operands,
            out,
            routing_mode=routing_mode,
            block_lengths=torch.tensor(valid_prefixes, device="cuda", dtype=torch.int32),
            window=(start, window_rows),
        )
    for left, right in zip(actual, expected, strict=True):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    assert torch.count_nonzero(actual[0][:, :, rows:]) == 0
    assert torch.count_nonzero(actual[1][:, :, rows:]) == 0


@pytest.mark.gpu
@pytest.mark.skipif(not exact_sm120_available(), reason="requires exact NVIDIA SM120")
@pytest.mark.parametrize("operation", ["query", "key", "value"])
@pytest.mark.parametrize("input_features", [64, 128, 192, 256, 320, 4096, 5376])
@pytest.mark.parametrize("mean_routing", [False, True])
def test_sm120_tma_projections_match_async_copy(operation, input_features, mean_routing):
    torch.manual_seed(1901 + input_features)
    batch, sequence, heads = 2, 193, 3
    operands = _operands(
        "cuda", batch=batch, sequence=sequence, heads=heads, input_features=input_features
    )
    if mean_routing:
        operands = (*operands[:4], None, *operands[5:])
    lengths = torch.tensor([55, 64, 31, 1], device="cuda", dtype=torch.int32)
    bias = torch.randn(heads * 128, device="cuda").bfloat16() if mean_routing else None
    window = (64, 129)
    storage = _padded_sequence_length(window[1] if operation == "query" else sequence)
    plan = _gluon_plan("gluon_tma")
    kernel_name = f"int8_piper_project_{operation}_nvidia_kernel"
    outputs = []
    launched_by_plan = []
    for execution_plan in (plan, _gluon_plan("gluon_async_copy")):
        out = _outputs(
            operation, "cuda", storage=storage, batch=batch, heads=heads, mean_routing=mean_routing
        )
        with capture_triton_launch_metadata() as records:
            _launch(
                nv_backend.BACKEND,
                operation,
                operands,
                out,
                block_lengths=lengths,
                bias=bias,
                window=window,
                routing_mode=_MEAN_ROUTING if mean_routing else _MINMAX_ROUTING,
                plan=execution_plan,
            )
            torch.cuda.synchronize()
        launched_by_plan.append(
            {info["function"] for info in records if info.get("name") == kernel_name}
        )
        outputs.append(out)
    assert launched_by_plan[0]
    assert launched_by_plan[1]
    assert launched_by_plan[0].isdisjoint(launched_by_plan[1])
    for actual, expected in zip(*outputs, strict=True):
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.gpu
@pytest.mark.skipif(not exact_sm120_available(), reason="requires exact NVIDIA SM120")
@pytest.mark.parametrize("operation", ["query", "key", "value"])
def test_sm120_tma_graph_capture_and_replay(operation):
    torch.manual_seed(2026)
    batch, sequence, heads = 2, 193, 3
    operands = _operands("cuda", batch=batch, sequence=sequence, heads=heads, input_features=256)
    storage = _padded_sequence_length(sequence)
    plan = _gluon_plan("gluon_tma")
    actual = _outputs(operation, "cuda", storage=storage, batch=batch, heads=heads)
    expected = _outputs(operation, "cuda", storage=storage, batch=batch, heads=heads)
    _launch(nv_backend.BACKEND, operation, operands, actual, window=(0, sequence), plan=plan)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _launch(nv_backend.BACKEND, operation, operands, actual, window=(0, sequence), plan=plan)
    operands[0].random_(-127, 128)
    for tensor in actual:
        tensor.zero_()
    graph.replay()
    _launch(nv_backend.BACKEND, operation, operands, expected, window=(0, sequence), plan=plan)
    for left, right in zip(actual, expected, strict=True):
        assert torch.equal(left.view(torch.uint8), right.view(torch.uint8))


@pytest.mark.gpu
@pytest.mark.skipif(not _NVIDIA_SPARSE_PROJECTION, reason="requires NVIDIA SM8x or exact SM120")
@pytest.mark.parametrize("operation", ["key", "value"])
@pytest.mark.parametrize("kernel", ["gluon_tma", "gluon_async_copy"])
@pytest.mark.parametrize("with_block_lengths", [False, True])
def test_gluon_partial_row_block_launches_match_full_and_preserve_guards(
    operation, kernel, with_block_lengths
):
    if kernel == "gluon_tma" and not exact_sm120_available():
        pytest.skip("requires exact NVIDIA SM120")
    torch.manual_seed(2027)
    batch, sequence, heads = 2, 512, 3
    operands = _operands("cuda", batch=batch, sequence=sequence, heads=heads, input_features=256)
    lengths = (
        torch.randint(1, 65, (sequence // 64,), device="cuda", dtype=torch.int32)
        if with_block_lengths
        else None
    )
    bias = torch.randn(heads * 128, device="cuda").bfloat16()
    execution_plan = _gluon_plan(kernel)
    assert (
        _default_plan(
            operands[0],
            operands[2],
            operation=operation,
            head_dim=128,
            rotary_dim=0 if operation == "value" else 96,
        ).block_m
        == 128
    )

    expected = _outputs(operation, "cuda", storage=sequence, batch=batch, heads=heads)
    partial = _outputs(operation, "cuda", storage=sequence, batch=batch, heads=heads)
    sentinels = tuple(tensor.clone() for tensor in partial)
    _launch(
        nv_backend.BACKEND,
        operation,
        operands,
        expected,
        block_lengths=lengths,
        bias=bias,
        plan=execution_plan,
    )
    # Launch only middle blocks [1, 3) (rows [128, 384)) and check guard blocks stay untouched.
    _launch(
        nv_backend.BACKEND,
        operation,
        operands,
        partial,
        block_lengths=lengths,
        bias=bias,
        plan=execution_plan,
        row_blocks=(1, 2),
    )
    for index, (actual_t, expected_t, sentinel_t) in enumerate(
        zip(partial, expected, sentinels, strict=True)
    ):
        token_indexed = (operation == "key" and index in (0, 1)) or (
            operation == "value" and index == 1
        )
        stride = 128 if token_indexed else 2
        lo, hi = stride, 3 * stride
        assert torch.equal(actual_t[:, :, lo:hi], expected_t[:, :, lo:hi])
        assert torch.equal(actual_t[:, :, :lo], sentinel_t[:, :, :lo])
        assert torch.equal(actual_t[:, :, hi:], sentinel_t[:, :, hi:])
    # Finish the remaining prefix and suffix blocks; the full buffer must match bit-for-bit.
    for start, count in ((0, 1), (3, 1)):
        _launch(
            nv_backend.BACKEND,
            operation,
            operands,
            partial,
            block_lengths=lengths,
            bias=bias,
            plan=execution_plan,
            row_blocks=(start, count),
        )
    for actual_t, expected_t in zip(partial, expected, strict=True):
        assert torch.equal(actual_t.view(torch.uint8), expected_t.view(torch.uint8))


@pytest.mark.gpu
@pytest.mark.skipif(not exact_sm120_available(), reason="requires exact NVIDIA SM120")
@pytest.mark.parametrize("operation", ["query", "key"])
@pytest.mark.parametrize("sequence", [1, 17, 63, 128, 193])
def test_sm120_tma_dense_no_summary_matches_async_copy(operation, sequence):
    torch.manual_seed(2028 + sequence)
    batch, heads = 2, 3
    operands = _operands("cuda", batch=batch, sequence=sequence, heads=heads, input_features=256)
    bias = torch.randn(heads * 128, device="cuda").bfloat16()
    storage = _padded_sequence_length(sequence)
    plan = _gluon_plan("gluon_tma")
    outputs = []
    for execution_plan in (plan, _gluon_plan("gluon_async_copy")):
        out = _outputs(
            operation, "cuda", storage=storage, batch=batch, heads=heads, emit_summaries=False
        )
        _launch(
            nv_backend.BACKEND,
            operation,
            operands,
            out,
            bias=bias,
            window=(0, sequence),
            plan=execution_plan,
            emit_summaries=False,
        )
        outputs.append(out)
    for actual, expected in zip(*outputs, strict=True):
        if actual.dtype is torch.int8:
            assert torch.equal(actual, expected)
        elif actual.numel():
            torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-8)
    if operation == "query":
        assert outputs[0][2].shape == (0,)
        assert torch.count_nonzero(outputs[0][1][:, :, sequence:]) == 0
    else:
        assert outputs[0][4].shape == (0,)
        assert outputs[0][5].shape == (0,)
