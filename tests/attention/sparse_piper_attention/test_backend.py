"""Sparse orchestration target selection, budget, rejection, and fake execution contracts."""

import sys
from dataclasses import replace
from functools import partial
from unittest.mock import Mock

import pytest
import torch
from _accelerators import (
    forbid_device_probes,
    forbid_triton_driver,
    mock_cuda_target,
    mock_rocm_target,
    sparse_piper_native_available,
)
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils._python_dispatch import TorchDispatchMode

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention import (
    SparsePiperConfig,
    sparse_piper_attention,
    sparse_piper_coarse_residual,
)
from piper_kernels.attention._kernels.sparse_piper.layout import ValueFormat
from piper_kernels.attention._sparse_piper import (
    _launch,
    _prepared,
    contracts,
    dispatch,
)
from piper_kernels.attention._sparse_piper._amd import backend as amd_backend
from piper_kernels.attention._sparse_piper._nvidia import backend as nv_backend


@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize(
    ("backend", "arch_or_cap", "kind"),
    [
        ("cuda", (12, 0), "tma"),
        ("cuda", (12, 1), "tma"),
        ("cuda", (8, 9), "async_copy"),
        ("cuda", (8, 6), "async_copy"),
        ("cuda", (8, 0), "async_copy"),
        ("hip", "gfx1200", "amd"),
        ("hip", "gfx1201", "amd"),
        ("cuda", (10, 0), None),
        ("cuda", (9, 0), None),
        ("hip", "gfx1100", None),
        ("hip", "gfx942", None),
        ("cpu", None, None),
    ],
)
def test_attention_selection_uses_operand_target(monkeypatch, head_dim, backend, arch_or_cap, kind):
    device = "cpu"
    if backend == "cuda":
        mock_cuda_target(monkeypatch, arch_or_cap)
        device = "cuda:0"
    elif backend == "hip":
        monkeypatch.setattr(sys, "platform", "linux")
        mock_rocm_target(monkeypatch, arch_or_cap)
        device = "cuda:0"
    with FakeTensorMode():
        query = torch.empty(1, 1, 64, head_dim, device=device)
        selected = dispatch.select_attention_backend(query)
        skip_dense = dispatch.skip_dense_routing_for(query)
    if kind is None:
        assert selected is None
        return
    assert selected is not None
    target = AcceleratorTarget.from_device(torch.device(device))
    plan = selected.plan_attention(
        target,
        contracts.AttentionInputs(
            head_dim=head_dim,
            query_rows=64,
            key_rows=64,
            skip_dense_routing=False,
            has_coarse_residual=False,
            selected_key_rows=64,
        ),
    )
    if kind == "amd":
        assert isinstance(selected, amd_backend.AmdBackend)
        assert selected.value_format is ValueFormat.AMD_WMMA
        assert skip_dense is False
        assert plan.use_tma is False
    else:
        assert isinstance(selected, nv_backend.NvidiaBackend)
        assert selected.value_format is ValueFormat.TRANSPOSED
        assert skip_dense is (head_dim == 64)
        assert plan.use_tma is (kind == "tma")


def test_fake_dispatch_avoids_hardware_probes(monkeypatch):
    forbid_device_probes(monkeypatch, "fake dispatch must not inspect hardware")
    config = SparsePiperConfig((0.5,))
    with forbid_triton_driver("fake dispatch must not launch Triton"), FakeTensorMode():
        query = torch.empty(1, 128, 1, 128, device="cuda:0", dtype=torch.bfloat16)
        output = sparse_piper_attention(query, query, query, config, sparse_key_blocks=2)
        assert output.shape == query.shape
        assert output.dtype == query.dtype
        assert output.is_contiguous()


def test_fake_cpu_dispatch_rejects_without_hardware_probes(monkeypatch):
    forbid_device_probes(monkeypatch, "CPU fake dispatch must not inspect hardware")
    config = SparsePiperConfig((0.5,))
    with (
        forbid_triton_driver("CPU fake dispatch must not launch Triton"),
        FakeTensorMode(),
    ):
        query = torch.empty(1, 128, 1, 128, device="cpu", dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="requires a supported"):
            sparse_piper_attention(query, query, query, config, sparse_key_blocks=2)


@pytest.mark.parametrize("is_hip", [False, True])
def test_selectors_resolve_operand_device_not_current_device(monkeypatch, is_hip):
    operand_device = torch.device("cuda:1")
    monkeypatch.setattr(
        torch.cuda,
        "current_device",
        Mock(side_effect=AssertionError("probed current device")),
    )
    if is_hip:
        monkeypatch.setattr(sys, "platform", "linux")
        probe = mock_rocm_target(monkeypatch, "gfx1201")
    else:
        probe = mock_cuda_target(monkeypatch, (12, 0))

    with FakeTensorMode():
        tensor = torch.empty(1, 1, 128, 128, device=operand_device, dtype=torch.float32)
        routes = torch.empty(1, 2, 1, device=operand_device, dtype=torch.uint16)
        assert dispatch.select_attention_backend(tensor) is not None
        assert dispatch.select_route_selector(routes) is not None
        assert dispatch.select_minmax_scores(tensor, tensor, tensor) is not None
        assert dispatch.select_sequence_summaries(tensor, tensor) is not None
    assert probe.call_count == 4
    assert all(call.args == (operand_device,) for call in probe.call_args_list)


def test_cpu_attention_rejected_without_device_probes_or_triton_launch(monkeypatch):
    forbid_device_probes(monkeypatch, "CPU rejection must not probe hardware")
    query, key, value = [torch.randn(1, 128, 1, 128, dtype=torch.bfloat16) for _ in range(3)]
    config = SparsePiperConfig((0.5,))
    with (
        forbid_triton_driver("CPU rejection must not launch Triton"),
        pytest.raises(ValueError, match="requires a supported"),
    ):
        sparse_piper_attention(query, key, value, config, sparse_key_blocks=2)
    with forbid_triton_driver("meta dispatch must not launch Triton"):
        meta = torch.empty(1, 128, 1, 128, device="meta", dtype=torch.bfloat16)
        meta_out = sparse_piper_attention(meta, meta, meta, config, sparse_key_blocks=2)
    assert meta_out.device.type == "meta"
    assert meta_out.shape == meta.shape
    assert meta_out.dtype == meta.dtype


def test_coarse_residual_runs_on_cpu_without_device_probes(monkeypatch):
    forbid_device_probes(monkeypatch, "CPU coarse residual must not probe hardware")
    query = torch.zeros(1, 128, 1, 128, dtype=torch.bfloat16)
    with forbid_triton_driver("CPU coarse residual must not launch Triton"):
        out = sparse_piper_coarse_residual(
            query, query, query, query, routing="mean", coarse_scale=128**-0.5
        )
    assert torch.equal(out, query)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm")
@pytest.mark.parametrize("routing", ["mean", "minmax"])
@pytest.mark.parametrize("sequence_length", [128, 193, 320])
def test_unsupported_gpu_rejects_attention_without_triton_launch(routing, sequence_length):
    if sparse_piper_native_available():
        pytest.skip("this test exercises devices without a native sparse-attention backend")
    operands = [
        torch.randn(1, sequence_length, 1, 128, device="cuda", dtype=torch.bfloat16)
        for _ in range(3)
    ]
    config = SparsePiperConfig((0.5,), routing=routing)
    with (
        forbid_triton_driver("unsupported GPU rejection must not launch Triton"),
        pytest.raises(ValueError, match="requires a supported"),
    ):
        sparse_piper_attention(*operands, config, sparse_key_blocks=2, sparse_query_blocks=1)


def test_empty_sparse_key_and_non_divisible_gqa_rejected_without_launch():
    config = SparsePiperConfig((0.5, 1.0))
    query = torch.empty(1, 128, 2, 128, dtype=torch.bfloat16)
    kv_three_heads = torch.empty(1, 128, 3, 128, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="fit the sequence block count"):
        sparse_piper_attention(query, query, query, config, sparse_key_blocks=0)
    with pytest.raises(ValueError, match="divisible"):
        sparse_piper_attention(query, kv_three_heads, kv_three_heads, config, sparse_key_blocks=2)


def _quantized_context_arguments(head_dim=128, *, device="cpu"):
    return {
        "key": torch.zeros(1, 1, 128, head_dim, device=device, dtype=torch.int8),
        "key_scale": torch.ones(1, 1, 2, device=device),
        "key_center": torch.zeros(1, 1, 2, 2, head_dim, device=device, dtype=torch.int8),
        "key_center_scale": torch.ones(1, 1, 2, 2, device=device),
        "key_summary": torch.zeros(1, 1, 2, head_dim, device=device),
        "key_aux": torch.zeros(1, 1, 2, head_dim, device=device),
        "value": torch.zeros(1, 1, head_dim, 128, device=device, dtype=torch.int8),
        "value_scale_multiplier": torch.ones(1, 1, 2, 1, device=device),
        "value_mean": torch.zeros(1, 1, 2, head_dim, device=device, dtype=torch.bfloat16),
        "ratio_profile": SparsePiperConfig((0.5,))._ratio_profile,
        "sparse_key_blocks": 2,
        "logical_sequence_length": 128,
        "routing_mode": contracts.MINMAX_ROUTING,
    }


def _prepared_attention(
    head_dim, routes_per_query, *, device="cpu", value_format=ValueFormat.TRANSPOSED
):
    arguments = _quantized_context_arguments(head_dim, device=device)
    value = torch.empty(value_format.shape(1, 1, 128, head_dim), device=device, dtype=torch.int8)
    context = _prepared._prepare_sparse_piper_context_from_quantized(
        arguments["key"],
        arguments["key_scale"],
        arguments["key_center"],
        arguments["key_center_scale"],
        value,
        arguments["value_scale_multiplier"],
        arguments["value_mean"],
        torch.tensor([2], device=device, dtype=torch.int32),
        torch.tensor([0, 2], device=device, dtype=torch.int32),
        sparse_key_blocks=2,
        value_format=value_format,
        routes_per_query=routes_per_query,
        logical_sequence_length=128,
    )
    query = _prepared._prepare_sparse_piper_query_from_quantized(
        torch.zeros(1, 1, 128, head_dim, device=device, dtype=torch.int8),
        torch.ones(1, 1, 4, device=device),
        torch.zeros(1, 2, routes_per_query, device=device, dtype=torch.uint16),
        context,
    )
    return contracts.PreparedBoundOperands(
        _prepared._ContextLauncher(context, lambda *_args: None), query
    )


@pytest.mark.parametrize(
    ("target", "supported"),
    [
        (AcceleratorTarget("hip", "gfx1200"), True),
        (AcceleratorTarget("hip", "gfx1201"), True),
        (AcceleratorTarget("hip", "gfx1100"), False),
        (AcceleratorTarget("hip", "gfx942"), False),
        (AcceleratorTarget("cuda", "sm120"), True),
        (AcceleratorTarget("cuda", "sm89"), False),
        (AcceleratorTarget("cuda", "sm80"), False),
        (AcceleratorTarget("cpu"), False),
    ],
)
def test_score_selection_is_independent_and_uses_operand_target(target, supported):
    summary = torch.empty(1, 2, 32, 128)
    selected = dispatch.select_minmax_scores(summary, summary, summary, target=target)
    if not supported:
        assert selected is None
    else:
        assert isinstance(selected, partial)
        assert selected.func is _launch.minmax_scores
        plan = selected.keywords["plan"]
        assert isinstance(plan, contracts.MinmaxScorePlan)
        assert plan.lds_only_fences is target.is_amd_hip
        assert plan.block_m > 0
        assert plan.block_m & (plan.block_m - 1) == 0
        assert plan.block_n > 0
        assert plan.block_n & (plan.block_n - 1) == 0
        assert plan.block_k > 0
        assert 128 % plan.block_k == 0


@pytest.mark.parametrize(
    "target",
    [AcceleratorTarget("hip", "gfx1201"), AcceleratorTarget("cuda", "sm120")],
)
@pytest.mark.parametrize("query_heads_per_kv_head", [1, 3])
def test_score_selection_accepts_large_query_chunks(target, query_heads_per_kv_head):
    primary = torch.empty(1, 2, 17, 128)
    block_ms = []
    for query_blocks in (1, 32, 65, 128, 384, 385):
        query = torch.empty(1, 2 * query_heads_per_kv_head, query_blocks, 128)
        selected = dispatch.select_minmax_scores(query, primary, primary, target=target)
        assert isinstance(selected, partial)
        assert selected.func is _launch.minmax_scores
        plan = selected.keywords["plan"]
        assert isinstance(plan, contracts.MinmaxScorePlan)
        assert plan.lds_only_fences is target.is_amd_hip
        block_ms.append(plan.block_m)
    assert block_ms == sorted(block_ms)
    assert block_ms[-1] > block_ms[0]


@pytest.mark.parametrize(
    ("target", "routes_supported", "summaries_supported"),
    [
        (AcceleratorTarget("cuda", "sm120"), True, True),
        (AcceleratorTarget("cuda", "sm121"), True, True),
        (AcceleratorTarget("cuda", "sm89"), True, True),
        (AcceleratorTarget("cuda", "sm86"), True, True),
        (AcceleratorTarget("hip", "gfx1200"), True, True),
        (AcceleratorTarget("hip", "gfx1201"), True, True),
        (AcceleratorTarget("cuda", "sm90"), False, False),
        (AcceleratorTarget("hip", "gfx1100"), False, False),
        (AcceleratorTarget("hip", "gfx942"), False, False),
        (AcceleratorTarget("cpu"), False, False),
        (AcceleratorTarget("xpu"), False, False),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_auxiliary_selection_is_independent_of_attention(
    target, routes_supported, summaries_supported, dtype
):
    query = torch.empty(1, 1, 128, 128, dtype=dtype)
    routes = torch.empty(1, 2, 1, dtype=torch.uint16)
    assert dispatch.select_route_selector(routes, target=target) is (
        _launch.tiled_radix_select_packed_routes if routes_supported else None
    )
    assert dispatch.select_sequence_summaries(query, query, target=target) is (
        _launch.sequence_block_summaries if summaries_supported else None
    )


def test_fused_operand_preparation_follows_summary_support():
    sm89 = AcceleratorTarget("cuda", "sm89")
    query = torch.empty(1, 1, 128, 128, dtype=torch.bfloat16)
    selected = dispatch.use_fused_operand_preparation(
        query, query, contracts.MINMAX_ROUTING, target=sm89
    )
    assert selected is (dispatch.select_sequence_summaries(query, query, target=sm89) is not None)
    unsupported = torch.empty(1, 1, 128, 32, dtype=torch.bfloat16)
    assert (
        dispatch.use_fused_operand_preparation(
            unsupported, unsupported, contracts.MINMAX_ROUTING, target=sm89
        )
        is False
    )


def test_mean_pool_routing_keeps_the_separate_summary_pass():
    """Only min/max summaries reduce order-independently, so only they may fuse."""
    sm89 = AcceleratorTarget("cuda", "sm89")
    query = torch.empty(1, 1, 128, 128, dtype=torch.bfloat16)
    assert (
        dispatch.use_fused_operand_preparation(query, query, contracts.MEAN_ROUTING, target=sm89)
        is False
    )
    assert (
        dispatch.use_fused_operand_preparation(query, query, contracts.MINMAX_ROUTING, target=sm89)
        is True
    )


@pytest.mark.parametrize(
    "invalid",
    [
        "rank",
        "width",
        "empty_query",
        "empty_batch",
        "empty_heads",
        "empty_key",
        "heads",
        "aux",
    ],
)
def test_score_selection_rejects_unsupported_shapes(monkeypatch, invalid):
    mock_cuda_target(monkeypatch, (12, 0))
    with FakeTensorMode():
        query = torch.empty(1, 2, 3, 128, device="cuda:0", dtype=torch.float32)
        primary = torch.empty(1, 2, 4, 128, device="cuda:0", dtype=torch.float32)
        auxiliary = torch.empty_like(primary)
        assert dispatch.select_minmax_scores(query, primary, auxiliary) is not None
        if invalid == "rank":
            query = query[0]
        elif invalid == "width":
            query = query[..., :64]
        elif invalid == "empty_query":
            query = query[:, :, :0]
        elif invalid == "empty_batch":
            query, primary, auxiliary = query[:0], primary[:0], auxiliary[:0]
        elif invalid == "empty_heads":
            query, primary, auxiliary = query[:, :0], primary[:, :0], auxiliary[:, :0]
        elif invalid == "empty_key":
            primary, auxiliary = primary[:, :, :0], auxiliary[:, :, :0]
        elif invalid == "heads":
            query = query[:, :1]
        else:
            auxiliary = auxiliary[:, :, :3]
        assert dispatch.select_minmax_scores(query, primary, auxiliary) is None


@pytest.mark.parametrize("invalid", ["dtype", "query_stride", "key_stride", "device"])
def test_score_selection_rejects_unsupported_storage(monkeypatch, invalid):
    mock_cuda_target(monkeypatch, (12, 0))
    with FakeTensorMode():
        query = torch.empty(1, 2, 3, 128, device="cuda:0", dtype=torch.float32)
        primary = torch.empty(1, 2, 4, 128, device="cuda:0", dtype=torch.float32)
        auxiliary = torch.empty_like(primary)
        if invalid == "dtype":
            primary = primary.bfloat16()
        elif invalid == "query_stride":
            query = torch.empty(*query.shape[:-1], 256, device="cuda:0", dtype=torch.float32)[
                ..., ::2
            ]
        elif invalid == "key_stride":
            primary = torch.empty(1, 2, 4, 256, device="cuda:0", dtype=torch.float32)[..., ::2]
        else:
            auxiliary = auxiliary.to("meta")
        assert dispatch.select_minmax_scores(query, primary, auxiliary) is None


@pytest.mark.parametrize("operand", [0, 1, 2], ids=["query", "primary", "auxiliary"])
def test_score_selection_preserves_autograd(monkeypatch, operand):
    mock_cuda_target(monkeypatch, (12, 0))
    with FakeTensorMode():
        operands = [
            torch.empty(1, 2, 3 + (index > 0), 128, device="cuda:0", dtype=torch.float32)
            for index in range(3)
        ]
        operands[operand].requires_grad_()
        with torch.enable_grad():
            assert dispatch.select_minmax_scores(*operands) is None


@pytest.mark.parametrize(
    "invalid", ["dtype", "width", "stride", "key_dtype", "device", "noncontiguous_block_lengths"]
)
def test_summary_selection_preserves_tensor_constraints(monkeypatch, invalid):
    mock_cuda_target(monkeypatch, (12, 0))
    with FakeTensorMode():
        query = torch.empty(1, 1, 128, 128, device="cuda:0", dtype=torch.bfloat16)
        key = torch.empty_like(query)
        assert dispatch.select_sequence_summaries(query, key) is not None
        block_lengths = None
        if invalid == "dtype":
            query, key = query.double(), key.double()
        elif invalid == "width":
            query, key = query[..., :32], key[..., :32]
        elif invalid == "stride":
            query = query.transpose(-1, -2)
        elif invalid == "key_dtype":
            key = key.half()
        elif invalid == "device":
            key = key.to("meta")
        else:
            block_lengths = torch.empty(4, device="cuda:0", dtype=torch.int32)[::2]
        assert dispatch.select_sequence_summaries(query, key, block_lengths) is None


@pytest.mark.parametrize("grad_operand", ["query", "key"])
def test_summary_selection_preserves_autograd(monkeypatch, grad_operand):
    mock_cuda_target(monkeypatch, (12, 0))
    with FakeTensorMode():
        query = torch.empty(
            1,
            1,
            128,
            128,
            device="cuda:0",
            dtype=torch.bfloat16,
            requires_grad=grad_operand == "query",
        )
        key = torch.empty(
            1,
            1,
            128,
            128,
            device="cuda:0",
            dtype=torch.bfloat16,
            requires_grad=grad_operand == "key",
        )
        with torch.enable_grad():
            assert dispatch.select_sequence_summaries(query, key) is None


def test_shared_quantized_validation_rejects_cross_device_query():
    arguments = _quantized_context_arguments()
    context = _prepared._prepare_sparse_piper_context_from_quantized(
        arguments["key"],
        arguments["key_scale"],
        arguments["key_center"],
        arguments["key_center_scale"],
        arguments["value"],
        arguments["value_scale_multiplier"],
        arguments["value_mean"],
        torch.ones(1, dtype=torch.int32),
        torch.tensor([0, 1], dtype=torch.int32),
        sparse_key_blocks=2,
        value_format=ValueFormat.TRANSPOSED,
        routes_per_query=1,
        logical_sequence_length=128,
    )
    with pytest.raises(ValueError, match="share a device"):
        _prepared._prepare_sparse_piper_query_from_quantized(
            torch.empty(1, 1, 64, 128, dtype=torch.int8, device="meta"),
            torch.ones(1, 1, 2),
            torch.zeros(1, 1, 1, dtype=torch.uint16),
            context,
        )


def test_prepared_query_must_match_context_head_width():
    arguments = _quantized_context_arguments()
    context = _prepared._prepare_sparse_piper_context_from_quantized(
        arguments["key"],
        arguments["key_scale"],
        arguments["key_center"],
        arguments["key_center_scale"],
        arguments["value"],
        arguments["value_scale_multiplier"],
        arguments["value_mean"],
        torch.ones(1, dtype=torch.int32),
        torch.tensor([0, 1], dtype=torch.int32),
        sparse_key_blocks=2,
        value_format=ValueFormat.TRANSPOSED,
        routes_per_query=1,
        logical_sequence_length=128,
    )
    with pytest.raises(ValueError, match=r"compatible.*Q storage"):
        _prepared._prepare_sparse_piper_query_from_quantized(
            torch.empty(1, 1, 64, 64, dtype=torch.int8),
            torch.ones(1, 1, 2),
            torch.zeros(1, 1, 1, dtype=torch.uint16),
            context,
        )


@pytest.mark.parametrize("head_dim", [64, 128])
def test_shared_preparation_accepts_empty_routes_and_rejects_negative_counts(head_dim):
    prepared = _prepared_attention(head_dim, 0)
    assert prepared.context.routes_per_query == 0
    assert prepared.query.routes.shape == (1, 2, 0)
    with pytest.raises(ValueError, match="route count must be nonnegative"):
        _prepared_attention(head_dim, -1)


def test_quantized_unsupported_backend_rejects_before_allocating_routes(monkeypatch):
    arguments = _quantized_context_arguments(device="cpu")
    monkeypatch.setattr(torch, "tensor", Mock(side_effect=AssertionError("allocated")))
    with pytest.raises(RuntimeError, match="unavailable on cpu"):
        dispatch.prepare_quantized_sparse_piper_context(**arguments)


@pytest.mark.parametrize("value_format", list(ValueFormat))
@pytest.mark.parametrize("defect", [None, "shape", "dtype", "strides"])
def test_context_requires_the_consumers_value_storage(monkeypatch, value_format, defect):
    if value_format is ValueFormat.AMD_WMMA:
        monkeypatch.setattr(sys, "platform", "linux")
        mock_rocm_target(monkeypatch, "gfx1201")
    else:
        mock_cuda_target(monkeypatch, (12, 0))
    with forbid_triton_driver("fake context validation must not launch Triton"), FakeTensorMode():
        arguments = _quantized_context_arguments(device="cuda:0")
        backend = dispatch.require_attention_backend(arguments["key"])
        assert backend.value_format is value_format
        if value_format is ValueFormat.AMD_WMMA and defect is None:
            # Cross-backend mismatch check stays metadata-only; full AMD binding launches Triton.
            nvidia_context = _prepared_attention(
                128, 1, device="cuda:0", value_format=ValueFormat.TRANSPOSED
            ).context
            with pytest.raises(ValueError, match="requires AMD_WMMA"):
                backend.bind_context(nvidia_context)
            return
        value = torch.empty(value_format.shape(1, 1, 128, 128), device="cuda:0", dtype=torch.int8)
        if defect == "shape":
            value = value.flatten()
        elif defect == "dtype":
            value = value.float()
        elif defect == "strides":
            value = value.transpose(-1, -2).contiguous().transpose(-1, -2)
        common_args = (
            arguments["key"],
            arguments["key_scale"],
            arguments["key_center"],
            arguments["key_center_scale"],
            value,
            arguments["value_scale_multiplier"],
            arguments["value_mean"],
            torch.empty(1, device="cuda:0", dtype=torch.int32),
            torch.empty(2, device="cuda:0", dtype=torch.int32),
        )
        if defect is not None:
            with pytest.raises(ValueError, match=r"V must use|contiguous"):
                _prepared._prepare_sparse_piper_context_from_quantized(
                    *common_args,
                    value_format=backend.value_format,
                    sparse_key_blocks=2,
                    routes_per_query=1,
                    logical_sequence_length=128,
                )
        else:
            context = _prepared._prepare_sparse_piper_context_from_quantized(
                *common_args,
                value_format=backend.value_format,
                sparse_key_blocks=2,
                routes_per_query=1,
                logical_sequence_length=128,
            )
            bound = backend.bind_context(context)
            assert bound.context.value is value
            assert bound.context.value_format is value_format


@pytest.mark.parametrize(
    ("defect", "message"),
    [
        ("width", "K64-aligned D64/D128"),
        ("rows", "K64-aligned D64/D128"),
        ("logical_length", "padded logical sequence"),
        ("scales", "one value per K64"),
    ],
)
def test_context_rejects_invalid_storage_before_binding(monkeypatch, defect, message):
    mock_cuda_target(monkeypatch, (12, 0))
    with forbid_triton_driver("invalid context must not bind"), FakeTensorMode():
        arguments = _quantized_context_arguments(device="cuda:0")
        if defect == "width":
            arguments["key"] = torch.empty(1, 1, 128, 32, device="cuda:0", dtype=torch.int8)
        elif defect == "rows":
            arguments["key"] = torch.empty(1, 1, 65, 128, device="cuda:0", dtype=torch.int8)
        elif defect == "logical_length":
            arguments["logical_sequence_length"] = 64
        else:
            arguments["value_scale_multiplier"] = torch.empty(1, 1, 2, 2, device="cuda:0")
        with pytest.raises(ValueError, match=message):
            _prepared._prepare_sparse_piper_context_from_quantized(
                arguments["key"],
                arguments["key_scale"],
                arguments["key_center"],
                arguments["key_center_scale"],
                arguments["value"],
                arguments["value_scale_multiplier"],
                arguments["value_mean"],
                torch.empty(1, device="cuda:0", dtype=torch.int32),
                torch.empty(2, device="cuda:0", dtype=torch.int32),
                value_format=ValueFormat.TRANSPOSED,
                sparse_key_blocks=2,
                routes_per_query=1,
                logical_sequence_length=arguments["logical_sequence_length"],
            )


def test_backend_rejects_mismatched_producer_format_before_binding(monkeypatch):
    mock_cuda_target(monkeypatch, (12, 0))
    with FakeTensorMode():
        amd_context = _prepared_attention(
            128, 1, device="cuda:0", value_format=ValueFormat.AMD_WMMA
        ).context
        nvidia_backend = dispatch.require_attention_backend(amd_context.key)
        with pytest.raises(ValueError, match="requires TRANSPOSED"):
            nvidia_backend.bind_context(amd_context)


@pytest.mark.parametrize("arch", ["sm120", "sm89"])
def test_nvidia_rejects_d128_empty_routes_before_device_execution(monkeypatch, arch):
    with FakeTensorMode():
        prepared = _prepared_attention(128, 0, device="cuda:0")
        output = torch.empty(1, 1, 128, 128, device="cuda:0", dtype=torch.bfloat16)
    enter_device = Mock(side_effect=AssertionError("unsupported mode reached device execution"))
    monkeypatch.setattr(torch.cuda, "device", enter_device)
    with pytest.raises(ValueError, match="skip_dense_routing requires NVIDIA D64"):
        nv_backend.BACKEND.bind_context(prepared.context, target=AcceleratorTarget("cuda", arch))(
            prepared.query, output
        )
    enter_device.assert_not_called()


@pytest.mark.parametrize("operand", ["query", "key", "value"])
@pytest.mark.parametrize("defect", ["noncontiguous", "misaligned"])
def test_async_copy_rejects_uncopyable_storage_before_device_execution(
    monkeypatch, operand, defect
):
    prepared = _prepared_attention(128, 2)
    tensor = {
        "query": prepared.query.data,
        "key": prepared.context.key,
        "value": prepared.context.value,
    }[operand]
    if defect == "noncontiguous":
        replacement = torch.empty_like(tensor).transpose(-1, -2).contiguous().transpose(-1, -2)
    else:
        replacement = torch.empty(tensor.numel() + 1, dtype=tensor.dtype)[1:].view(tensor.shape)
    if operand == "query":
        prepared = replace(prepared, query=replace(prepared.query, data=replacement))
    else:
        prepared = replace(
            prepared,
            launch=_prepared._ContextLauncher(
                replace(prepared.context, **{operand: replacement}), lambda *_args: None
            ),
        )
    enter_device = Mock(side_effect=AssertionError("unsupported storage reached device execution"))
    monkeypatch.setattr(torch.cuda, "device", enter_device)
    with (
        forbid_triton_driver("unsupported storage reached device execution"),
        pytest.raises(ValueError, match="16-byte-aligned"),
    ):
        nv_backend.BACKEND.bind_context(prepared.context, target=AcceleratorTarget("cuda", "sm89"))(
            prepared.query, torch.empty(1, 1, 128, 128, dtype=torch.bfloat16)
        )
    enter_device.assert_not_called()


@pytest.mark.parametrize("head_dim", [64, 128])
def test_amd_rejects_unsupported_context_before_parameters_or_launch(monkeypatch, head_dim):
    with FakeTensorMode():
        prepared = _prepared_attention(
            head_dim, 0, device="cuda:0", value_format=ValueFormat.AMD_WMMA
        )
        output = torch.empty(1, 1, 128, head_dim, device="cuda:0", dtype=torch.bfloat16)
    enter_device = Mock(side_effect=AssertionError("unsupported context reached device execution"))
    monkeypatch.setattr(torch.cuda, "device", enter_device)
    with (
        forbid_triton_driver("unsupported context reached device execution"),
        pytest.raises(ValueError, match="skip_dense_routing"),
    ):
        amd_backend.BACKEND.bind_context(
            prepared.context, target=AcceleratorTarget("hip", "gfx1201")
        )(prepared.query, output)
    enter_device.assert_not_called()


# --- Semantic ratio and physical route-layout budget tests ---


def test_h3_ratio_profile_resolves_exact_physical_budget() -> None:
    config = SparsePiperConfig((0.2, 0.4, 0.6))

    assert config.resolve_head_keep_blocks(1036) == (207, 414, 622)


def test_ratio_rounding_is_consistent_across_head_profiles() -> None:
    assert SparsePiperConfig((0.3,) * 4).resolve_head_keep_blocks(8) == (3, 3, 2, 2)
    assert SparsePiperConfig((0.3,) * 2).resolve_head_keep_blocks(8) == (3, 2)


def test_largest_remainder_rounding_preserves_nearest_total() -> None:
    config = SparsePiperConfig((0.5, 0.5))

    assert config.resolve_head_keep_blocks(3) == (2, 1)


def test_minimum_route_does_not_reduce_a_dense_head() -> None:
    config = SparsePiperConfig((0.001, 1.0))

    assert config.resolve_head_keep_blocks(100) == (1, 100)


def test_budget_query_uses_host_configuration_only() -> None:
    class NoTensorOperations(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            raise AssertionError(f"budget query performed a tensor operation: {func}")

    config = SparsePiperConfig((0.2, 0.4, 0.6))
    with NoTensorOperations():
        assert config.resolve_head_keep_blocks(1036) == (207, 414, 622)
        assert config.resolve_head_keep_blocks(1) == (1, 1, 1)
        assert config.resolve_head_keep_blocks(65536) == (13107, 26214, 39322)


@pytest.mark.parametrize("sparse_key_blocks", [0, 65537])
def test_budget_query_rejects_out_of_range_prefix(sparse_key_blocks):
    with pytest.raises(ValueError, match="sparse key block count"):
        SparsePiperConfig((0.5,)).resolve_head_keep_blocks(sparse_key_blocks)


@pytest.mark.parametrize("sparse_key_blocks", [True, 1.5])
def test_budget_query_requires_integer_prefix(sparse_key_blocks):
    with pytest.raises(TypeError, match="must be an integer"):
        SparsePiperConfig((0.5,)).resolve_head_keep_blocks(sparse_key_blocks)


@pytest.mark.parametrize(
    "ratios",
    [(), (-0.1,), (0.0, 0.5), (1e-9,), (1.1,), (float("nan"),), (float("inf"),)],
)
def test_ratio_profile_rejects_invalid_values(ratios: tuple[float, ...]) -> None:
    with pytest.raises(ValueError, match="head keep ratios"):
        SparsePiperConfig(ratios)


@pytest.mark.parametrize("bad_ratio", [True, False, "0.5"])
def test_ratio_profile_rejects_non_numeric_scalars(bad_ratio: object) -> None:
    with pytest.raises(TypeError, match="head keep ratios"):
        SparsePiperConfig(bad_ratio)  # type: ignore[arg-type]


def test_scalar_and_zero_ratio_profiles_resolve_budgets() -> None:
    scalar = SparsePiperConfig(0.5)
    assert scalar.head_keep_ratios == (0.5,)
    assert scalar.resolve_head_keep_blocks(10) == (5,)
    assert scalar.resolve_head_keep_blocks(10, num_heads=4) == (5, 5, 5, 5)
    assert SparsePiperConfig(torch.tensor(0.25)).resolve_head_keep_blocks(8, num_heads=2) == (
        2,
        2,
    )

    zero_scalar = SparsePiperConfig(0.0)
    assert zero_scalar.head_keep_ratios == (0.0,)
    assert zero_scalar.resolve_head_keep_blocks(100_000) == (0,)
    assert zero_scalar.resolve_head_keep_blocks(100_000, num_heads=32) == (0,) * 32

    zero_heads = SparsePiperConfig((0.0, 0.0))
    assert zero_heads.resolve_head_keep_blocks(8048) == (0, 0)
    with pytest.raises(ValueError, match="one value per head"):
        zero_heads.resolve_head_keep_blocks(8048, num_heads=4)


def test_ratio_profile_rejects_integer_tensor() -> None:
    with pytest.raises(TypeError, match="floating-point"):
        SparsePiperConfig(torch.tensor([1], dtype=torch.int32))


@pytest.mark.gpu
@pytest.mark.skipif(not sparse_piper_native_available(), reason="requires native sparse attention")
def test_route_metadata_survives_graph_capture_and_host_allocation_reuse() -> None:
    torch.manual_seed(911)
    query = torch.randn((1, 5 * 64, 2, 64), device="cuda", dtype=torch.bfloat16)
    key = torch.randn_like(query)
    value = torch.randn_like(query)
    configs = (SparsePiperConfig((0.25, 0.5)), SparsePiperConfig((0.75, 1.0)))
    assert configs[0].resolve_head_keep_blocks(4) == (1, 2)
    assert configs[1].resolve_head_keep_blocks(4) == (3, 4)

    expected = [
        sparse_piper_attention(query, key, value, cfg, sparse_key_blocks=4).clone()
        for cfg in configs
    ]
    graphs, outputs = [], []
    for cfg in configs:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outputs.append(sparse_piper_attention(query, key, value, cfg, sparse_key_blocks=4))
        graphs.append(graph)
    for _ in range(16):
        torch.empty(5, dtype=torch.int32, pin_memory=True).fill_(-1)
    for graph, output in zip(reversed(graphs), reversed(outputs), strict=True):
        output.zero_()
        graph.replay()
    for actual, want in zip(outputs, expected, strict=True):
        torch.testing.assert_close(actual, want, atol=0, rtol=0)
