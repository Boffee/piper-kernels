"""Sparse orchestration target selection, fallback, and fake execution contracts."""

import sys
from dataclasses import replace
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from _accelerators import (
    forbid_device_probes,
    forbid_triton_driver,
    mock_cuda_target,
    mock_rocm_target,
    run_without_triton,
    sparse_piper_native_available,
)
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.nn.attention import SDPBackend, sdpa_kernel

from piper_kernels import SparsePiperAttention
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention.kernels.sparse_piper.layout import ValueFormat
from piper_kernels.attention.sparse_piper_attention import (
    _backend,
    _contracts,
    _prepared,
    _quantized_dispatch,
)


@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize(
    ("backend", "arch_or_cap", "kind"),
    [
        ("cuda", (12, 0), "tma"),
        ("cuda", (8, 9), "async_copy"),
        ("cuda", (8, 6), "async_copy"),
        ("cuda", (8, 0), "async_copy"),
        ("hip", "gfx1200", "amd"),
        ("hip", "gfx1201", "amd"),
        ("cuda", (12, 1), None),
        ("cuda", (10, 0), None),
        ("cuda", (9, 0), None),
        ("hip", "gfx1100", None),
        ("hip", "gfx942", None),
        ("cpu", None, None),
    ],
)
def test_attention_selection_uses_operand_target(monkeypatch, head_dim, backend, arch_or_cap, kind):
    if _backend.nvidia_gluon is None or _backend.amd_gluon is None:
        pytest.skip("requires Triton import")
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
        selected = _backend.select_attention_backend(query)
    if kind is None:
        assert selected is None
        return
    assert selected is not None
    if kind == "amd":
        assert selected.value_format is ValueFormat.AMD_WMMA
        assert selected.skip_dense_routing is False
        assert selected.bind is _backend.amd_gluon.bind_context
    else:
        assert selected.value_format is ValueFormat.TRANSPOSED
        assert selected.skip_dense_routing is (head_dim == 64)
        expected_bind = (
            _backend.nvidia_gluon.bind_tma_context
            if kind == "tma"
            else _backend.nvidia_gluon.bind_async_copy_context
        )
        assert selected.bind is expected_bind


def test_fake_dispatch_avoids_hardware_probes(monkeypatch):
    forbid_device_probes(monkeypatch, "fake dispatch must not inspect hardware")
    attention = SparsePiperAttention((0.5,))
    with forbid_triton_driver("fake dispatch must not launch Triton"), FakeTensorMode():
        query = torch.empty(1, 128, 1, 128, device="cuda:0", dtype=torch.bfloat16)
        output = attention(query, query, query, sparse_key_blocks=2)
        assert output.shape == query.shape
        assert output.dtype == query.dtype
        assert output.is_contiguous()


@pytest.mark.parametrize("is_hip", [False, True])
def test_selectors_resolve_operand_device_not_current_device(monkeypatch, is_hip):
    if _backend.nvidia_gluon is None or _backend.amd_gluon is None:
        pytest.skip("requires Triton import")
    operand_device = torch.device("cuda:1")
    monkeypatch.setattr(
        torch.cuda,
        "current_device",
        Mock(side_effect=AssertionError("probed current device")),
    )
    if is_hip:
        monkeypatch.setattr(torch.version, "hip", "7.0")
        monkeypatch.setattr(sys, "platform", "linux")
        probe = Mock(return_value=SimpleNamespace(gcnArchName="gfx1201"))
        monkeypatch.setattr(torch.cuda, "get_device_properties", probe)
    else:
        monkeypatch.setattr(torch.version, "hip", None)
        probe = Mock(return_value=(12, 0))
        monkeypatch.setattr(torch.cuda, "get_device_capability", probe)

    with FakeTensorMode():
        tensor = torch.empty(1, 1, 128, 128, device=operand_device, dtype=torch.float32)
        routes = torch.empty(1, 2, 1, device=operand_device, dtype=torch.uint16)
        assert _backend.select_attention_backend(tensor) is not None
        assert _backend.select_route_selector(routes) is not None
        assert _backend.select_minmax_scores(tensor, tensor, tensor) is not None
        assert _backend.select_sequence_summaries(tensor, tensor) is not None
    assert probe.call_count == 4
    assert all(call.args == (operand_device,) for call in probe.call_args_list)


def test_unsupported_attention_uses_reference_without_native_preparation(monkeypatch):
    forbid_device_probes(monkeypatch, "CPU fallback must not probe hardware")
    torch.manual_seed(986)
    query, key, value = [torch.randn(1, 128, 1, 128, dtype=torch.bfloat16) for _ in range(3)]
    with forbid_triton_driver("CPU sparse fallback must not launch Triton"):
        full = SparsePiperAttention((1.0,))(query, key, value, sparse_key_blocks=2)
        sparse = SparsePiperAttention((0.5,))(query, key, value, sparse_key_blocks=2)
    # The math oracle avoids native BF16 CPU SDPA crashes on Windows runners.
    with sdpa_kernel(SDPBackend.MATH):
        sdpa = torch.nn.functional.scaled_dot_product_attention(
            query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2)
        ).transpose(1, 2)
    assert full.shape == query.shape
    assert full.dtype == query.dtype
    assert full.is_contiguous()
    assert torch.isfinite(full).all()
    assert (full.float() - sdpa.float()).norm() / sdpa.float().norm() < 0.05
    assert sparse.shape == query.shape
    assert sparse.dtype == query.dtype
    assert sparse.is_contiguous()
    assert torch.isfinite(sparse).all()
    assert sparse.abs().max() > 0


def test_public_fallback_and_coarse_residual_work_without_triton():
    run_without_triton(
        """
import sys
import torch
from piper_kernels import SparsePiperAttention, sparse_piper_coarse_residual

torch.cuda.get_device_capability = lambda *_a: (_ for _ in ()).throw(AssertionError("probe"))
torch.cuda.get_device_properties = lambda *_a: (_ for _ in ()).throw(AssertionError("probe"))
query = torch.zeros(1, 128, 1, 128, dtype=torch.bfloat16)
assert torch.equal(SparsePiperAttention((0.5,))(query, query, query, sparse_key_blocks=2), query)
assert torch.equal(
    sparse_piper_coarse_residual(
        query, query, query, query, routing="mean", coarse_scale=128**-0.5
    ),
    query,
)
assert not any(name == "triton" or name.startswith("triton.") for name in sys.modules)
"""
    )


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm")
@pytest.mark.parametrize("routing", ["mean", "minmax"])
@pytest.mark.parametrize("sequence_length", [128, 193, 320])
def test_unsupported_gpu_retains_portable_attention(routing, sequence_length):
    if sparse_piper_native_available():
        pytest.skip("this test exercises devices without a native sparse-attention backend")
    torch.manual_seed(987)
    operands = [torch.randn(1, sequence_length, 1, 128, dtype=torch.bfloat16) for _ in range(3)]
    device_operands = [operand.to("cuda") for operand in operands]
    attention = SparsePiperAttention((0.5,), routing=routing)
    expected = attention(*operands, sparse_key_blocks=2, sparse_query_blocks=1)
    with forbid_triton_driver("unsupported GPU fallback must not launch Triton"):
        actual = attention(*device_operands, sparse_key_blocks=2, sparse_query_blocks=1)
    assert actual.device == device_operands[0].device
    assert actual.is_contiguous()
    assert torch.isfinite(actual).all()
    error = (actual.cpu().float() - expected.float()).norm() / expected.float().norm()
    assert error < 0.02


def test_empty_sparse_key_and_non_divisible_gqa_rejected_without_launch():
    attention = SparsePiperAttention((0.5, 1.0))
    query = torch.empty(1, 128, 2, 128, dtype=torch.bfloat16)
    kv_three_heads = torch.empty(1, 128, 3, 128, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="fit the sequence block count"):
        attention(query, query, query, sparse_key_blocks=0)
    with pytest.raises(ValueError, match="divisible"):
        attention(query, kv_three_heads, kv_three_heads, sparse_key_blocks=2)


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
        "ratio_profile": _contracts._SparsePiperRatioProfile((500_000,)),
        "sparse_key_blocks": 2,
        "logical_sequence_length": 128,
        "routing_mode": _contracts._MINMAX_ROUTING,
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
    return _prepared._PreparedSparsePiperAttention(
        _prepared._ContextLauncher(context, lambda *_args: None), query
    )


@pytest.mark.skipif(_backend._score_backend is None, reason="requires Triton import")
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
    assert _backend._score_backend is not None
    summary = torch.empty(1, 2, 32, 128)
    selected = _backend.select_minmax_scores(summary, summary, summary, target=target)
    if not supported:
        assert selected is None
    else:
        assert isinstance(selected, partial)
        assert selected.func is _backend._score_backend.minmax_scores
        schedule = selected.keywords["schedule"]
        assert isinstance(schedule, _contracts.MinmaxScoreSchedule)
        assert schedule.lds_only_fences is target.is_amd_hip
        assert schedule.block_m > 0
        assert schedule.block_m & (schedule.block_m - 1) == 0
        assert schedule.block_n > 0
        assert schedule.block_n & (schedule.block_n - 1) == 0
        assert schedule.block_k > 0
        assert 128 % schedule.block_k == 0


@pytest.mark.skipif(_backend._score_backend is None, reason="requires Triton import")
@pytest.mark.parametrize(
    "target",
    [AcceleratorTarget("hip", "gfx1201"), AcceleratorTarget("cuda", "sm120")],
)
@pytest.mark.parametrize("query_heads_per_kv_head", [1, 3])
def test_score_selection_accepts_large_query_chunks(target, query_heads_per_kv_head):
    assert _backend._score_backend is not None
    primary = torch.empty(1, 2, 17, 128)
    block_ms = []
    for query_blocks in (1, 32, 65, 128, 384, 385):
        query = torch.empty(1, 2 * query_heads_per_kv_head, query_blocks, 128)
        selected = _backend.select_minmax_scores(query, primary, primary, target=target)
        assert isinstance(selected, partial)
        assert selected.func is _backend._score_backend.minmax_scores
        schedule = selected.keywords["schedule"]
        assert isinstance(schedule, _contracts.MinmaxScoreSchedule)
        assert schedule.lds_only_fences is target.is_amd_hip
        block_ms.append(schedule.block_m)
    assert block_ms == sorted(block_ms)
    assert block_ms[-1] > block_ms[0]


@pytest.mark.skipif(
    _backend._route_backend is None or _backend._summary_backend is None,
    reason="requires Triton import",
)
@pytest.mark.parametrize(
    ("target", "routes_supported", "summaries_supported"),
    [
        (AcceleratorTarget("cuda", "sm120"), True, True),
        (AcceleratorTarget("cuda", "sm89"), True, True),
        (AcceleratorTarget("cuda", "sm86"), True, True),
        (AcceleratorTarget("hip", "gfx1200"), True, True),
        (AcceleratorTarget("hip", "gfx1201"), True, True),
        (AcceleratorTarget("cuda", "sm121"), False, False),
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
    assert _backend._route_backend is not None
    assert _backend._summary_backend is not None
    query = torch.empty(1, 1, 128, 128, dtype=dtype)
    routes = torch.empty(1, 2, 1, dtype=torch.uint16)
    assert _backend.select_route_selector(routes, target=target) is (
        _backend._route_backend.tiled_radix_select_packed_routes if routes_supported else None
    )
    assert _backend.select_sequence_summaries(query, query, target=target) is (
        _backend._summary_backend.sequence_block_summaries if summaries_supported else None
    )


@pytest.mark.skipif(
    _backend.preparation is None or _backend._summary_backend is None,
    reason="requires Triton import",
)
def test_fused_operand_preparation_follows_summary_support():
    sm89 = AcceleratorTarget("cuda", "sm89")
    query = torch.empty(1, 1, 128, 128, dtype=torch.bfloat16)
    selected = _backend.use_fused_operand_preparation(
        query, query, _contracts._MINMAX_ROUTING, target=sm89
    )
    assert selected is (_backend.select_sequence_summaries(query, query, target=sm89) is not None)
    unsupported = torch.empty(1, 1, 128, 32, dtype=torch.bfloat16)
    assert (
        _backend.use_fused_operand_preparation(
            unsupported, unsupported, _contracts._MINMAX_ROUTING, target=sm89
        )
        is False
    )


@pytest.mark.skipif(_backend.preparation is None, reason="requires Triton import")
def test_mean_pool_routing_keeps_the_separate_summary_pass():
    """Only min/max summaries reduce order-independently, so only they may fuse."""
    sm89 = AcceleratorTarget("cuda", "sm89")
    query = torch.empty(1, 1, 128, 128, dtype=torch.bfloat16)
    assert (
        _backend.use_fused_operand_preparation(query, query, _contracts._MEAN_ROUTING, target=sm89)
        is False
    )
    assert (
        _backend.use_fused_operand_preparation(
            query, query, _contracts._MINMAX_ROUTING, target=sm89
        )
        is True
    )


@pytest.mark.skipif(_backend._score_backend is None, reason="requires Triton import")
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
        assert _backend.select_minmax_scores(query, primary, auxiliary) is not None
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
        assert _backend.select_minmax_scores(query, primary, auxiliary) is None


@pytest.mark.skipif(_backend._score_backend is None, reason="requires Triton import")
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
        assert _backend.select_minmax_scores(query, primary, auxiliary) is None


@pytest.mark.skipif(_backend._score_backend is None, reason="requires Triton import")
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
            assert _backend.select_minmax_scores(*operands) is None


@pytest.mark.skipif(_backend._summary_backend is None, reason="requires Triton import")
@pytest.mark.parametrize(
    "invalid", ["dtype", "width", "stride", "key_dtype", "device", "noncontiguous_block_lengths"]
)
def test_summary_selection_preserves_tensor_constraints(monkeypatch, invalid):
    mock_cuda_target(monkeypatch, (12, 0))
    with FakeTensorMode():
        query = torch.empty(1, 1, 128, 128, device="cuda:0", dtype=torch.bfloat16)
        key = torch.empty_like(query)
        assert _backend.select_sequence_summaries(query, key) is not None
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
        assert _backend.select_sequence_summaries(query, key, block_lengths) is None


@pytest.mark.skipif(_backend._summary_backend is None, reason="requires Triton import")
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
            assert _backend.select_sequence_summaries(query, key) is None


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
        _quantized_dispatch._prepare_quantized_sparse_piper_context(**arguments)


@pytest.mark.skipif(
    _backend.nvidia_gluon is None or _backend.amd_gluon is None, reason="requires Triton import"
)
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
        backend = _backend.require_attention_backend(arguments["key"])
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


@pytest.mark.skipif(_backend.nvidia_gluon is None, reason="requires Triton import")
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


@pytest.mark.skipif(
    _backend.nvidia_gluon is None or _backend.amd_gluon is None, reason="requires Triton import"
)
def test_backend_rejects_mismatched_producer_format_before_binding(monkeypatch):
    mock_cuda_target(monkeypatch, (12, 0))
    with FakeTensorMode():
        amd_context = _prepared_attention(
            128, 1, device="cuda:0", value_format=ValueFormat.AMD_WMMA
        ).context
        nvidia_backend = _backend.require_attention_backend(amd_context.key)
        with pytest.raises(ValueError, match="requires TRANSPOSED"):
            nvidia_backend.bind_context(amd_context)


@pytest.mark.skipif(_backend.nvidia_gluon is None, reason="requires Triton import")
@pytest.mark.parametrize("binder", ["bind_tma_context", "bind_async_copy_context"])
def test_nvidia_rejects_d128_empty_routes_before_device_execution(monkeypatch, binder):
    native = _backend.nvidia_gluon
    assert native is not None
    with FakeTensorMode():
        prepared = _prepared_attention(128, 0, device="cuda:0")
        output = torch.empty(1, 1, 128, 128, device="cuda:0", dtype=torch.bfloat16)
    enter_device = Mock(side_effect=AssertionError("unsupported mode reached device execution"))
    monkeypatch.setattr(torch.cuda, "device", enter_device)
    with pytest.raises(ValueError, match="skip_dense_routing requires NVIDIA D64"):
        getattr(native, binder)(prepared.context)(prepared.query, output)
    enter_device.assert_not_called()


@pytest.mark.skipif(_backend.nvidia_gluon is None, reason="requires Triton import")
@pytest.mark.parametrize("operand", ["query", "key", "value"])
@pytest.mark.parametrize("defect", ["noncontiguous", "misaligned"])
def test_async_copy_rejects_uncopyable_storage_before_device_execution(
    monkeypatch, operand, defect
):
    native = _backend.nvidia_gluon
    assert native is not None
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
        native.bind_async_copy_context(prepared.context)(
            prepared.query, torch.empty(1, 1, 128, 128, dtype=torch.bfloat16)
        )
    enter_device.assert_not_called()


@pytest.mark.skipif(_backend.amd_gluon is None, reason="requires Triton import")
@pytest.mark.parametrize("head_dim", [64, 128])
def test_amd_rejects_unsupported_context_before_parameters_or_launch(monkeypatch, head_dim):
    native = _backend.amd_gluon
    assert native is not None
    with FakeTensorMode():
        prepared = _prepared_attention(head_dim, 0, device="cuda:0")
        output = torch.empty(1, 1, 128, head_dim, device="cuda:0", dtype=torch.bfloat16)
    enter_device = Mock(side_effect=AssertionError("unsupported context reached device execution"))
    monkeypatch.setattr(torch.cuda, "device", enter_device)
    with (
        forbid_triton_driver("unsupported context reached device execution"),
        pytest.raises(ValueError, match="skip_dense_routing"),
    ):
        native.bind_context(prepared.context)(prepared.query, output)
    enter_device.assert_not_called()
