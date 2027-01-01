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
from piper_kernels.attention._piper import (
    contracts,
    dispatch,
)
from piper_kernels.attention._piper._amd import backend as amd_backend
from piper_kernels.attention._piper._nvidia import backend as nv_backend
from piper_kernels.attention._piper.reference import prepare_reference_sparse_attention


@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize(
    ("backend", "arch_or_cap", "kind"),
    [
        ("cuda", (12, 0), "nvidia"),
        ("cuda", (12, 1), "nvidia"),
        ("cuda", (8, 9), "nvidia"),
        ("cuda", (8, 6), "nvidia"),
        ("cuda", (8, 0), "nvidia"),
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
    if kind is None:
        assert selected is None
        return
    assert selected is not None
    target = AcceleratorTarget.from_device(torch.device(device))
    plan = selected.plan_attention(target, contracts.AttentionInputs(head_dim=head_dim))
    assert plan.block_m == 64
    assert plan.num_warps == 4
    if kind == "amd":
        assert isinstance(selected, amd_backend.AmdBackend)
    else:
        assert isinstance(selected, nv_backend.NvidiaBackend)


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
        "key_scale": torch.ones(1, 1, 128, device=device),
        "key_center": torch.zeros(1, 1, 2, 2, head_dim, device=device, dtype=torch.int8),
        "key_center_scale": torch.ones(1, 1, 2, 2, device=device),
        "key_summary": torch.zeros(1, 1, 2, head_dim, device=device),
        "key_aux": torch.zeros(1, 1, 2, head_dim, device=device),
        "value": torch.zeros(1, 1, 2, head_dim, 64, device=device, dtype=torch.int8),
        "value_scale_multiplier": torch.ones(1, 1, 128, device=device),
        "value_mean": torch.zeros(1, 1, 2, head_dim, device=device, dtype=torch.bfloat16),
        "ratio_profile": SparsePiperConfig((0.5,))._ratio_profile,
        "sparse_key_blocks": 2,
        "logical_sequence_length": 128,
        "routing_mode": contracts.MINMAX_ROUTING,
    }


def _prepared_attention(head_dim, *, ratio=0.5, device="cpu"):
    arguments = _quantized_context_arguments(head_dim, device=device)
    arguments["ratio_profile"] = SparsePiperConfig((ratio,))._ratio_profile
    context = dispatch.prepare_quantized_sparse_piper_context(
        **arguments,
        backend=nv_backend.BACKEND,
    )
    prepared, _ = dispatch.prepare_quantized_sparse_piper_query(
        context,
        torch.zeros(1, 1, 128, head_dim, device=device, dtype=torch.int8),
        torch.ones(1, 1, 128, device=device),
        torch.zeros(1, 1, 2, head_dim, device=device),
        global_block_offset=0,
    )
    return prepared


@pytest.mark.parametrize(
    ("target", "supported"),
    [
        (AcceleratorTarget("hip", "gfx1200"), True),
        (AcceleratorTarget("hip", "gfx1201"), True),
        (AcceleratorTarget("hip", "gfx1100"), False),
        (AcceleratorTarget("hip", "gfx942"), False),
        (AcceleratorTarget("cuda", "sm120"), True),
        (AcceleratorTarget("cuda", "sm89"), True),
        (AcceleratorTarget("cuda", "sm80"), True),
        (AcceleratorTarget("cuda", "sm90"), False),
        (AcceleratorTarget("cpu"), False),
    ],
)
def test_score_selection_is_independent_and_uses_operand_target(target, supported):
    summary = torch.empty(1, 2, 32, 128)
    selected = dispatch.select_minmax_scores(summary, summary, summary, target=target)
    if not supported:
        assert selected is None
    else:
        assert callable(selected)
        assert isinstance(selected, partial)
        plan = selected.keywords["plan"]
        assert isinstance(plan, contracts.MinmaxScorePlan)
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
    primary = torch.empty(1, 2, 256, 128)
    tile_areas = []
    block_ms = []
    for query_blocks in (1, 32, 65, 128, 384, 385, 1024, 2048):
        query = torch.empty(1, 2 * query_heads_per_kv_head, query_blocks, 128)
        selected = dispatch.select_minmax_scores(query, primary, primary, target=target)
        assert callable(selected)
        assert isinstance(selected, partial)
        plan = selected.keywords["plan"]
        assert isinstance(plan, contracts.MinmaxScorePlan)
        tile_areas.append(plan.block_m * plan.block_n)
        block_ms.append(plan.block_m)
    assert tile_areas == sorted(tile_areas)
    assert max(block_ms) > block_ms[0]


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
    routes_selector = dispatch.select_route_selector(routes, target=target)
    summaries_selector = dispatch.select_sequence_summaries(query, query, target=target)
    if routes_supported:
        assert callable(routes_selector)
    else:
        assert routes_selector is None
    if summaries_supported:
        assert callable(summaries_selector)
    else:
        assert summaries_selector is None


def test_both_routing_modes_plan_fused_prep_across_vendors():
    """Both NVIDIA and AMD backends resolve PrepPlan directly per head_dim."""
    for target, backend, expected_warps in (
        (AcceleratorTarget("cuda", "sm89"), nv_backend.BACKEND, None),
        (AcceleratorTarget("hip", "gfx1201"), amd_backend.BACKEND, 8),
    ):
        for head_dim in contracts.SUPPORTED_HEAD_DIMS:
            plan = backend.plan_prep(target, contracts.PrepInputs(head_dim))
            assert plan.block_size in (16, 32, 64)
            if expected_warps is not None:
                assert plan.num_warps == expected_warps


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
    context = dispatch.prepare_quantized_sparse_piper_context(
        **_quantized_context_arguments(),
        backend=nv_backend.BACKEND,
    )
    with pytest.raises(ValueError, match="share a device"):
        dispatch.prepare_quantized_sparse_piper_query(
            context,
            torch.empty(1, 1, 64, 128, dtype=torch.int8, device="meta"),
            torch.ones(1, 1, 64),
            torch.zeros(1, 1, 1, 128),
            global_block_offset=0,
        )


def test_prepared_query_must_match_context_head_width():
    context = dispatch.prepare_quantized_sparse_piper_context(
        **_quantized_context_arguments(),
        backend=nv_backend.BACKEND,
    )
    with pytest.raises(ValueError, match=r"compatible.*Q storage"):
        dispatch.prepare_quantized_sparse_piper_query(
            context,
            torch.empty(1, 1, 64, 64, dtype=torch.int8),
            torch.ones(1, 1, 64),
            torch.zeros(1, 1, 1, 128),
            global_block_offset=0,
        )


@pytest.mark.parametrize("head_dim", [64, 128, 256])
def test_shared_preparation_emits_empty_routes_for_full_keep(head_dim):
    prepared = _prepared_attention(head_dim, ratio=1.0)
    assert prepared.context.routes_per_query == 0
    assert prepared.query.routes is not None
    assert prepared.query.routes.shape == (1, 2, 0)


def test_quantized_unsupported_backend_rejects_before_allocating_routes(monkeypatch):
    arguments = _quantized_context_arguments(device="cpu")
    monkeypatch.setattr(torch, "tensor", Mock(side_effect=AssertionError("allocated")))
    with pytest.raises(RuntimeError, match="unavailable on cpu"):
        dispatch.prepare_quantized_sparse_piper_context(**arguments)


def test_quantized_context_explicit_num_query_heads_expands_scalar_and_validates_vector():
    arguments = _quantized_context_arguments()
    scalar_args = {**arguments, "ratio_profile": SparsePiperConfig(0.5)._ratio_profile}
    ctx = dispatch.prepare_quantized_sparse_piper_context(
        **scalar_args,
        num_query_heads=4,
        backend=nv_backend.BACKEND,
    )
    assert ctx.kernel_context.num_query_heads == 4
    assert ctx.route_layout is not None
    assert ctx.route_layout.head_keep_blocks.numel() == 4

    vec_args = {**arguments, "ratio_profile": SparsePiperConfig([0.5, 0.5])._ratio_profile}
    with pytest.raises(ValueError, match="one value per head"):
        dispatch.prepare_quantized_sparse_piper_context(
            **vec_args,
            num_query_heads=4,
            backend=nv_backend.BACKEND,
        )


@pytest.mark.parametrize("is_amd", [False, True])
@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("defect", [None, "shape", "dtype", "strides"])
def test_context_requires_5d_tile_packed_value_storage(monkeypatch, is_amd, head_dim, defect):
    if is_amd:
        monkeypatch.setattr(sys, "platform", "linux")
        mock_rocm_target(monkeypatch, "gfx1201")
    else:
        mock_cuda_target(monkeypatch, (12, 0))
    with forbid_triton_driver("fake context validation must not launch Triton"), FakeTensorMode():
        arguments = _quantized_context_arguments(head_dim, device="cuda:0")
        backend = dispatch.require_attention_backend(arguments["key"])
        value = torch.empty(
            contracts.value_storage_shape(1, 1, 128, head_dim),
            device="cuda:0",
            dtype=torch.int8,
        )
        if defect == "shape":
            value = value.flatten()
        elif defect == "dtype":
            value = value.float()
        elif defect == "strides":
            value = value.transpose(-1, -2).contiguous().transpose(-1, -2)
        dense_args = (
            arguments["key"],
            arguments["key_scale"],
            arguments["key_center"],
            arguments["key_center_scale"],
            value,
            arguments["value_scale_multiplier"],
            arguments["value_mean"],
        )
        if defect is not None:
            with pytest.raises(
                ValueError, match=r"V must be \[batch,heads,K64,D,64\] INT8|contiguous"
            ):
                dispatch.prepare_quantized_dense_piper_context(
                    *dense_args,
                    logical_sequence_length=128,
                    num_query_heads=1,
                    backend=backend,
                )
        else:
            context = dispatch.prepare_quantized_dense_piper_context(
                *dense_args,
                logical_sequence_length=128,
                num_query_heads=1,
                backend=backend,
            )
            assert backend is not None
            assert context.kernel_context.value is value


@pytest.mark.parametrize(
    ("defect", "message"),
    [
        ("width", "K64-aligned D64/D128/D256"),
        ("rows", "K64-aligned D64/D128/D256"),
        ("logical_length", "padded logical sequence"),
        ("scales", "one value per token"),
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
            arguments["value_scale_multiplier"] = torch.empty(1, 1, 2, 1, device="cuda:0")
        with pytest.raises(ValueError, match=message):
            dispatch.prepare_quantized_dense_piper_context(
                arguments["key"],
                arguments["key_scale"],
                arguments["key_center"],
                arguments["key_center_scale"],
                arguments["value"],
                arguments["value_scale_multiplier"],
                arguments["value_mean"],
                logical_sequence_length=arguments["logical_sequence_length"],
                num_query_heads=1,
                backend=nv_backend.BACKEND,
            )


@pytest.mark.parametrize("operand", ["query", "key", "value"])
@pytest.mark.parametrize("defect", ["noncontiguous", "misaligned"])
def test_async_copy_rejects_uncopyable_storage_before_device_execution(
    monkeypatch, operand, defect
):
    prepared = _prepared_attention(128, ratio=0.5)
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
        prepared = replace(prepared, context=replace(prepared.context, **{operand: replacement}))
    enter_device = Mock(side_effect=AssertionError("unsupported storage reached device execution"))
    monkeypatch.setattr(torch.cuda, "device", enter_device)
    with (
        forbid_triton_driver("unsupported storage reached device execution"),
        pytest.raises(ValueError, match="16-byte-aligned"),
    ):
        nv_backend.BACKEND.launch_attention(
            prepared.context,
            prepared.query,
            torch.empty(1, 1, 128, 128, dtype=torch.bfloat16),
            target=AcceleratorTarget("cuda", "sm89"),
        )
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


def test_quantized_context_and_query_prep_validation_contracts(monkeypatch) -> None:
    """Validate coarse_scale, key_summary/key_aux, per_query_routes, and non-full-keep layout."""
    # 1. Context creation validates coarse_scale upfront (including per-query-routes mode).
    for ratio in (0.5, 0.0):
        args = _quantized_context_arguments()
        args["ratio_profile"] = SparsePiperConfig((ratio,))._ratio_profile
        extra = (
            {
                "force_block_indices": torch.zeros((2, 1), dtype=torch.int32),
                "force_block_counts": torch.ones((2,), dtype=torch.int32),
            }
            if ratio == 0.0
            else {}
        )
        with pytest.raises(ValueError, match="coarse attention scale"):
            dispatch.prepare_quantized_sparse_piper_context(
                **args,
                coarse_scale=0.0,
                coarse_key_blocks=2,
                backend=nv_backend.BACKEND,
                **extra,
            )

    # 2. Context creation validates key_summary and key_aux once upfront.
    bad_summary_cases: tuple[tuple[dict[str, object], str], ...] = (
        (
            {
                "key_summary": torch.zeros(1, 1, 1, 128),
                "key_aux": torch.zeros(1, 1, 1, 128),
            },
            "contain query and key blocks",
        ),
        (
            {
                "key_summary": torch.zeros(1, 2, 2, 128),
                "key_aux": torch.zeros(1, 2, 2, 128),
            },
            "batch/head/feature",
        ),
        (
            {
                "key_summary": torch.zeros(1, 1, 2, 128, dtype=torch.bfloat16),
                "key_aux": torch.zeros(1, 1, 2, 128, dtype=torch.bfloat16),
            },
            "FP32",
        ),
        (
            {
                "key_summary": torch.zeros(1, 1, 2, 128, device="meta"),
                "key_aux": torch.zeros(1, 1, 2, 128, device="meta"),
            },
            "share a device",
        ),
        (
            {
                "routing_mode": contracts.MEAN_ROUTING,
                "key_aux": torch.zeros(1, 1, 2, 128),
            },
            "block-empty auxiliary summary",
        ),
    )
    for overrides, message in bad_summary_cases:
        args = _quantized_context_arguments()
        args.update(overrides)
        with pytest.raises(ValueError, match=message):
            dispatch.prepare_quantized_sparse_piper_context(**args, backend=nv_backend.BACKEND)

    # 2b. Context creation validates K/V storage, summaries, and budgets with zero tensor ops.
    class _ForbidAllOps(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            raise AssertionError(f"context rejection executed unexpected op {func}")

    for overrides, message in (
        ({"value": torch.zeros(1, 1, 128, 128, dtype=torch.int8)}, "K64,D,64"),
        ({"value_mean": torch.zeros(128, dtype=torch.bfloat16)}, "V mean"),
        (
            {"key_summary": torch.zeros(1, 1, 1, 128), "key_aux": torch.zeros(1, 1, 1, 128)},
            "contain query and key blocks",
        ),
    ):
        args = _quantized_context_arguments()
        args.update(overrides)
        with _ForbidAllOps(), pytest.raises(ValueError, match=message):
            dispatch.prepare_quantized_sparse_piper_context(
                **args,
                coarse_scale=0.125,
                coarse_key_blocks=2,
                backend=nv_backend.BACKEND,
            )

    with FakeTensorMode():
        huge_blocks = 65_537
        huge_seq = huge_blocks * 64
        huge_args = {
            "key": torch.empty((1, 1, huge_seq, 128), dtype=torch.int8),
            "key_scale": torch.empty((1, 1, huge_seq)),
            "key_center": torch.empty((1, 1, huge_blocks, 2, 128), dtype=torch.int8),
            "key_center_scale": torch.empty((1, 1, huge_blocks, 2)),
            "key_summary": torch.empty((1, 1, huge_blocks, 128)),
            "key_aux": torch.empty((1, 1, huge_blocks, 128)),
            "value": torch.empty((1, 1, huge_blocks, 128, 64), dtype=torch.int8),
            "value_scale_multiplier": torch.empty((1, 1, huge_seq)),
            "value_mean": torch.empty((1, 1, huge_blocks, 128), dtype=torch.bfloat16),
            "ratio_profile": SparsePiperConfig((0.5,))._ratio_profile,
            "sparse_key_blocks": huge_blocks,
            "logical_sequence_length": huge_seq,
            "routing_mode": contracts.MINMAX_ROUTING,
        }
        with _ForbidAllOps(), pytest.raises(ValueError, match="65,536"):
            dispatch.prepare_quantized_sparse_piper_context(
                **huge_args,
                coarse_scale=0.125,
                coarse_key_blocks=huge_blocks,
                backend=nv_backend.BACKEND,
            )

    # 3. Query preparation validates query_summary upfront (routed and per-query-routes modes).
    context = dispatch.prepare_quantized_sparse_piper_context(
        **_quantized_context_arguments(),
        backend=nv_backend.BACKEND,
    )
    q = torch.zeros(1, 1, 128, 128, dtype=torch.int8)
    q_scale = torch.ones(1, 1, 128)
    with pytest.raises(ValueError, match="requires query_summary"):
        dispatch.prepare_quantized_sparse_piper_query(
            context, q, q_scale, None, global_block_offset=0
        )
    with pytest.raises(ValueError, match="match Q batch, heads, and blocks"):
        dispatch.prepare_quantized_sparse_piper_query(
            context, q, q_scale, torch.zeros(1, 1, 1, 128), global_block_offset=0
        )

    pqr_args = _quantized_context_arguments()
    pqr_args["ratio_profile"] = SparsePiperConfig((0.0,))._ratio_profile
    force_kw = {
        "force_block_indices": torch.zeros((2, 1), dtype=torch.int32),
        "force_block_counts": torch.ones((2,), dtype=torch.int32),
    }
    pqr_no_coarse = dispatch.prepare_quantized_sparse_piper_context(
        **pqr_args, backend=nv_backend.BACKEND, **force_kw
    )
    prepared_pqr, coarse_pqr = dispatch.prepare_quantized_sparse_piper_query(
        pqr_no_coarse, q, q_scale, None, global_block_offset=0
    )
    assert coarse_pqr is None
    assert prepared_pqr.query.route_counts is not None

    pqr_coarse = dispatch.prepare_quantized_sparse_piper_context(
        **pqr_args,
        coarse_scale=0.125,
        coarse_key_blocks=2,
        backend=nv_backend.BACKEND,
        **force_kw,
    )
    with pytest.raises(ValueError, match="requires query_summary"):
        dispatch.prepare_quantized_sparse_piper_query(
            pqr_coarse, q, q_scale, None, global_block_offset=0
        )

    # 4. Non-full-keep packed_routes_from_sequences rejects mismatched layout before launching.
    mock_cuda_target(monkeypatch, (12, 0))
    with (
        forbid_triton_driver("mismatched route layout must reject before Triton launch"),
        FakeTensorMode(),
    ):
        qkv = torch.empty((1, 1, 128, 128), device="cuda:0", dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="does not match the attention head count"):
            prepare_reference_sparse_attention(
                qkv, qkv, qkv, head_keep_ratios=(0.5, 0.5), sparse_key_blocks=2, scale=128**-0.5
            )


def test_quantized_context_allows_none_summaries_only_for_zero_ratio_without_coarse() -> None:
    """Zero-ratio per-query-routes without coarse residual accept None key summaries."""
    base_args = _quantized_context_arguments()
    pqr_args = {**base_args, "ratio_profile": SparsePiperConfig((0.0,))._ratio_profile}
    force_kw = {
        "force_block_indices": torch.zeros((2, 1), dtype=torch.int32),
        "force_block_counts": torch.ones((2,), dtype=torch.int32),
    }
    ctx = dispatch.prepare_quantized_sparse_piper_context(
        **{**pqr_args, "key_summary": None, "key_aux": None},
        backend=nv_backend.BACKEND,
        **force_kw,
    )
    assert ctx.key_summary is None
    assert ctx.key_aux is None
    q = torch.zeros(1, 1, 128, 128, dtype=torch.int8)
    q_scale = torch.ones(1, 1, 128)
    prepared, coarse = dispatch.prepare_quantized_sparse_piper_query(
        ctx, q, q_scale, None, global_block_offset=0
    )
    assert coarse is None
    assert prepared.query.route_counts is not None

    with pytest.raises(ValueError, match="both be provided or both None"):
        dispatch.prepare_quantized_sparse_piper_context(
            **{**pqr_args, "key_summary": None},
            backend=nv_backend.BACKEND,
            **force_kw,
        )
    with pytest.raises(ValueError, match="requires key_summary and key_aux"):
        dispatch.prepare_quantized_sparse_piper_context(
            **{**base_args, "key_summary": None, "key_aux": None},
            backend=nv_backend.BACKEND,
        )
    with pytest.raises(ValueError, match="requires key_summary and key_aux"):
        dispatch.prepare_quantized_sparse_piper_context(
            **{**pqr_args, "key_summary": None, "key_aux": None},
            coarse_scale=0.125,
            coarse_key_blocks=2,
            backend=nv_backend.BACKEND,
            **force_kw,
        )


@pytest.mark.parametrize("is_amd", [False, True])
@pytest.mark.parametrize("multi_chunk", [False, True])
def test_quantized_query_prep_forwards_context_backend_and_avoids_reprobing(
    monkeypatch, is_amd: bool, multi_chunk: bool
) -> None:
    """Guard CPU minmax fallback, forward context.backend on NVIDIA/AMD, and probe once."""
    base_cls = amd_backend.AmdBackend if is_amd else nv_backend.NvidiaBackend
    cpu_sum = torch.zeros(1, 1, 2, 128)
    assert (
        dispatch.select_minmax_scores(
            cpu_sum,
            cpu_sum,
            cpu_sum,
            backend=amd_backend.BACKEND if is_amd else nv_backend.BACKEND,
        )
        is None
    )

    if is_amd:
        monkeypatch.setattr(sys, "platform", "linux")
        mock_rocm_target(monkeypatch, "gfx1201")
    else:
        mock_cuda_target(monkeypatch, (12, 0))

    plan_calls: list[contracts.MinmaxScoreInputs] = []

    class _RecordingBackend(base_cls):
        def plan_minmax_score(
            self,
            target: AcceleratorTarget,
            inputs: contracts.MinmaxScoreInputs,
        ) -> contracts.MinmaxScorePlan | None:
            plan_calls.append(inputs)
            return None

    heads, kv_heads, q_blocks, k_blocks = (32, 8, 1024, 512) if multi_chunk else (1, 1, 2, 2)
    total_blocks = max(q_blocks, k_blocks)
    storage = total_blocks * 64
    with forbid_triton_driver("mocked routing must not launch Triton"), FakeTensorMode():
        gpu_context = dispatch.prepare_quantized_sparse_piper_context(
            torch.empty((1, kv_heads, storage, 128), device="cuda:0", dtype=torch.int8),
            torch.empty((1, kv_heads, storage), device="cuda:0"),
            torch.empty((1, kv_heads, total_blocks, 2, 128), device="cuda:0", dtype=torch.int8),
            torch.empty((1, kv_heads, total_blocks, 2), device="cuda:0"),
            torch.empty((1, kv_heads, k_blocks, 128), device="cuda:0"),
            torch.empty((1, kv_heads, k_blocks, 128), device="cuda:0"),
            torch.empty((1, kv_heads, total_blocks, 128, 64), device="cuda:0", dtype=torch.int8),
            torch.empty((1, kv_heads, storage), device="cuda:0"),
            torch.empty((1, kv_heads, total_blocks, 128), device="cuda:0", dtype=torch.bfloat16),
            SparsePiperConfig((1.0,) * heads)._ratio_profile,
            k_blocks,
            storage,
            contracts.MINMAX_ROUTING,
            coarse_scale=0.125,
            coarse_key_blocks=k_blocks,
            backend=_RecordingBackend(),
        )
        _, coarse_output = dispatch.prepare_quantized_sparse_piper_query(
            gpu_context,
            torch.empty((1, heads, q_blocks * 64, 128), device="cuda:0", dtype=torch.int8),
            torch.empty((1, heads, q_blocks * 64), device="cuda:0"),
            torch.empty((1, heads, q_blocks, 128), device="cuda:0"),
            global_block_offset=0,
        )
    assert coarse_output is not None
    assert len(plan_calls) == 1


@pytest.mark.gpu
@pytest.mark.skipif(not sparse_piper_native_available(), reason="requires native sparse attention")
@pytest.mark.parametrize(("q_blocks", "expected_probes"), [(256, 2), (260, 3)])
def test_native_multi_chunk_score_chunks_reuses_full_chunk_plan(
    q_blocks: int, expected_probes: int
) -> None:
    """Native multi-chunk minmax scoring probes once for full chunks and once for a ragged tail."""
    device = torch.device("cuda", 0)
    base_backend = dispatch.require_attention_backend(
        torch.empty((1, 1, 64, 128), device=device, dtype=torch.bfloat16)
    )
    plan_calls: list[contracts.MinmaxScoreInputs] = []

    class _NativeRecordingBackend(type(base_backend)):  # type: ignore[misc]
        def plan_minmax_score(
            self,
            target: AcceleratorTarget,
            inputs: contracts.MinmaxScoreInputs,
        ) -> contracts.MinmaxScorePlan | None:
            plan_calls.append(inputs)
            return super().plan_minmax_score(target, inputs)

    heads, kv_heads, k_blocks = 32, 8, 8048
    storage = k_blocks * 64
    ctx = dispatch.prepare_quantized_sparse_piper_context(
        torch.empty((1, kv_heads, storage, 128), device=device, dtype=torch.int8),
        torch.empty((1, kv_heads, storage), device=device),
        torch.empty((1, kv_heads, k_blocks, 2, 128), device=device, dtype=torch.int8),
        torch.empty((1, kv_heads, k_blocks, 2), device=device),
        torch.randn((1, kv_heads, k_blocks, 128), device=device),
        torch.randn((1, kv_heads, k_blocks, 128), device=device),
        torch.empty((1, kv_heads, k_blocks, 128, 64), device=device, dtype=torch.int8),
        torch.empty((1, kv_heads, storage), device=device),
        torch.empty((1, kv_heads, k_blocks, 128), device=device, dtype=torch.bfloat16),
        SparsePiperConfig((0.125,) * heads)._ratio_profile,
        k_blocks,
        storage,
        contracts.MINMAX_ROUTING,
        backend=_NativeRecordingBackend(),
    )
    prepared, _ = dispatch.prepare_quantized_sparse_piper_query(
        ctx,
        torch.empty((1, heads, q_blocks * 64, 128), device=device, dtype=torch.int8),
        torch.empty((1, heads, q_blocks * 64), device=device),
        torch.randn((1, heads, q_blocks, 128), device=device),
        global_block_offset=0,
    )
    assert prepared.query.routes is not None
    assert len(plan_calls) == expected_probes
