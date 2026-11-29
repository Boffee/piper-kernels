"""Quantized dense Q keeps metadata validation and native attention semantics."""

import sys
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from unittest.mock import Mock

import pytest
import torch
from _accelerators import forbid_device_probes, forbid_triton_driver, mock_cuda_target
from _compile_capture import TargetCapturePass
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
from torch.utils._python_dispatch import TorchDispatchMode

from piper_kernels import piper_attention
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention.kernels.qk_quantization.int8.sage import triton as qk_quantization
from piper_kernels.attention.piper_attention import _backend
from piper_kernels.attention.piper_attention import _quantized_dispatch as dispatch
from piper_kernels.attention.piper_attention._nvidia import policy as nvidia_policy
from piper_kernels.attention.piper_attention._nvidia import triton as nvidia


class _NoTensorOperations(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.piper_kernels.piper_attention_from_quantized_query.default:
            return func(*args, **(kwargs or {}))
        raise AssertionError(f"metadata validation performed {func}")


class _OutputAllocationOnly(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.allocations = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        assert func in (
            torch.ops.aten.empty.memory_format,
            torch.ops.aten.empty_like.default,
            torch.ops.aten.new_empty.default,
        ), f"fake execution performed {func}"
        self.allocations.append(func)
        return func(*args, **(kwargs or {}))


def _inputs(
    *,
    device="meta",
    dtype=torch.bfloat16,
    query_length=65,
    key_length=97,
    batch=2,
    heads=6,
    kv_heads=2,
    head_dim=64,
    causal=False,
    granularity="per_warp",
):
    storage = ((query_length + 63) // 64) * 64
    scales = storage if granularity == "per_thread" else storage // 32
    query = torch.empty((batch, heads, storage, head_dim), device=device, dtype=torch.int8)
    scale = torch.empty((batch, heads, scales), device=device, dtype=torch.float32)
    # Floating K/V retain projection-style outer strides.
    key = torch.empty((batch, key_length, kv_heads, head_dim), device=device, dtype=dtype)
    key = key.transpose(1, 2)
    value = torch.empty_like(key)
    return [query, scale, key, value, query_length, causal]


@contextmanager
def _forbid_runtime(monkeypatch):
    forbidden = Mock(side_effect=AssertionError("metadata path entered native execution"))
    forbid_device_probes(monkeypatch, "metadata path entered native execution")
    monkeypatch.setattr(qk_quantization, "prepare_query", forbidden)
    monkeypatch.setattr(torch.cuda, "synchronize", forbidden)
    with forbid_triton_driver("metadata path entered native execution"):
        yield


@pytest.mark.parametrize("device", ["cpu", "meta", "cuda:0"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("granularity", ["per_warp", "per_thread"])
def test_metadata_validation_accepts_ragged_gqa_without_tensor_operations(
    monkeypatch, device, dtype, causal, granularity
):
    with FakeTensorMode() if device == "cuda:0" else nullcontext():
        operands = _inputs(
            device=device,
            dtype=dtype,
            key_length=65 if causal else 97,
            causal=causal,
            granularity=granularity,
        )
    with _forbid_runtime(monkeypatch), _NoTensorOperations():
        assert dispatch._validate_quantized_query(*operands) == (2, 6, 65, 64)
    with FakeTensorMode() if device != "meta" else nullcontext():
        fake_operands = _inputs(
            device=device,
            dtype=dtype,
            key_length=65 if causal else 97,
            causal=causal,
            granularity=granularity,
        )
        with _forbid_runtime(monkeypatch):
            output = torch.ops.piper_kernels.piper_attention_from_quantized_query.default(
                *fake_operands
            )
    assert output.shape == (2, 6, 65, 64)


@pytest.mark.parametrize("device", ["cpu", "meta", "cuda:0"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("batch", [0, 2])
def test_fake_impl_only_allocates_logical_output(monkeypatch, device, dtype, batch):
    with FakeTensorMode() if device == "cuda:0" else nullcontext():
        operands = _inputs(device=device, dtype=dtype, batch=batch)
        with _forbid_runtime(monkeypatch), _OutputAllocationOnly() as operations:
            output = dispatch._piper_attention_from_quantized_query_fake(*operands)
    assert len(operations.allocations) == 1
    assert output.shape == (batch, 6, 65, 64)
    assert output.dtype is dtype
    assert output.device == operands[0].device
    assert output.is_contiguous()


def test_registered_fake_boundary_does_not_select_or_prepare_a_backend(monkeypatch):
    with FakeTensorMode():
        operands = _inputs(device="cuda:0")
        with _forbid_runtime(monkeypatch):
            output = torch.ops.piper_kernels.piper_attention_from_quantized_query.default(*operands)
    assert isinstance(output, FakeTensor)
    assert output.shape == (2, 6, 65, 64)
    assert output.dtype is torch.bfloat16
    assert output.is_contiguous()


@pytest.mark.parametrize("scale_value", [0.0, -1.0, float("nan"), float("inf")])
def test_scale_contents_are_caller_preconditions(monkeypatch, scale_value):
    operands = _inputs(device="cpu")
    operands[1].fill_(scale_value)
    with _forbid_runtime(monkeypatch), _OutputAllocationOnly() as operations:
        output = dispatch._piper_attention_from_quantized_query_fake(*operands)
    assert len(operations.allocations) == 1
    assert output.shape == (2, 6, 65, 64)


@pytest.mark.parametrize(
    "invalid",
    [
        "query_rank",
        "query_dtype",
        "query_stride",
        "query_layout",
        "query_storage_short",
        "query_storage_extra",
        "scale_rank",
        "scale_dtype",
        "scale_shape",
        "scale_stride",
        "scale_device",
        "key_rank",
        "key_dtype",
        "key_feature_stride",
        "key_layout",
        "value_shape",
        "value_dtype",
        "value_device",
        "batch",
        "head_dim",
        "unsupported_head_dim",
        "query_heads_per_kv_head",
        "empty_query_heads",
        "empty_kv_heads",
        "empty_keys",
        "causal_length",
    ],
)
def test_malformed_metadata_rejected_before_device_or_tensor_operations(  # noqa: PLR0912, PLR0915
    monkeypatch, invalid
):
    operands = _inputs()
    query, scale, key, value, *_ = operands
    with torch.device("meta"):
        if invalid == "query_rank":
            operands[0] = query[0]
        elif invalid == "query_dtype":
            operands[0] = query.to(torch.uint8)
        elif invalid == "query_stride":
            operands[0] = torch.empty((2, 128, 6, 64), dtype=torch.int8).transpose(1, 2)
        elif invalid == "query_layout":
            operands[0] = torch.empty(query.shape, dtype=query.dtype, layout=torch.sparse_coo)
        elif invalid == "query_storage_short":
            operands[0] = torch.empty((2, 6, 64, 64), dtype=torch.int8)
        elif invalid == "query_storage_extra":
            operands[0] = torch.empty((2, 6, 192, 64), dtype=torch.int8)
            operands[1] = torch.empty((2, 6, 6), dtype=torch.float32)
        elif invalid == "scale_rank":
            operands[1] = scale[0]
        elif invalid == "scale_dtype":
            operands[1] = scale.to(torch.float16)
        elif invalid == "scale_shape":
            operands[1] = torch.empty((2, 6, 3))
        elif invalid == "scale_stride":
            operands[1] = torch.empty((2, 6, 8))[..., ::2]
        elif invalid == "scale_device":
            operands[1] = torch.empty(scale.shape, device="cpu")
        elif invalid == "key_rank":
            operands[2] = key[0]
        elif invalid == "key_dtype":
            operands[2] = key.to(torch.float32)
            operands[3] = value.to(torch.float32)
        elif invalid == "key_feature_stride":
            operands[2] = torch.empty((2, 2, 97, 128), dtype=key.dtype)[..., ::2]
        elif invalid == "key_layout":
            operands[2] = torch.empty(key.shape, dtype=key.dtype, layout=torch.sparse_coo)
        elif invalid == "value_shape":
            operands[3] = value[:, :, :-1]
        elif invalid == "value_dtype":
            operands[3] = value.to(torch.float16)
        elif invalid == "value_device":
            operands[3] = torch.empty(value.shape, device="cpu", dtype=value.dtype)
        elif invalid == "batch":
            operands[2] = key[:1]
            operands[3] = value[:1]
        elif invalid == "head_dim":
            operands[2] = torch.empty((2, 2, 97, 128), dtype=key.dtype)
            operands[3] = torch.empty_like(operands[2])
        elif invalid == "unsupported_head_dim":
            operands = _inputs(head_dim=32)
        elif invalid == "query_heads_per_kv_head":
            operands = _inputs(heads=5)
        elif invalid == "empty_query_heads":
            operands = _inputs(heads=0)
        elif invalid == "empty_kv_heads":
            operands = _inputs(kv_heads=0)
        elif invalid == "empty_keys":
            operands = _inputs(key_length=0)
        elif invalid == "causal_length":
            operands[-1] = True
    with (
        _forbid_runtime(monkeypatch),
        _NoTensorOperations(),
        pytest.raises((ValueError, TypeError)),
    ):
        torch.ops.piper_kernels.piper_attention_from_quantized_query.default(*operands)


@pytest.mark.parametrize("query_length", [0, -1, 129, True, 65.0])
def test_invalid_logical_length_rejected_without_tensor_operations(monkeypatch, query_length):
    operands = _inputs()
    operands[-2] = query_length
    with (
        _forbid_runtime(monkeypatch),
        _NoTensorOperations(),
        pytest.raises((ValueError, TypeError, RuntimeError)),
    ):
        torch.ops.piper_kernels.piper_attention_from_quantized_query.default(*operands)


@pytest.mark.parametrize("operand", [1, 2, 3])
def test_gradient_flags_follow_inference_contract(monkeypatch, operand):
    operands = _inputs()
    operands[operand].requires_grad_(True)
    with _forbid_runtime(monkeypatch):
        with _NoTensorOperations(), pytest.raises(RuntimeError, match="inference"):
            dispatch._validate_quantized_query(*operands)
        with torch.no_grad(), _NoTensorOperations():
            assert dispatch._validate_quantized_query(*operands) == (2, 6, 65, 64)


@pytest.mark.parametrize("architecture", ["sm80", "sm89", "sm90", "sm100", "sm120", "sm121"])
def test_native_quantized_query_target_gate(architecture):
    assert dispatch.supports_quantized_query(AcceleratorTarget("cuda", architecture)) is (
        architecture in ("sm89", "sm120", "sm121")
    )


@pytest.mark.parametrize(
    ("target", "granularity"),
    [
        (AcceleratorTarget("cuda", "sm89"), "per_thread"),
        (AcceleratorTarget("cuda", "sm120"), "per_warp"),
        (AcceleratorTarget("cuda", "sm121"), "per_warp"),
        (AcceleratorTarget("hip", "gfx1201"), "per_warp"),
    ],
)
def test_select_qk_quantization_follows_the_target_plans(target, granularity):
    assert dispatch.select_qk_quantization(target) == granularity
    if target.is_nvidia_cuda:
        plan = nvidia_policy.select_execution_plan(
            target, head_dim=64, is_causal=False, query_length=65
        )
        assert plan.grouped_qk is (granularity == "per_warp")


@pytest.mark.parametrize("architecture", ["gfx1200", "gfx1201", "gfx1100", "gfx942"])
@pytest.mark.parametrize("platform", ["linux", "win32", "darwin"])
def test_native_amd_target_gate(monkeypatch, architecture, platform):
    monkeypatch.setattr(sys, "platform", platform)
    target = AcceleratorTarget("hip", architecture)
    expected = platform in ("linux", "win32") and architecture in ("gfx1200", "gfx1201")
    assert dispatch.supports_quantized_query(target) is expected
    assert dispatch.supports_quantized_query(target) is _backend.supports_amd_target(target)


_CUDA_CAPABILITIES = {
    "sm80": (8, 0),
    "sm89": (8, 9),
    "sm90": (9, 0),
    "sm100": (10, 0),
    "sm120": (12, 0),
}


@pytest.mark.parametrize("architecture", ["sm80", "sm90", "sm100"])
def test_unsupported_native_target_fails_before_kv_preparation(monkeypatch, architecture):
    with FakeTensorMode():
        operands = _inputs(device="cuda:0")
    with _forbid_runtime(monkeypatch):
        mock_cuda_target(monkeypatch, _CUDA_CAPABILITIES[architecture])
        with _NoTensorOperations(), pytest.raises(RuntimeError):
            dispatch._piper_attention_from_quantized_query_op._init_fn(*operands)


@pytest.mark.parametrize(
    ("architecture", "granularity"), [("sm89", "per_warp"), ("sm120", "per_thread")]
)
def test_mismatched_scale_granularity_fails_before_kv_preparation(
    monkeypatch, architecture, granularity
):
    with FakeTensorMode():
        operands = _inputs(device="cuda:0", granularity=granularity)
    with _forbid_runtime(monkeypatch):
        mock_cuda_target(monkeypatch, _CUDA_CAPABILITIES[architecture])
        with (
            _NoTensorOperations(),
            pytest.raises(RuntimeError, match=f"{granularity} Q/K scales are unavailable"),
        ):
            dispatch._piper_attention_from_quantized_query_op._init_fn(*operands)


def test_empty_batch_returns_output_without_a_backend_probe(monkeypatch):
    with _forbid_runtime(monkeypatch):
        cpu_output = torch.ops.piper_kernels.piper_attention_from_quantized_query.default(
            *_inputs(device="cpu", batch=0)
        )
        assert cpu_output.shape == (0, 6, 65, 64)
        assert cpu_output.dtype is torch.bfloat16
        assert cpu_output.is_contiguous()

        with FakeTensorMode():
            cuda_operands = _inputs(device="cuda:0", batch=0)
            cuda_output = dispatch._piper_attention_from_quantized_query_op._init_fn(*cuda_operands)
    assert cuda_output.shape == (0, 6, 65, 64)
    assert cuda_output.dtype is torch.bfloat16
    assert cuda_output.device == cuda_operands[0].device
    assert cuda_output.is_contiguous()


def _native_available():
    return torch.cuda.is_available() and dispatch.supports_quantized_query(
        AcceleratorTarget.from_device(torch.device("cuda"))
    )


_native_only = pytest.mark.skipif(
    not _native_available(), reason="requires native quantized-Q Piper"
)


def _granularity():
    return dispatch.select_qk_quantization(AcceleratorTarget.from_device(torch.device("cuda")))


def _quantized_query(query, scale, granularity=None):
    return qk_quantization.prepare_query(
        query,
        scale,
        grouped=(granularity or _granularity()) == "per_warp",
        storage_query_length=((query.shape[2] + 63) // 64) * 64,
    )


@pytest.mark.gpu
@_native_only
@pytest.mark.parametrize("query_length", [1, 31, 63, 64, 65, 127, 128, 193])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_native_quantized_query_matches_regular_dense_attention(
    query_length, head_dim, causal, dtype
):
    torch.manual_seed(617 + query_length)
    query = torch.randn(2, query_length, 6, head_dim, device="cuda", dtype=dtype).transpose(1, 2)
    key = torch.randn(
        2, query_length if causal else query_length + 17, 2, head_dim, device="cuda", dtype=dtype
    ).transpose(1, 2)
    value = torch.randn_like(key)
    scale = 0.17
    with torch.no_grad():
        query_int8, query_scale = _quantized_query(query, scale)
        actual = torch.ops.piper_kernels.piper_attention_from_quantized_query.default(
            query_int8, query_scale, key, value, query_length, causal
        )
        expected = piper_attention(query, key, value, scale=scale, is_causal=causal)
    assert actual.shape == query.shape
    assert actual.dtype is dtype
    assert actual.is_contiguous()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.gpu
@_native_only
@pytest.mark.parametrize("query_length", [1023, 1024, 1025])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_causal_d128_quantized_storage_across_descriptor_threshold(query_length, dtype):
    torch.manual_seed(620 + query_length)
    query = torch.randn(2, 6, query_length, 128, device="cuda", dtype=dtype)
    key = torch.randn(2, 2, query_length, 128, device="cuda", dtype=dtype)
    value = torch.randn_like(key)
    with torch.no_grad():
        query_int8, query_scale = _quantized_query(query, 128**-0.5)
        actual = torch.ops.piper_kernels.piper_attention_from_quantized_query.default(
            query_int8, query_scale, key, value, query_length, True
        )
        expected = piper_attention(query, key, value, is_causal=True)
    assert actual.shape == query.shape
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.gpu
@_native_only
def test_native_query_padding_does_not_contribute_to_real_rows():
    torch.manual_seed(618)
    query = torch.randn(2, 6, 65, 128, device="cuda", dtype=torch.bfloat16)
    key = torch.randn(2, 2, 97, 128, device="cuda", dtype=query.dtype)
    value = torch.randn_like(key)
    query_int8, query_scale = _quantized_query(query, 128**-0.5)
    expected = torch.ops.piper_kernels.piper_attention_from_quantized_query.default(
        query_int8, query_scale, key, value, 65, False
    )
    query_int8[:, :, 65:].fill_(127)
    query_scale[:, :, 65 if _granularity() == "per_thread" else 3 :].fill_(float("nan"))
    actual = torch.ops.piper_kernels.piper_attention_from_quantized_query.default(
        query_int8, query_scale, key, value, 65, False
    )
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.gpu
@_native_only
@pytest.mark.parametrize("causal", [False, True])
def test_quantized_boundary_reuses_one_dynamic_fullgraph(causal):
    torch._dynamo.reset()
    capture = TargetCapturePass()

    def attention(query, scale, key, value, query_length):
        return torch.ops.piper_kernels.piper_attention_from_quantized_query.default(
            query, scale, key, value, query_length, causal
        )

    compiled = torch.compile(
        attention, fullgraph=True, dynamic=True, options={"post_grad_custom_pre_pass": capture}
    )
    with torch.inference_mode():
        for query_length in (65, 129, 1025):
            query = torch.randn(2, 6, query_length, 64, device="cuda", dtype=torch.bfloat16)
            key = torch.randn(
                2,
                2,
                query_length if causal else query_length + 17,
                64,
                device="cuda",
                dtype=query.dtype,
            )
            value = torch.randn_like(key)
            query_int8, query_scale = _quantized_query(query, 0.125)
            actual = compiled(query_int8, query_scale, key, value, query_length)
            expected = piper_attention(query, key, value, scale=0.125, is_causal=causal)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert capture.calls == 1


@pytest.mark.gpu
@_native_only
@pytest.mark.parametrize("causal", [False, True])
def test_quantized_boundary_graph_capture_recomputes_live_kv_and_query(causal):
    torch.manual_seed(619)
    query = torch.randn(2, 6, 65, 128, device="cuda", dtype=torch.bfloat16)
    key = torch.randn(2, 2, 65 if causal else 97, 128, device="cuda", dtype=query.dtype)
    value = torch.randn_like(key)
    query_int8, query_scale = _quantized_query(query, 128**-0.5)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())

    def run():
        return torch.ops.piper_kernels.piper_attention_from_quantized_query.default(
            query_int8, query_scale, key, value, 65, causal
        )

    with torch.cuda.stream(stream):
        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            actual = run()
        query_int8.zero_()
        key.mul_(0.5).add_(1)
        value.mul_(0.25).add_(3)
        graph.replay()
        expected = run()
    stream.synchronize()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def _pad_keys(metadata, storage):
    padded = metadata.new_zeros((*metadata.shape[:2], storage))
    padded[:, :, : metadata.shape[2]] = metadata
    return padded


@pytest.mark.gpu
@pytest.mark.skipif(
    not torch.cuda.is_available()
    or not AcceleratorTarget.from_device(torch.device("cuda")).cuda_capability_at_least(8),
    reason="requires NVIDIA SM80 or newer",
)
@pytest.mark.parametrize("query_length", [65, 320, 1089])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("causal", [False, True])
def test_sm89_native_contract_matches_regular_gluon_attention(query_length, head_dim, causal):
    # Q64-padded storage under Q128 tiles and K64-padded K/V metadata must
    # reproduce the regular SM89 Gluon path bit for bit on any NVIDIA device.
    torch.manual_seed(631 + query_length + head_dim)
    key_length = query_length if causal else query_length + 38
    query = torch.randn(2, 6, query_length, head_dim, device="cuda", dtype=torch.bfloat16)
    key = torch.randn(2, 2, key_length, head_dim, device="cuda", dtype=query.dtype)
    value = torch.randn_like(key)
    lengths = {"head_dim": head_dim, "is_causal": causal, "query_length": query_length}
    target = AcceleratorTarget("cuda", "sm89")
    regular = nvidia_policy.select_execution_plan(target, key_length=key_length, **lengths)
    quantized = nvidia_policy.select_execution_plan(
        target, key_length=key_length, quantized_query=True, **lengths
    )
    scale = head_dim**-0.5
    with torch.no_grad():
        expected = nvidia._run_piper_attention(
            query, key, value, scale, causal, execution_plan=regular
        )
        context = nvidia._prepare_piper_context(
            key, value, is_causal=causal, execution_plan=regular
        )
        assert isinstance(context.key, torch.Tensor)
        storage = context.key.shape[2]
        native = replace(
            context,
            key_scale=_pad_keys(context.key_scale, storage),
            value_scale_multiplier=_pad_keys(context.value_scale_multiplier, storage),
            execution_plan=quantized,
            padded_kv=True,
        )
        query_int8, query_scale = _quantized_query(query, scale, "per_thread")
        actual = dispatch.launch_quantized_attention_into(
            native, query_int8, query_scale, torch.empty_like(query)
        )
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
