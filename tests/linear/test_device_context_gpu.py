"""Device and stream integration tests requiring the optional linear dependencies."""

import pytest
import torch

from piper_kernels._triton import runtime
from piper_kernels.attention import piper_attention
from piper_kernels.ops._linear.convrot.int8 import (
    _generic,
    dispatch,
)
from piper_kernels.weights import ConvRotInt8Tensor

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm"),
]


@pytest.fixture(params=[0, 1], ids=["current-gpu", "noncurrent-gpu"])
def execution_device(request):
    if torch.cuda.device_count() <= request.param:
        pytest.skip("requires a second GPU")
    device = torch.device("cuda", request.param)
    if not runtime.supports_device(device):
        pytest.skip("requires a supported Triton device")
    return device


@pytest.mark.parametrize("operation", ["prepare", "add", "addmm", "paired_projection"])
def test_operations_use_operand_device_and_its_current_stream(execution_device, operation):
    with torch.cuda.device(0):
        original_stream = torch.cuda.current_stream(execution_device)
        stream = torch.cuda.Stream(device=execution_device)
        with torch.cuda.stream(stream):
            value = torch.randn((129, 256), device=execution_device, dtype=torch.bfloat16)
            qdata, scale = _generic.prepare_input(value, 256)
            update = torch.randn_like(value) * 0.01 if operation == "add" else None
            mat1, mat2 = (
                (value[:, :16].contiguous(), value[:16].contiguous())
                if operation == "addmm"
                else (None, None)
            )
            backend = (
                dispatch.select_linear_backend(value) if operation == "paired_projection" else None
            )
            if operation == "paired_projection" and backend is None:
                pytest.skip("requires a tuned INT8 matrix backend")

            def run():
                if operation == "prepare":
                    return _generic.prepare_input(value, 256)
                if operation in ("add", "addmm"):
                    output, output_scale = qdata.clone(), scale.clone()
                    weight = ConvRotInt8Tensor.from_quantized(
                        output,
                        output_scale,
                        group_size=256,
                        logical_dtype=value.dtype,
                    )
                    if operation == "add":
                        assert update is not None
                        weight.add_(update, beta=1.0, alpha=0.5)
                    else:
                        assert mat1 is not None
                        assert mat2 is not None
                        weight.addmm_(mat1, mat2, beta=1.0, alpha=0.5)
                    return output, output_scale
                assert backend is not None
                prepared = backend.prepare_input(value, 256)
                # Exercise paired projection, row tails, and caller-owned strided output.
                storage = torch.full((129, 260), 7.0, device=execution_device)
                output = storage[:, 1:259]
                result = backend.linear_prepared(
                    *prepared,
                    qdata,
                    scale,
                    None,
                    torch.float32,
                    out=output,
                    second_projection=(qdata, scale, None),
                )
                assert result is output
                return (storage,)

            expected = run()
            with torch.cuda.device(0):
                caller_stream = torch.cuda.current_stream()
                actual = run()
                assert torch.cuda.current_device() == 0
                assert torch.cuda.current_stream() == caller_stream
                assert torch.cuda.current_stream(execution_device) == stream
            stream.synchronize()
            for result, reference in zip(actual, expected, strict=True):
                torch.testing.assert_close(result, reference, rtol=0, atol=0)
            if operation == "paired_projection":
                assert (actual[0][:, [0, -1]] == 7).all()
        assert torch.cuda.current_device() == 0
        assert torch.cuda.current_stream(execution_device) == original_stream


def test_nvidia_attention_uses_operand_context(execution_device):
    if torch.version.hip is not None or torch.cuda.get_device_capability(execution_device) != (
        12,
        0,
    ):
        pytest.skip("requires NVIDIA SM120")
    with torch.cuda.device(0):
        original_stream = torch.cuda.current_stream(execution_device)
        stream = torch.cuda.Stream(device=execution_device)
        with torch.cuda.stream(stream):
            value = torch.randn(1, 258, 2, 128, device=execution_device, dtype=torch.bfloat16)
            key, query = torch.randn_like(value), torch.randn_like(value)

            def run():
                return (piper_attention(query, key, value, scale=128**-0.5, is_causal=False),)

            expected = run()
            with torch.cuda.device(0):
                caller_stream = torch.cuda.current_stream()
                actual = run()
                assert torch.cuda.current_device() == 0
                assert torch.cuda.current_stream() == caller_stream
                assert torch.cuda.current_stream(execution_device) == stream
            stream.synchronize()
            for result, reference in zip(actual, expected, strict=True):
                torch.testing.assert_close(result.float(), reference.float(), rtol=0, atol=0)
        assert torch.cuda.current_device() == 0
        assert torch.cuda.current_stream(execution_device) == original_stream


def test_execution_exception_restores_caller_device_and_stream(execution_device):
    def fail():
        assert torch.cuda.current_device() == execution_device.index
        raise RuntimeError("execution failed")

    with torch.cuda.device(0):
        caller_stream = torch.cuda.current_stream()
        target_stream = torch.cuda.current_stream(execution_device)
        with (
            pytest.raises(RuntimeError, match="execution failed"),
            runtime.device_context(execution_device),
        ):
            fail()
        assert torch.cuda.current_device() == 0
        assert torch.cuda.current_stream() == caller_stream
        assert torch.cuda.current_stream(execution_device) == target_stream
