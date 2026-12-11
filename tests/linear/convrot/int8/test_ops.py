"""Shared custom ops dispatch eagerly and under torch.compile."""

import pytest
import torch
import triton
from _accelerators import (
    convrot_int8_w8a8_available,
    ensure_convrot_int8_linear_ops,
    forbid_device_probes,
    forbid_triton_driver,
    mock_cuda_target,
    mock_triton_driver,
)
from _compile_capture import TargetCapturePass
from _oracles import apply_activation
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.nn import functional as F  # noqa: N812

from piper_kernels.ops import linear_projections
from piper_kernels.ops._linear.convrot.int8 import (
    _functional,
    _ops,
    dispatch,
    reference,
)
from piper_kernels.weights import ConvRotInt8Tensor


class _RecordingBackend:
    """A CPU test implementation using the existing quantized reference contract."""

    def __init__(self):
        self.calls = []

    def linear(  # noqa: PLR0913
        self,
        value,
        weight_qdata,
        weight_scale,
        bias,
        group_size,
        activation_fn=None,
        input_scale=None,
        *,
        up_first=False,
        gate_bound=None,
        up_bound=None,
        gate_alpha=None,
        up_bias=None,
    ):
        self.calls.append("linear")
        return reference.linear(
            value,
            weight_qdata,
            weight_scale,
            group_size,
            bias,
            activation_fn=activation_fn,
            input_scale=input_scale,
            up_first=up_first,
            gate_bound=gate_bound,
            up_bound=up_bound,
            gate_alpha=gate_alpha,
            up_bias=up_bias,
        )

    def prepare_input(
        self,
        value,
        group_size,
        activation_fn=None,
        input_scale=None,
        *,
        up_first=False,
        gate_bound=None,
        up_bound=None,
        gate_alpha=None,
        up_bias=None,
        out=None,
    ):
        del gate_bound, up_bound, gate_alpha, up_bias
        self.calls.append("prepare")
        prepared = reference.prepare_input(
            apply_activation(value, activation_fn, up_first=up_first), group_size, input_scale
        )
        if out is None:
            return prepared
        for output, prepared_value in zip(out, prepared, strict=True):
            output.copy_(prepared_value)
        return out

    def linear_prepared(
        self,
        input_qdata,
        input_scale,
        weight_qdata,
        weight_scale,
        bias,
        logical_dtype,
        *,
        out=None,
        second_projection=None,
    ):
        self.calls.append("project")
        result = reference.linear_prepared(
            input_qdata, input_scale, weight_qdata, weight_scale, logical_dtype, bias
        )
        if second_projection is not None:
            weight, scale, second_bias = second_projection
            second = reference.linear_prepared(
                input_qdata, input_scale, weight, scale, logical_dtype, second_bias
            )
            result = torch.cat((result, second), dim=-1)
        if out is None:
            return result
        out.copy_(result)
        return out


def _operands(
    *,
    rows: int = 2,
    width: int = 32,
    outputs: int = 7,
    group_size: int = 16,
    dtype: torch.dtype = torch.float32,
    device: str = "cpu",
):
    generator = torch.Generator(device=device).manual_seed(83)
    value = torch.randn(rows, 3, width, generator=generator, dtype=dtype, device=device)
    qdata = torch.randint(
        -127, 128, (outputs, width), dtype=torch.int8, generator=generator, device=device
    )
    scale = torch.rand(outputs, 1, generator=generator, device=device) * 0.01
    bias = torch.randn(outputs, generator=generator, dtype=dtype, device=device)
    return (
        value,
        ConvRotInt8Tensor.from_quantized(qdata, scale, group_size=group_size, logical_dtype=dtype),
        bias,
    )


@pytest.mark.parametrize("activation_fn", [None, "gelu_tanh", "swiglu"])
@pytest.mark.parametrize(
    ("device", "width", "group_size", "dtype"),
    [
        pytest.param(
            "cuda",
            256,
            256,
            torch.bfloat16,
            marks=[
                pytest.mark.gpu,
                pytest.mark.skipif(
                    not convrot_int8_w8a8_available(), reason="requires INT8 linear backend"
                ),
            ],
        ),
    ],
)
def test_eager_validated_linear_uses_shared_op(
    monkeypatch, activation_fn, device, width, group_size, dtype
):
    value, weight, bias = _operands(
        rows=8,
        width=width,
        outputs=64,
        group_size=group_size,
        dtype=dtype,
        device=device,
    )
    if activation_fn == "swiglu":
        value = torch.cat((value, value / 2), dim=-1)

    launched: list[str] = []
    monkeypatch.setattr(
        triton.knobs.runtime,
        "launch_enter_hook",
        lambda metadata: launched.append(metadata.get()["name"]),
    )

    (actual,) = linear_projections(value, [(weight, bias)], activation_fn=activation_fn)
    expected = reference.linear(
        value, weight.qdata, weight.scale, group_size, bias, activation_fn=activation_fn
    )

    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
    assert launched


@pytest.mark.parametrize("activation_fn", [None, "gelu_tanh", "swiglu"])
def test_convrot_int8_linear_rejects_cpu(activation_fn):
    value, weight, bias = _operands(rows=2, width=32, outputs=7, group_size=16)
    if activation_fn == "swiglu":
        value = torch.cat((value, value / 2), dim=-1)
    with pytest.raises(ValueError, match="require a supported CUDA or ROCm GPU"):
        linear_projections(value, [(weight, bias)], activation_fn=activation_fn)


@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_linear_storage_entrypoint_rejects_convolution_weights(device):
    qdata = torch.empty(2, 3, 3, 3, 64, dtype=torch.int8, device=device)
    scale = torch.ones(2, 1, device=device)
    weight = ConvRotInt8Tensor.from_quantized(qdata, scale, group_size=64)
    with pytest.raises(NotImplementedError, match="2-D"):
        F.linear(torch.empty(1, 3, device=device), weight)
    with pytest.raises(ValueError, match="requires 2-D qdata"):
        _functional.linear(torch.empty(1, 3, device=device), qdata, scale, torch.float32, 64)


def test_compiled_prepared_linear_resolves_backend_at_execution(monkeypatch):
    selected = [_RecordingBackend()]
    monkeypatch.setattr(dispatch, "select_linear_backend", lambda value: selected[0])
    value, weight, bias = _operands()

    def two_projections(x, w_qdata, w_scale, bias):
        qdata, row_scales = _ops.prepare_input(x, 16)
        return (
            _ops.linear_prepared(qdata, row_scales, w_qdata, w_scale, bias, x.dtype),
            _ops.linear_prepared(qdata, row_scales, w_qdata[:5], w_scale[:5], None, x.dtype),
        )

    capture = TargetCapturePass()
    compiled = torch.compile(two_projections, fullgraph=True, options=capture.wrap_options({}))
    with torch.inference_mode():
        expected = two_projections(value, weight.qdata, weight.scale, bias)
        selected[0].calls.clear()
        actual = compiled(value, weight.qdata, weight.scale, bias)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert selected[0].calls == ["prepare", "project", "project"]
        assert (
            capture.targets.count(torch.ops.piper_kernels.convrot_int8_prepare_input.default) == 1
        )
        assert (
            capture.targets.count(torch.ops.piper_kernels.convrot_int8_linear_prepared.default) == 2
        )
        assert torch.ops.piper_kernels.convrot_int8_linear.default not in capture.targets

        previous = selected[0]
        previous.calls.clear()
        selected[0] = _RecordingBackend()
        compile_count = capture.calls
        actual = compiled(value, weight.qdata, weight.scale, bias)

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert selected[0].calls == ["prepare", "project", "project"]
    assert previous.calls == []
    assert capture.calls == compile_count


@pytest.mark.parametrize("static", [False, True])
def test_fake_schemas_need_no_implementation(monkeypatch, static):
    ensure_convrot_int8_linear_ops()
    forbid_device_probes(monkeypatch, "fake propagation inspected hardware")

    def check(device: str) -> None:
        value = torch.empty(2, 3, 64, device=device, dtype=torch.bfloat16)
        weight = torch.empty(7, 32, device=device, dtype=torch.int8)
        scale = torch.empty(7, 1, device=device)

        input_scale = torch.empty((), device=device) if static else None
        result = torch.ops.piper_kernels.convrot_int8_linear(
            value, weight, scale, None, 16, "swiglu", input_scale
        )
        qdata, row_scale = torch.ops.piper_kernels.convrot_int8_prepare_input(
            value, 16, "swiglu", input_scale
        )
        projected = torch.ops.piper_kernels.convrot_int8_linear_prepared(
            qdata, row_scale, weight, scale, None, value.dtype
        )
        torch.ops.piper_kernels.convrot_int8_add_(
            weight, scale, torch.empty_like(weight, dtype=value.dtype), 16, 1.0, beta=0.25
        )
        torch.ops.piper_kernels.convrot_int8_addmm_(
            weight,
            scale,
            torch.empty(7, 2, device=device),
            torch.empty(2, 32, device=device),
            16,
            1.0,
            1.0,
        )

        assert result.shape == projected.shape == (2, 3, 7)
        assert result.dtype == projected.dtype == torch.bfloat16
        assert qdata.shape == (2, 3, 32)
        assert qdata.dtype == torch.int8
        assert row_scale.shape == (2, 3)
        assert row_scale.dtype == torch.float32

    with forbid_triton_driver("fake propagation accessed Triton"):
        check("meta")
        with FakeTensorMode():
            check("cuda:0")


def test_explicit_optimized_ops_fail_if_no_implementation_exists():
    ensure_convrot_int8_linear_ops()
    value, weight, bias = _operands()
    with pytest.raises(ValueError, match="optimized linear is unavailable"):
        torch.ops.piper_kernels.convrot_int8_linear(value, weight.qdata, weight.scale, bias, 16)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm")
def test_gpu_explicit_optimized_ops_fail_if_target_has_no_implementation(monkeypatch):
    ensure_convrot_int8_linear_ops()
    mock_cuda_target(monkeypatch, (7, 0))
    mock_triton_driver(monkeypatch, backend="cuda", arch=70)
    with pytest.raises(ValueError, match="optimized linear is unavailable"):
        torch.ops.piper_kernels.convrot_int8_linear(
            torch.empty(2, 3, 32, device="cuda"),
            torch.empty(7, 32, dtype=torch.int8, device="cuda"),
            torch.empty(7, 1, device="cuda"),
            None,
            16,
        )
