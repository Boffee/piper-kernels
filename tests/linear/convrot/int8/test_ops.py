"""Shared custom ops dispatch eagerly and after real Inductor rewrites."""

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
from torch._inductor.decomposition import select_decomp_table
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx
from torch.nn import functional as F  # noqa: N812

from piper_kernels import compile_options
from piper_kernels.linear.convrot import convrot_int8_linear
from piper_kernels.linear.convrot.int8 import _backend, _functional, _ops, reference
from piper_kernels.weights.convrot.int8 import ConvRotInt8Tensor, _update
from piper_kernels.weights.convrot.int8 import _update_reference as int8_update_reference


class _RecordingBackend:
    """A CPU test implementation using the existing quantized reference contract."""

    def __init__(self):
        self.calls = []

    def linear(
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
        )

    def prepare_input(
        self,
        value,
        group_size,
        activation_fn=None,
        input_scale=None,
        *,
        up_first=False,
        out=None,
    ):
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


def _run_linear_pass(graph: torch.fx.Graph) -> None:
    passes = compile_options()["post_grad_custom_pre_pass"]
    assert isinstance(passes, tuple)
    for compiler_pass in passes:
        compiler_pass(graph, is_inference=True)
    graph.lint()


@pytest.mark.parametrize("activation_fn", [None, "gelu_tanh", "swiglu"])
@pytest.mark.parametrize(
    ("device", "width", "group_size", "dtype"),
    [
        ("cpu", 32, 16, torch.float32),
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
        rows=8 if device == "cuda" else 2,
        width=width,
        outputs=64 if device == "cuda" else 7,
        group_size=group_size,
        dtype=dtype,
        device=device,
    )
    if activation_fn == "swiglu":
        value = torch.cat((value, value / 2), dim=-1)

    launched: list[str] = []
    if device == "cuda":
        monkeypatch.setattr(
            triton.knobs.runtime,
            "launch_enter_hook",
            lambda metadata: launched.append(metadata.get()["name"]),
        )

    actual = convrot_int8_linear(value, weight, bias, activation_fn=activation_fn)
    expected = reference.linear(
        value, weight.qdata, weight.scale, group_size, bias, activation_fn=activation_fn
    )

    if device == "cpu":
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    else:
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
        assert launched


@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_linear_storage_entrypoint_rejects_convolution_weights(device):
    qdata = torch.empty(2, 3, 3, 3, 64, dtype=torch.int8, device=device)
    scale = torch.ones(2, 1, device=device)
    weight = ConvRotInt8Tensor.from_quantized(qdata, scale, group_size=64)
    with pytest.raises(NotImplementedError, match="2-D"):
        F.linear(torch.empty(1, 3, device=device), weight)
    with pytest.raises(ValueError, match="requires 2-D qdata"):
        _functional.linear(torch.empty(1, 3, device=device), qdata, scale, torch.float32, 64)


def test_compiled_preparation_sharing_resolves_backend_at_execution(monkeypatch):
    selected = [_RecordingBackend()]
    monkeypatch.setattr(_backend, "select_linear_backend", lambda value: selected[0])
    value, weight, bias = _operands()

    def two_projections(x, w_qdata, w_scale, bias):
        return (
            _ops.linear(x, w_qdata, w_scale, bias, 16),
            _ops.linear(x, w_qdata[:5], w_scale[:5], None, 16),
        )

    capture = TargetCapturePass()
    compiled = torch.compile(
        two_projections, fullgraph=True, options=capture.wrap_options(compile_options())
    )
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


def test_compiled_preparation_sharing_rewrites_fx_graph():
    ensure_convrot_int8_linear_ops()
    with FakeTensorMode():
        value = torch.empty(2, 3, 32, dtype=torch.bfloat16, device="cuda:0")
        q1 = torch.empty(7, 32, dtype=torch.int8, device="cuda:0")
        s1 = torch.empty(7, 1, device="cuda:0")
        q2 = torch.empty(5, 32, dtype=torch.int8, device="cuda:0")
        s2 = torch.empty(5, 1, device="cuda:0")
        bias = torch.empty(7, dtype=torch.bfloat16, device="cuda:0")

        def two_projections(x):
            return (
                torch.ops.piper_kernels.convrot_int8_linear(x, q1, s1, bias, 16),
                torch.ops.piper_kernels.convrot_int8_linear(x, q2, s2, None, 16),
            )

        module = make_fx(two_projections, decomposition_table=select_decomp_table())(value)

    _run_linear_pass(module.graph)
    targets = [node.target for node in module.graph.nodes if node.op == "call_function"]
    assert targets.count(torch.ops.piper_kernels.convrot_int8_prepare_input.default) == 1
    assert targets.count(torch.ops.piper_kernels.convrot_int8_linear_prepared.default) == 2
    assert torch.ops.piper_kernels.convrot_int8_linear.default not in targets


@pytest.mark.gpu
@pytest.mark.skipif(not convrot_int8_w8a8_available(), reason="requires INT8 linear backend")
def test_gpu_compiled_preparation_sharing_executes_and_caches(monkeypatch):
    torch.manual_seed(84)
    value = torch.randn(16, 256, device="cuda", dtype=torch.bfloat16)
    w1 = ConvRotInt8Tensor.from_hp(
        torch.randn(128, 256, device="cuda", dtype=torch.bfloat16), group_size=256
    )
    w2 = ConvRotInt8Tensor.from_hp(
        torch.randn(64, 256, device="cuda", dtype=torch.bfloat16), group_size=256
    )
    bias = torch.randn(128, device="cuda", dtype=torch.bfloat16)

    def two_projections(x):
        return F.linear(x, w1, bias), F.linear(x, w2)

    capture = TargetCapturePass()
    launched: list[str] = []
    monkeypatch.setattr(
        triton.knobs.runtime,
        "launch_enter_hook",
        lambda metadata: launched.append(metadata.get()["name"]),
    )
    torch._dynamo.reset()
    compiled = torch.compile(
        two_projections, fullgraph=True, options=capture.wrap_options(compile_options())
    )
    with torch.inference_mode():
        expected = two_projections(value)
        launched.clear()
        actual = compiled(value)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert (
            capture.targets.count(torch.ops.piper_kernels.convrot_int8_prepare_input.default) == 1
        )
        assert (
            capture.targets.count(torch.ops.piper_kernels.convrot_int8_linear_prepared.default) == 2
        )
        assert torch.ops.piper_kernels.convrot_int8_linear.default not in capture.targets
        assert len(launched) >= 3

        compile_count = capture.calls
        launched.clear()
        actual = compiled(value)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert capture.calls == compile_count
        assert len(launched) >= 3


@pytest.mark.parametrize("static", [False, True])
def test_fake_schemas_need_no_implementation(monkeypatch, static):
    ensure_convrot_int8_linear_ops()
    ConvRotInt8Tensor.from_quantized(
        torch.zeros(2, 16, dtype=torch.int8), torch.ones(2, 1), group_size=16
    ).add_(torch.zeros(2, 16, dtype=torch.bfloat16))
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


@pytest.mark.parametrize("operation", ["add", "addmm"])
def test_linear_only_implementation_preserves_weight_update_fallback(monkeypatch, operation):
    implementation = _RecordingBackend()
    monkeypatch.setattr(_backend, "select_linear_backend", lambda value: implementation)
    _value, weight, _bias = _operands()
    expected_weight, expected_scale = weight.qdata.clone(), weight.scale.clone()
    delta = torch.ones_like(weight.qdata, dtype=torch.float32)
    if operation == "add":
        assert not _update._use_triton(weight.qdata)
        _update.add_(weight.qdata, weight.scale, torch.float32, 16, delta)
        int8_update_reference.add_(expected_weight, expected_scale, delta, 16, 1.0, 1.0)
    else:
        assert not _update._use_triton(weight.qdata)
        mat1, mat2 = torch.ones(7, 2), torch.ones(2, 32)
        _update.addmm_(weight.qdata, weight.scale, torch.float32, 16, mat1, mat2)
        int8_update_reference.addmm_(expected_weight, expected_scale, mat1, mat2, 16, 1.0, 1.0)

    assert torch.equal(weight.qdata, expected_weight)
    assert torch.equal(weight.scale, expected_scale)
    assert implementation.calls == []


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


@pytest.mark.parametrize("scales", ["shared", "distinct", "mixed"])
def test_compiled_static_sharing_fx_rewrite(scales):
    ensure_convrot_int8_linear_ops()
    with FakeTensorMode():
        value = torch.empty(2, 3, 32, dtype=torch.bfloat16, device="cuda")
        qdata = torch.empty(7, 32, dtype=torch.int8, device="cuda")
        scale = torch.empty(7, 1, device="cuda")
        bias = torch.empty(7, dtype=torch.bfloat16, device="cuda")
        first_scale = torch.empty((), device="cuda")
        second_scale = (
            first_scale
            if scales == "shared"
            else (torch.empty((), device="cuda") if scales == "distinct" else None)
        )

        def projections(x, s1, s2):
            return (
                torch.ops.piper_kernels.convrot_int8_linear(x, qdata, scale, bias, 16, None, s1),
                torch.ops.piper_kernels.convrot_int8_linear(x, qdata, scale, bias, 16, None, s2),
            )

        module = make_fx(projections, decomposition_table=select_decomp_table())(
            value, first_scale, second_scale
        )

    _run_linear_pass(module.graph)
    targets = [node.target for node in module.graph.nodes if node.op == "call_function"]
    if scales == "shared":
        assert targets.count(torch.ops.piper_kernels.convrot_int8_prepare_input.default) == 1
        assert targets.count(torch.ops.piper_kernels.convrot_int8_linear_prepared.default) == 2
        assert torch.ops.piper_kernels.convrot_int8_linear.default not in targets
    else:
        assert targets.count(torch.ops.piper_kernels.convrot_int8_prepare_input.default) == 0
        assert targets.count(torch.ops.piper_kernels.convrot_int8_linear.default) == 2


@pytest.mark.gpu
@pytest.mark.skipif(not convrot_int8_w8a8_available(), reason="requires INT8 linear backend")
@pytest.mark.parametrize("scales", ["shared", "distinct", "mixed"])
def test_compiled_static_sharing_and_scale_mutation(scales):
    ensure_convrot_int8_linear_ops()
    torch.manual_seed(85)
    value, weight, bias = _operands(
        rows=16, width=256, outputs=64, group_size=256, dtype=torch.bfloat16, device="cuda"
    )
    first_scale = torch.tensor(0.005, device="cuda")
    if scales == "shared":
        second_scale = first_scale
    elif scales == "distinct":
        second_scale = torch.tensor(0.02, device="cuda")
    else:
        second_scale = None

    def projections(x, s1, s2):
        return (
            torch.ops.piper_kernels.convrot_int8_linear(
                x, weight.qdata, weight.scale, bias, 256, None, s1
            ),
            torch.ops.piper_kernels.convrot_int8_linear(
                x, weight.qdata, weight.scale, bias, 256, None, s2
            ),
        )

    capture = TargetCapturePass()
    torch._dynamo.reset()
    compiled = torch.compile(
        projections, fullgraph=True, options=capture.wrap_options(compile_options())
    )
    with torch.inference_mode():
        original = None
        for scale_value in (0.005, 0.02):
            first_scale.fill_(scale_value)
            expected = projections(value, first_scale, second_scale)
            actual = compiled(value, first_scale, second_scale)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            if scales == "shared":
                assert (
                    capture.targets.count(
                        torch.ops.piper_kernels.convrot_int8_prepare_input.default
                    )
                    == 1
                )
                assert (
                    capture.targets.count(
                        torch.ops.piper_kernels.convrot_int8_linear_prepared.default
                    )
                    == 2
                )
            else:
                assert (
                    capture.targets.count(torch.ops.piper_kernels.convrot_int8_linear.default) == 2
                )
            if original is None:
                original = actual[0].clone()
            else:
                assert not torch.equal(original, actual[0])


@pytest.mark.parametrize("case", ["coalesce", "distinct-dtype", "external-consumer"])
def test_compiled_convrot_int8_coalesces_duplicate_input_casts(case):
    ensure_convrot_int8_linear_ops()
    value, weight, bias = _operands()

    target_dtype = torch.float16 if case == "distinct-dtype" else torch.bfloat16
    graph = torch.fx.Graph()
    source = graph.placeholder("source")
    source.meta["val"] = value
    weight_node = graph.placeholder("weight")
    weight_node.meta["val"] = weight.qdata
    scale_node = graph.placeholder("scale")
    scale_node.meta["val"] = weight.scale
    bias_node = graph.placeholder("bias")
    bias_node.meta["val"] = bias.to(torch.bfloat16)

    cast_first = graph.call_function(
        torch.ops.prims.convert_element_type.default, (source, torch.bfloat16)
    )
    cast_first.meta["val"] = value.to(torch.bfloat16)
    cast_second = graph.call_function(
        torch.ops.prims.convert_element_type.default, (source, target_dtype)
    )
    cast_second.meta["val"] = value.to(target_dtype)

    first = graph.call_function(
        torch.ops.piper_kernels.convrot_int8_linear.default,
        (cast_first, weight_node, scale_node, bias_node, 16),
    )
    first.meta["val"] = torch.empty((2, 3, 7), dtype=torch.bfloat16)
    second = graph.call_function(
        torch.ops.piper_kernels.convrot_int8_linear.default,
        (cast_second, weight_node, scale_node, None, 16),
    )
    second.meta["val"] = torch.empty((2, 3, 7), dtype=target_dtype)
    graph.output((first, second, cast_first) if case == "external-consumer" else (first, second))

    _run_linear_pass(graph)

    targets = [node.target for node in graph.nodes if node.op == "call_function"]
    should_coalesce = case == "coalesce"
    assert targets.count(torch.ops.prims.convert_element_type.default) == (
        1 if should_coalesce else 2
    )
    assert targets.count(torch.ops.piper_kernels.convrot_int8_prepare_input.default) == (
        1 if should_coalesce else 0
    )
    assert targets.count(torch.ops.piper_kernels.convrot_int8_linear_prepared.default) == (
        2 if should_coalesce else 0
    )
    assert targets.count(torch.ops.piper_kernels.convrot_int8_linear.default) == (
        0 if should_coalesce else 2
    )


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm")
def test_gpu_autocast_convrot_int8_projections_share_preparation():
    torch.manual_seed(91)
    source = torch.randn(32, 256, device="cuda", dtype=torch.bfloat16)
    weights = [
        ConvRotInt8Tensor.from_hp(
            torch.randn(128, 256, device="cuda", dtype=torch.bfloat16), group_size=256
        )
        for _ in range(3)
    ]

    def projections(x):
        return tuple(torch.nn.functional.linear(x, weight) for weight in weights)

    capture = TargetCapturePass()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        expected = projections(source)
        torch._dynamo.reset()
        actual = torch.compile(
            projections,
            fullgraph=True,
            options=capture.wrap_options(compile_options()),
        )(source)

    assert all(result.dtype is torch.float16 for result in actual)
    for result, ref in zip(actual, expected, strict=True):
        torch.testing.assert_close(result, ref, rtol=0, atol=0)
    assert capture.targets.count(torch.ops.piper_kernels.convrot_int8_prepare_input.default) == 1
    assert capture.targets.count(torch.ops.piper_kernels.convrot_int8_linear_prepared.default) == 3
    assert torch.ops.piper_kernels.convrot_int8_linear.default not in capture.targets
