"""Shared custom ops and CPU reference contracts eagerly and under torch.compile."""

import math

import pytest
import torch
from _accelerators import (
    convrot_int8_w8a8_available,
    ensure_convrot_int8_linear_ops,
    forbid_device_probes,
    forbid_triton_driver,
    mock_cuda_target,
    mock_triton_driver,
)
from _compile_capture import AotTargetCapture
from _oracles import apply_activation
from _triton_inspection import capture_triton_launches
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.autograd import forward_ad
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch.nn import functional as F  # noqa: N812

from piper_kernels.ops import linear, linear_projections, prepare_input
from piper_kernels.ops._linear.convrot.int8 import (
    dispatch,
    ops,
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
def test_eager_validated_linear_uses_shared_op(activation_fn, device, width, group_size, dtype):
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

    with capture_triton_launches() as launched:
        (actual,) = linear_projections(value, [(weight, bias)], activation=activation_fn)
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
        linear_projections(value, [(weight, bias)], activation=activation_fn)


@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_linear_storage_entrypoint_rejects_convolution_weights(device):
    qdata = torch.empty(2, 3, 3, 3, 64, dtype=torch.int8, device=device)
    scale = torch.ones(2, 1, device=device)
    weight = ConvRotInt8Tensor.from_quantized(qdata, scale, group_size=64)
    with pytest.raises(NotImplementedError, match="2-D"):
        F.linear(torch.empty(1, 3, device=device), weight)
    with pytest.raises(ValueError, match="requires 2-D qdata"):
        ops.linear(torch.empty(1, 3, device=device), qdata, scale, torch.float32, 64)


def test_compiled_prepared_linear_resolves_backend_at_execution(monkeypatch):
    selected = [_RecordingBackend()]
    monkeypatch.setattr(dispatch, "select_linear_backend", lambda value: selected[0])
    value, weight, bias = _operands()

    def two_projections(x, w_qdata, w_scale, bias):
        qdata, row_scales = ops.prepare_input(x, 16)
        return (
            ops.linear_prepared(qdata, row_scales, w_qdata, w_scale, bias, x.dtype),
            ops.linear_prepared(qdata, row_scales, w_qdata[:5], w_scale[:5], None, x.dtype),
        )

    capture = AotTargetCapture()
    compiled = torch.compile(two_projections, fullgraph=True, backend=capture.backend())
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


def test_forward_mode_ad_rejected_on_convrot_int8_entry_points() -> None:
    ensure_convrot_int8_linear_ops()
    value, weight, bias = _operands(dtype=torch.bfloat16)
    q_in = torch.randint(-127, 127, (2, 3, 32), dtype=torch.int8)
    s_in = torch.ones((2, 3), dtype=torch.float32)

    with forward_ad.dual_level():
        dual_x = forward_ad.make_dual(value, torch.ones_like(value))
        dual_bias = forward_ad.make_dual(bias, torch.ones_like(bias))
        dual_s = forward_ad.make_dual(s_in, torch.ones_like(s_in))
        with pytest.raises(RuntimeError, match="does not support autograd"):
            F.linear(dual_x, weight)
        with pytest.raises(RuntimeError, match="does not support autograd"):
            F.linear(value, weight, dual_bias)
        with pytest.raises(RuntimeError, match="does not support autograd"):
            linear(dual_x, weight)
        with pytest.raises(RuntimeError, match="does not support autograd"):
            prepare_input(dual_x, weight)
        with pytest.raises(RuntimeError, match="does not support autograd"):
            linear_projections(dual_x, [weight, weight])
        with pytest.raises(RuntimeError, match="does not support autograd"):
            torch.ops.piper_kernels.convrot_int8_linear.default(
                dual_x, weight.qdata, weight.scale, None, 16
            )
        with pytest.raises(RuntimeError, match="does not support autograd"):
            torch.ops.piper_kernels.convrot_int8_prepare_input.default(dual_x, 16)
        with pytest.raises(RuntimeError, match="does not support autograd"):
            torch.ops.piper_kernels.convrot_int8_linear_prepared.default(
                q_in, dual_s, weight.qdata, weight.scale, None, torch.bfloat16
            )
        with pytest.raises(RuntimeError, match="does not support autograd"):
            torch.ops.piper_kernels.convrot_int8_linear_projections.default(
                q_in,
                dual_s,
                [weight.qdata, weight.qdata],
                [weight.scale, weight.scale],
                [None, None],
                torch.bfloat16,
            )


def test_direct_custom_ops_metadata_validation_precedes_cpu_rejection() -> None:
    ensure_convrot_int8_linear_ops()
    value, weight, _bias = _operands(dtype=torch.bfloat16)
    q_in = torch.randint(-127, 127, (2, 3, 32), dtype=torch.int8)
    s_in = torch.ones((2, 3), dtype=torch.float32)

    with pytest.raises(ValueError, match="expected 32"):
        torch.ops.piper_kernels.convrot_int8_linear.default(
            torch.randn(2, 3, 16, dtype=torch.bfloat16), weight.qdata, weight.scale, None, 16
        )
    with pytest.raises(ValueError, match="divisible"):
        torch.ops.piper_kernels.convrot_int8_prepare_input.default(
            torch.randn(2, 24, dtype=torch.bfloat16), 16
        )
    with pytest.raises(ValueError, match="expected 32"):
        torch.ops.piper_kernels.convrot_int8_linear_prepared.default(
            torch.randint(-127, 127, (2, 3, 16), dtype=torch.int8),
            s_in,
            weight.qdata,
            weight.scale,
            None,
            torch.bfloat16,
        )
    with pytest.raises(ValueError, match="expected 32"):
        torch.ops.piper_kernels.convrot_int8_linear_projections.default(
            torch.randint(-127, 127, (2, 3, 16), dtype=torch.int8),
            s_in,
            [weight.qdata, weight.qdata],
            [weight.scale, weight.scale],
            [None, None],
            torch.bfloat16,
        )
    for call in (
        lambda: torch.ops.piper_kernels.convrot_int8_linear.default(
            value, weight.qdata, weight.scale, None, 16
        ),
        lambda: torch.ops.piper_kernels.convrot_int8_prepare_input.default(value, 16),
        lambda: torch.ops.piper_kernels.convrot_int8_linear_prepared.default(
            q_in, s_in, weight.qdata, weight.scale, None, torch.bfloat16
        ),
        lambda: torch.ops.piper_kernels.convrot_int8_linear_projections.default(
            q_in,
            s_in,
            [weight.qdata, weight.qdata],
            [weight.scale, weight.scale],
            [None, None],
            torch.bfloat16,
        ),
    ):
        with pytest.raises(ValueError, match="optimized linear is unavailable"):
            call()


def test_direct_custom_ops_dynamic_symint_fake_tracing() -> None:
    ensure_convrot_int8_linear_ops()
    shape_env = ShapeEnv(specialize_zero_one=False)
    with FakeTensorMode(shape_env=shape_env):
        sym_m = shape_env.create_unbacked_symint()
        sym_n0 = shape_env.create_unbacked_symint()
        sym_n1 = shape_env.create_unbacked_symint()
        sym_gs = shape_env.create_unbacked_symint()
        sym_k = sym_gs * 2
        torch._check(sym_m >= 1)
        torch._check(sym_n0 >= 1)
        torch._check(sym_n1 >= 1)
        torch._check(sym_gs >= 16)

        x_fake = torch.empty((sym_m, sym_k), dtype=torch.bfloat16, device="cuda")
        w0 = torch.empty((sym_n0, sym_k), dtype=torch.int8, device="cuda")
        w1 = torch.empty((sym_n1, sym_k), dtype=torch.int8, device="cuda")
        s0 = torch.empty((sym_n0, 1), dtype=torch.float32, device="cuda")
        s1 = torch.empty((sym_n1, 1), dtype=torch.float32, device="cuda")
        b0 = torch.empty((sym_n0,), dtype=torch.float32, device="cuda")

        out_lin = torch.ops.piper_kernels.convrot_int8_linear.default(x_fake, w0, s0, b0, sym_gs)
        assert out_lin.shape == (sym_m, sym_n0)
        assert out_lin.dtype is torch.bfloat16

        q_fake, q_scale = torch.ops.piper_kernels.convrot_int8_prepare_input.default(x_fake, sym_gs)
        assert q_fake.shape == (sym_m, sym_k)
        assert q_fake.dtype is torch.int8
        assert q_scale.shape == (sym_m,)
        assert q_scale.dtype is torch.float32

        out_prep = torch.ops.piper_kernels.convrot_int8_linear_prepared.default(
            q_fake, q_scale, w0, s0, b0, torch.float16
        )
        assert out_prep.shape == (sym_m, sym_n0)
        assert out_prep.dtype is torch.float16

        outs_multi = torch.ops.piper_kernels.convrot_int8_linear_projections.default(
            q_fake, q_scale, [w0, w1], [s0, s1], [b0, None], torch.bfloat16
        )
        assert [o.shape for o in outs_multi] == [(sym_m, sym_n0), (sym_m, sym_n1)]
        assert all(o.dtype is torch.bfloat16 for o in outs_multi)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    ("shape", "out_features"),
    [((32,), 1), ((0, 32), 11), ((2, 0, 64), 11), ((2, 7, 64), 11), ((3, 256), 0)],
)
def test_cpu_prepared_linear_matches_integer_accumulation(dtype, shape, out_features):
    torch.manual_seed(2026)
    # Exercise strided input and an unaligned output width with the full signed range.
    qdata = torch.randint(-128, 128, (*shape[:-1], shape[-1] * 2), dtype=torch.int8)[..., ::2]
    weight = torch.randint(-128, 128, (out_features, shape[-1]), dtype=torch.int8)
    input_scale = torch.full(shape[:-1], 0.125)
    weight_scale = torch.full((out_features, 1), 0.0625)
    bias = torch.arange(out_features, dtype=torch.float32) / 4
    accumulated = qdata.reshape(math.prod(shape[:-1]), shape[-1]).long() @ weight.T.long()
    expected = (accumulated.float() * 0.125 * 0.0625 + bias).to(dtype)

    actual = reference.linear_prepared(qdata, input_scale, weight, weight_scale, dtype, bias)

    assert actual.shape == (*shape[:-1], out_features)
    assert actual.dtype is dtype
    torch.testing.assert_close(actual, expected.reshape(actual.shape), rtol=0, atol=0)


@pytest.mark.parametrize("mkldnn", [False, True])
@pytest.mark.parametrize(("input_value", "weight_value"), [(-128, -128), (-128, 127), (127, 127)])
def test_cpu_prepared_linear_preserves_full_range_accumulation(mkldnn, input_value, weight_value):
    # A byte result or a saturating INT16 intermediate cannot represent these sums.
    width = 1024
    qdata = torch.full((3, width), input_value, dtype=torch.int8)
    weight = torch.full((11, width), weight_value, dtype=torch.int8)
    with torch.backends.mkldnn.flags(enabled=mkldnn):
        actual = reference.linear_prepared(
            qdata, torch.ones(3), weight, torch.ones(11, 1), torch.float32
        )

    expected = torch.full((3, 11), float(width * input_value * weight_value))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_cpu_prepared_linear_compiles_with_int8_operands():
    torch.manual_seed(2027)
    qdata = torch.randint(-128, 128, (2, 7, 64), dtype=torch.int8)
    weight = torch.randint(-128, 128, (11, 64), dtype=torch.int8)
    input_scale = torch.full((2, 7), 0.125)
    weight_scale = torch.full((11, 1), 0.0625)
    capture = AotTargetCapture()
    compiled = torch.compile(reference.linear_prepared, fullgraph=True, backend=capture.backend())

    with torch.inference_mode():
        actual = compiled(qdata, input_scale, weight, weight_scale, torch.float32)

    accumulated = qdata.reshape(-1, 64).long() @ weight.T.long()
    expected = (accumulated.float() * 0.125 * 0.0625).reshape(2, 7, 11)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert torch.ops.aten._int_mm.default in capture.targets
