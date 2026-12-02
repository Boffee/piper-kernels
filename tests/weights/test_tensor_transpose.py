"""Quantized transposes preserve the represented weight and its matrix semantics."""

import io

import pytest
import torch
from torch.nn import functional as F  # noqa: N812

from piper_kernels.weights.convrot.int8 import ConvRotInt8Tensor


def _weight():
    torch.manual_seed(106)
    # The output dimension deliberately cannot be a ConvRot feature dimension.
    source = torch.randn(7, 64, dtype=torch.bfloat16)
    return ConvRotInt8Tensor.from_hp(source, group_size=64)


@pytest.fixture
def weight():
    return _weight()


@pytest.mark.parametrize("operation", ["t", "transpose", "negative", "mT", "permute", "aten"])
def test_transpose_preserves_weight_metadata_and_aliases(weight, operation):
    operations = {
        "t": lambda w: w.t(),
        "transpose": lambda w: w.transpose(0, 1),
        "negative": lambda w: w.transpose(-1, -2),
        "mT": lambda w: w.mT,
        "permute": lambda w: w.permute(1, 0),
        "aten": torch.ops.aten.t.default,
    }
    transposed = operations[operation](weight)
    assert type(transposed) is type(weight)
    assert transposed.transposed
    assert transposed.shape == weight.shape[::-1]
    assert transposed.stride() == weight.stride()[::-1]
    assert torch._C._is_alias_of(transposed, weight)
    for name in weight.__tensor_flatten__()[0]:
        assert torch._C._is_alias_of(getattr(transposed, name), getattr(weight, name))
    assert transposed.group_size == weight.group_size
    assert torch.equal(transposed.dequantize(), weight.dequantize().t())
    assert torch.equal(transposed.dequantize(torch.float32), weight.dequantize(torch.float32).t())
    round_trip = transposed.t()
    assert not round_trip.transposed
    assert round_trip.shape == weight.shape
    assert round_trip.stride() == weight.stride()
    assert torch.equal(round_trip.dequantize(), weight.dequantize())


@pytest.mark.parametrize("transposed", [False, True])
def test_noop_transpose_preserves_orientation(weight, transposed):
    weight = weight.t() if transposed else weight
    for actual in (weight.transpose(0, -2), weight.permute(0, 1)):
        assert actual.transposed == transposed
        assert actual.stride() == weight.stride()
        assert torch._C._is_alias_of(actual, weight)
        assert torch.equal(actual.dequantize(), weight.dequantize())


@pytest.mark.parametrize("operation", ["clone", "detach", "view", "dtype", "copy", "save"])
def test_transposed_metadata_survives_reconstruction(weight, operation):
    transposed = weight.t()
    if operation == "clone":
        actual = transposed.clone()
    elif operation == "detach":
        actual = transposed.detach()
    elif operation == "view":
        actual = transposed.view(transposed.shape)
    elif operation == "dtype":
        actual = transposed.to(torch.float16)
    elif operation == "copy":
        actual = transposed.to(dtype=torch.float16, copy=True)
    else:
        buffer = io.BytesIO()
        torch.save(transposed, buffer)
        buffer.seek(0)
        actual = torch.load(buffer, weights_only=False)
    assert type(actual) is type(weight)
    assert actual.transposed
    assert actual.shape == transposed.shape
    assert actual.stride() == transposed.stride()
    assert torch.equal(actual.dequantize(torch.float32), transposed.dequantize(torch.float32))


@pytest.mark.parametrize("operation", ["transpose", "as_strided", "round_trip"])
def test_compiled_transpose_preserves_aliasing_and_dequantization(weight, operation):
    torch.compiler.reset()

    def view(w):
        if operation == "as_strided":
            return w.as_strided(w.shape[::-1], w.stride()[::-1])
        if operation == "round_trip":
            return w.t().t()
        return w.t()

    actual = torch.compile(view, backend="aot_eager", fullgraph=True)(weight)
    expected = view(weight)
    assert type(actual) is type(weight)
    assert actual.stride() == expected.stride()
    assert torch._C._is_alias_of(actual, weight)
    assert torch.equal(actual.dequantize(), expected.dequantize())


@pytest.mark.parametrize(
    "operation", ["linear", "contiguous", "clone", "to", "to_copy", "add_", "addmm_", "mm"]
)
def test_unsupported_transposed_operations_raise(weight, operation):
    transposed = weight.t()

    def run():
        if operation == "linear":
            F.linear(torch.zeros(3, 7, dtype=weight.dtype), transposed)
        elif operation == "contiguous":
            transposed.contiguous()
        elif operation == "clone":
            transposed.clone(memory_format=torch.contiguous_format)
        elif operation == "to":
            transposed.to(copy=True, memory_format=torch.contiguous_format)
        elif operation == "to_copy":
            torch.ops.aten._to_copy.default(transposed, memory_format=torch.contiguous_format)
        elif operation == "add_":
            torch.ops.aten.add_.Tensor(transposed, torch.zeros_like(transposed.dequantize()))
        elif operation == "addmm_":
            torch.ops.aten.addmm_.default(transposed, torch.zeros(64, 2), torch.zeros(2, 7))
        else:
            torch.mm(torch.zeros(3, 7, dtype=weight.dtype), weight)

    with pytest.raises(NotImplementedError, match="transposed"):
        run()


@pytest.mark.parametrize("operation", ["slice", "select"])
def test_unsupported_slicing_cannot_drop_wrapper(weight, operation):
    index = slice(3) if operation == "slice" else 0
    with pytest.raises(NotImplementedError):
        weight[index]


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
@pytest.mark.parametrize("bias_dtype", [torch.bfloat16, torch.float32])
def test_addmm_preserves_linear_output_dtype(bias_dtype):
    weight = _weight().to("cuda")
    activation = torch.randn(3, 64, dtype=weight.dtype, device="cuda")
    bias = torch.randn(7, dtype=bias_dtype, device="cuda")
    actual = torch.addmm(bias, activation, weight.t())
    expected = F.linear(activation, weight, bias)
    assert actual.dtype is weight.dtype
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("alpha", "beta", "bias_shape"),
    [
        (0.5, 1, (7,)),
        (1, 0, (7,)),
        (1, 2, (7,)),
        (1 + 0j, 1, (7,)),
        (1, 1, ()),
        (1, 1, (1,)),
        (1, 1, (3, 1)),
        (1, 1, (3, 7)),
    ],
)
def test_addmm_rejects_non_linear_arguments(weight, alpha, beta, bias_shape):
    activation = torch.randn(3, 64, dtype=weight.dtype)
    bias = torch.randn(bias_shape, dtype=torch.float32)
    with pytest.raises(NotImplementedError, match="quantized addmm requires"):
        torch.addmm(bias, activation, weight.t(), alpha=alpha, beta=beta)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
@pytest.mark.parametrize("shape", [(64,), (3, 64), (2, 3, 64)])
@pytest.mark.parametrize("compiled", [False, True])
def test_matmul_with_transposed_input(shape, compiled):
    torch.manual_seed(106)
    weight = ConvRotInt8Tensor.from_hp(torch.randn(7, 64, device="cuda"), group_size=64)
    activation = torch.randn((*shape[:-1], 128), device="cuda")[..., ::2]
    matmul = torch.matmul
    if compiled:
        torch.compiler.reset()
        matmul = torch.compile(matmul, backend="aot_eager", fullgraph=True)
    actual = matmul(activation, weight.t())
    expected = F.linear(activation, weight)
    # AOT can choose another FP32 reduction order for strided input. Transposition
    # preserves the numerical result without requiring identical intermediate rounding.
    tolerance = 4 * torch.finfo(actual.dtype).eps
    torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)


def test_int8_checkpoint_without_transpose_metadata_still_reconstructs():
    weight = ConvRotInt8Tensor.from_hp(torch.randn(7, 64), group_size=64)
    del weight.transposed
    buffer = io.BytesIO()
    torch.save(weight, buffer)
    buffer.seek(0)
    actual = torch.load(buffer, weights_only=False).clone()
    assert actual.transposed is False
    assert torch.equal(actual.dequantize(), weight.dequantize())


@pytest.mark.parametrize("rows", [0, 1])
def test_transpose_empty_and_single_row_weights(rows):
    weight = ConvRotInt8Tensor.from_hp(torch.randn(rows, 64, dtype=torch.bfloat16), group_size=64)
    transposed = weight.t()
    assert transposed.stride() == weight.stride()[::-1]
    assert torch.equal(transposed.dequantize(), weight.dequantize().t())
