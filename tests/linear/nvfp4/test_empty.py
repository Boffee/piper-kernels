"""Empty batches preserve linear shapes through semantic and prepared NVFP4 paths."""

import pytest
import torch
from _accelerators import ensure_nvfp4_linear_ops, exact_sm120_available
from torch.nn import functional as F  # noqa: N812

from piper_kernels import compile_options
from piper_kernels.linear.nvfp4 import reference
from piper_kernels.weights.convrot.nvfp4 import ConvRotNVFP4Tensor
from piper_kernels.weights.nvfp4 import PiperNVFP4Tensor


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("group_size", [0, 16])
@pytest.mark.parametrize("activation", [None, "gelu_tanh", "swiglu"])
def test_empty_reference_preparation_and_projection(dtype, dynamic, group_size, activation):
    width = 64 if activation == "swiglu" else 32
    value = torch.empty(2, 0, width, dtype=dtype)
    scale = None if dynamic else torch.tensor(0.25)
    prepared = reference.prepare_input(value, scale, dynamic, activation, group_size=group_size)
    assert prepared[0].shape == (0, 16)
    empty_scale_cols = PiperNVFP4Tensor.from_hp(
        torch.empty((128, 32), dtype=dtype, device="meta"),
        is_swizzled_scales=True,
    ).scale.shape[1]
    assert prepared[1].shape == (0, empty_scale_cols)
    assert prepared[2].item() == (0 if dynamic else 0.25)
    meta_value = value.to("meta")
    meta_scale = None if scale is None else scale.to("meta")
    ensure_nvfp4_linear_ops()
    fake = torch.ops.piper_kernels.nvfp4_prepare_input(
        meta_value, meta_scale, dynamic, activation, group_size=group_size or None
    )
    for metadata, output in zip(fake, prepared, strict=True):
        assert (metadata.shape, metadata.dtype) == (output.shape, output.dtype)

    weight = reference.prepare_input(torch.ones(16, 32), None, True, group_size=group_size)
    actual = reference.linear_prepared(*prepared, *weight, None, dtype)
    assert actual.shape == (0, 16)
    assert actual.dtype is dtype
    actual = reference.linear(value[..., :32], *weight, scale, None, dynamic, group_size=group_size)
    assert actual.shape == (2, 0, 16)
    assert actual.dtype is dtype


@pytest.mark.gpu
@pytest.mark.skipif(
    not exact_sm120_available(),
    reason="requires exact NVIDIA SM120",
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("group_size", [0, 16])
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("prepared", [False, True])
def test_empty_cuda_linear_matches_dense(dtype, dynamic, group_size, compiled, prepared):
    torch._dynamo.reset()
    source = torch.ones(128, 256, device="cuda", dtype=dtype)
    scale = None if dynamic else torch.tensor(0.25, device="cuda")
    factory = ConvRotNVFP4Tensor if group_size else PiperNVFP4Tensor
    weight = factory.from_hp(
        source.bfloat16(),
        compute_per_tensor_scale=True,
        act_per_tensor_scale=scale,
        is_swizzled_scales=True,
        act_quant="dynamic" if dynamic else "static",
        **({"group_size": group_size} if group_size else {}),
    ).to(dtype=dtype)
    bias = torch.ones(128, device="cuda", dtype=torch.float32)

    def projections(value):
        if not prepared:
            return F.linear(value, weight), F.linear(value, weight, bias)
        ensure_nvfp4_linear_ops()
        encoded = torch.ops.piper_kernels.nvfp4_prepare_input(
            value, scale, dynamic, group_size=group_size or None
        )
        operands = (*encoded, weight.qdata, weight.scale, weight.per_tensor_scale)
        shape = (*value.shape[:-1], 128)
        return (
            torch.ops.piper_kernels.nvfp4_linear_prepared(*operands, None, dtype).reshape(shape),
            torch.ops.piper_kernels.nvfp4_linear_prepared(*operands, bias, dtype).reshape(shape),
        )

    options = compile_options()
    call = torch.compile(projections, fullgraph=True, options=options) if compiled else projections
    with torch.no_grad():
        for shape in [(0, 256), (2, 0, 256)]:
            value = torch.empty(shape, device="cuda", dtype=dtype)
            for result in call(value):
                expected = F.linear(value, source)
                torch.testing.assert_close(result, expected)


def test_empty_static_preparation_uses_unit_scale_when_omitted():
    qdata, scale, global_scale = reference.prepare_input(torch.empty(0, 32), None, False)
    assert qdata.shape == (0, 16)
    assert not scale.numel()
    torch.testing.assert_close(global_scale, torch.tensor(1.0))
