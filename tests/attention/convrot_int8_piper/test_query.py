"""Dense fused Q emits only INT8 data/scales with the shared FP32 transform contract."""

import math
import sys
from unittest.mock import MagicMock

import pytest
import torch
import triton
from _accelerators import (
    convrot_int8_dense_projection_available,
    forbid_device_probes,
    forbid_triton_driver,
    mock_cuda_target,
    mock_rocm_target,
    rocm_fences_only_lds,
)
from torch._subclasses.fake_tensor import FakeTensorMode
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._kernels.qk_quantization.int8.sage import (
    triton as sage_qk_quantization,
)
from piper_kernels.attention._piper.dispatch import select_qk_quantization
from piper_kernels.attention._projected.convrot.int8_piper import (
    _backend,
    query,
)
from piper_kernels.attention._projected.convrot.int8_piper import triton as projection

_NATIVE = pytest.mark.skipif(
    not convrot_int8_dense_projection_available(), reason="requires exact SM120, SM89, or RDNA4"
)


def _qk_quantization(device="cuda"):
    """Return the Q/K scale granularity that the device's quantized attention reads."""
    target_device = torch.device(device)
    if target_device.type == "cuda" and not torch.cuda.is_available():
        return "per_warp"
    return select_qk_quantization(AcceleratorTarget.from_device(target_device))


def _launch_query_projection(  # noqa: PLR0913
    input_qdata,
    input_scale,
    weight_qdata,
    weight_scale,
    norm_weight,
    cos,
    sin,
    norm_epsilon,
    softmax_scale,
    bias=None,
    *,
    head_dim=None,
    qk_quantization,
):
    shape = query._validate_inputs(
        input_qdata,
        input_scale,
        weight_qdata,
        weight_scale,
        norm_weight,
        cos,
        sin,
        norm_epsilon,
        softmax_scale,
        bias,
        head_dim,
    )
    if shape[0] == 0:
        return query._new_outputs(input_qdata, shape, qk_quantization)
    backend = _backend.require_projection_backend(input_qdata, head_dim=shape[-1])
    output = query._new_outputs(input_qdata, shape, qk_quantization)
    backend.project_query(
        input_qdata,
        input_scale,
        weight_qdata,
        weight_scale,
        norm_weight,
        cos,
        sin,
        norm_epsilon,
        softmax_scale,
        bias,
        out=output,
    )
    return output


def _operands(
    device,
    *,
    sequence=65,
    heads=3,
    head_dim=64,
    features=272,
    dtype=torch.bfloat16,
    affine=True,
):
    torch.manual_seed(881)
    input_qdata = torch.randint(-127, 128, (2, sequence, features), device=device, dtype=torch.int8)
    input_scale = torch.rand((2, sequence), device=device) * 0.01 + 0.001
    weight_qdata = torch.randint(
        -127, 128, (heads * head_dim, features), device=device, dtype=torch.int8
    )
    weight_scale = torch.rand((heads * head_dim, 1), device=device) * 0.01 + 0.001
    norm = (torch.rand(head_dim, device=device) + 0.5).to(dtype) if affine else None
    angles = torch.rand((sequence, head_dim * 3 // 4), device=device) * (2 * torch.pi)
    return input_qdata, input_scale, weight_qdata, weight_scale, norm, angles.cos(), angles.sin()


def _reference(operands, bias, head_dim, granularity="per_warp"):
    x, xs, weight, ws, norm, cos, sin = operands
    batch, sequence, _ = x.shape
    heads = weight.shape[0] // head_dim
    projected = (x.double() @ weight.double().T) * xs.double()[..., None] * ws.double()[:, 0]
    if bias is not None:
        projected += bias.double()
    projected = projected.reshape(batch, sequence, heads, head_dim)
    projected *= torch.rsqrt(projected.square().mean(-1, keepdim=True) + 1e-6)
    if norm is not None:
        projected *= norm.double()
    rotary_dim = cos.shape[1]
    first, second = projected[..., :rotary_dim].chunk(2, -1)
    rotated = torch.cat((-second, first), -1)
    rotary = (
        projected[..., :rotary_dim] * cos.double()[None, :, None]
        + rotated * sin.double()[None, :, None]
    )
    transformed = torch.cat((rotary, projected[..., rotary_dim:]), -1)
    indices = torch.arange(head_dim, device=x.device)
    masks = torch.tensor(
        sage_qk_quantization.SIGNED_HADAMARD_MASK, device=x.device, dtype=torch.int64
    )
    signs = 2 * ((masks[indices // 32] >> (indices % 32)) & 1) - 1
    bit_products = indices[:, None] & indices[None, :]
    parity = torch.zeros_like(bit_products)
    for bit in range(head_dim.bit_length() - 1):
        parity ^= (bit_products >> bit) & 1
    hadamard = ((1 - 2 * parity).double() * signs[:, None]) / math.sqrt(head_dim)
    rotated_query = (transformed @ hadamard).transpose(1, 2)
    storage = (sequence + 63) // 64 * 64
    padded = rotated_query.new_zeros((batch, heads, storage, head_dim))
    padded[:, :, :sequence] = rotated_query
    if granularity == "per_thread":
        # Rows 32b + 8i + t (i = 0..3) share a scale that every row stores.
        groups = padded.reshape(batch, heads, storage // 32, 4, 8, head_dim)
        scale = groups.abs().amax((-1, -3), keepdim=True) / 127 + 1e-7
        normalized = groups / scale
        scale = scale.expand(-1, -1, -1, 4, -1, 1).reshape(batch, heads, storage).clone()
        scale[:, :, sequence:] = 0
    else:
        groups = padded.reshape(batch, heads, storage // 32, 32, head_dim)
        scale = groups.abs().amax((-1, -2)) / 127 + 1e-7
        normalized = groups / scale[..., None, None]
        scale[:, :, (sequence + 31) // 32 :] = 0
    codes = torch.trunc(normalized + 0.5 * normalized.sign()).clamp(-127, 127).to(torch.int8)
    scale *= head_dim**-0.5 * math.log2(math.e)
    return codes.reshape_as(padded), scale


@pytest.mark.gpu
@_NATIVE
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("affine", [False, True])
@pytest.mark.parametrize(
    ("sequence", "heads", "features"), [(1, 1, 64), (65, 3, 272), (193, 6, 256)]
)
@pytest.mark.parametrize("granularity", ["per_warp", "per_thread"])
def test_query_matches_independent_projection_norm_rope_and_quantization_reference(
    head_dim,
    dtype,
    affine,
    sequence,
    heads,
    features,
    granularity,
):
    operands = _operands(
        "cuda",
        sequence=sequence,
        heads=heads,
        head_dim=head_dim,
        features=features,
        dtype=dtype,
        affine=affine,
    )
    bias = torch.randn(heads * head_dim, device="cuda", dtype=dtype) if affine else None
    codes, scales = _launch_query_projection(
        *operands, 1e-6, head_dim**-0.5, bias, head_dim=head_dim, qk_quantization=granularity
    )
    expected_codes, expected_scales = _reference(operands, bias, head_dim, granularity)
    assert codes.shape == expected_codes.shape
    assert scales.shape == expected_scales.shape
    assert codes.dtype is torch.int8
    assert scales.dtype is torch.float32
    assert (codes.short() - expected_codes.short()).abs().max() <= 1
    torch.testing.assert_close(scales.double(), expected_scales, rtol=3e-5, atol=1e-7)
    assert torch.count_nonzero(codes[:, :, sequence:]) == 0
    assert torch.equal(scales == 0, expected_scales == 0)


@pytest.mark.gpu
@_NATIVE
@pytest.mark.parametrize("head_dim", [64, 128])
def test_zero_input_keeps_usable_real_group_scales_and_neutral_padding(head_dim):
    operands = _operands("cuda", head_dim=head_dim)
    operands[0].zero_()
    codes, scales = _launch_query_projection(
        *operands, 1e-6, head_dim**-0.5, qk_quantization="per_warp"
    )
    assert torch.count_nonzero(codes) == 0
    torch.testing.assert_close(
        scales[:, :, :3],
        torch.full_like(scales[:, :, :3], 1e-7 * head_dim**-0.5 * math.log2(math.e)),
    )
    assert torch.count_nonzero(scales[:, :, 3:]) == 0


@pytest.mark.gpu
@_NATIVE
def test_query_projection_cuda_graph_replay():
    operands = _operands("cuda")
    arguments = (*operands, 1e-6, 64**-0.5)
    options = {"qk_quantization": "per_warp"}
    # Warm up Triton compilation before graph capture.
    _launch_query_projection(*arguments, **options)
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        captured = _launch_query_projection(*arguments, **options)
    operands[0].zero_()
    updated = _launch_query_projection(*arguments, **options)
    graph.replay()
    for left, right in zip(captured, updated, strict=True):
        torch.testing.assert_close(left, right, rtol=0, atol=0)


@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("affine", [False, True])
@pytest.mark.parametrize(("granularity", "scales_per_head"), [("per_warp", 4), ("per_thread", 128)])
def test_query_metadata_validation_and_allocation_skip_target_probes(
    monkeypatch, head_dim, affine, granularity, scales_per_head
):
    forbid_device_probes(monkeypatch, "query metadata validation inspected hardware")
    with forbid_triton_driver("query metadata validation launched Triton"):
        for device, use_fake_mode in (("meta", False), ("cuda:0", True)):
            if use_fake_mode:
                with FakeTensorMode():
                    operands = _operands(device, head_dim=head_dim, affine=affine)
                    shape = query._validate_inputs(*operands, 1e-6, head_dim**-0.5, None, head_dim)
                    codes, scales = query._new_outputs(operands[0], shape, granularity)
            else:
                operands = _operands(device, head_dim=head_dim, affine=affine)
                shape = query._validate_inputs(*operands, 1e-6, head_dim**-0.5, None, head_dim)
                codes, scales = query._new_outputs(operands[0], shape, granularity)
            assert codes.shape == (2, 3, 128, head_dim)
            assert scales.shape == (2, 3, scales_per_head)
            assert codes.dtype is torch.int8
            assert scales.dtype is torch.float32
            assert codes.device.type == ("cuda" if use_fake_mode else "meta")
            assert scales.device.type == ("cuda" if use_fake_mode else "meta")


def test_empty_batch_skips_target_probe_and_accepts_learned_norm_under_no_grad(monkeypatch):
    forbid_device_probes(monkeypatch, "empty query projection inspected hardware")

    def exercise(device):
        operands = list(_operands(device))
        operands[0] = operands[0][:0]
        operands[1] = operands[1][:0]
        operands[4].requires_grad_()
        with torch.no_grad():
            codes, scales = _launch_query_projection(
                *operands, 1e-6, 64**-0.5, qk_quantization="per_warp"
            )
        assert codes.shape == (0, 3, 128, 64)
        assert scales.shape == (0, 3, 4)
        assert codes.dtype is torch.int8
        assert scales.dtype is torch.float32

    with forbid_triton_driver("empty query projection launched Triton"):
        exercise("cpu")
        with FakeTensorMode():
            exercise("cuda:0")
    cpu_ops = list(_operands("cpu"))
    cpu_ops[0] = cpu_ops[0][:0]
    cpu_ops[1] = cpu_ops[1][:0]
    cpu_ops[4].requires_grad_()
    with pytest.raises(RuntimeError, match="inference-only"):
        _launch_query_projection(*cpu_ops, 1e-6, 64**-0.5, qk_quantization="per_warp")


@pytest.mark.parametrize(
    "invalid",
    [
        "input_scale",
        "weight_scale",
        "rope_stride",
        "rope_dtype",
        "head_dim",
        "epsilon",
        "softmax",
        "granularity",
    ],
)
def test_query_validation_rejects_invalid_metadata(invalid):
    operands = list(_operands("meta"))
    epsilon, softmax, head_dim, granularity = 1e-6, 64**-0.5, 64, "per_warp"
    if invalid == "input_scale":
        operands[1] = torch.empty((2, 66), device="meta")
    elif invalid == "weight_scale":
        operands[3] = operands[3].to(torch.bfloat16)
    elif invalid == "rope_stride":
        operands[5] = torch.empty((65, 96), device="meta")[:, ::2]
    elif invalid == "rope_dtype":
        operands[6] = operands[6].to(torch.bfloat16)
    elif invalid == "head_dim":
        head_dim = 128
    elif invalid == "epsilon":
        epsilon = 0.0
    elif invalid == "softmax":
        softmax = float("inf")
    elif invalid == "granularity":
        granularity = "per_row"
    with pytest.raises(ValueError, match=r"projection|head_dim|RMSNorm|granularity"):
        query._new_outputs(
            operands[0],
            query._validate_inputs(*operands, epsilon, softmax, None, head_dim),
            granularity,
        )


@pytest.mark.parametrize(
    ("backend", "architecture", "supported"),
    [
        ("cuda", (12, 0), True),
        ("cuda", (12, 1), True),
        ("cuda", (8, 9), True),
        ("cuda", (8, 6), False),
        ("hip", "gfx1201", True),
        ("hip", "gfx1100", False),
        ("cpu", None, False),
    ],
)
def test_projection_selector_uses_validated_targets(monkeypatch, backend, architecture, supported):
    monkeypatch.setattr(sys, "platform", "linux")
    if backend == "cuda":
        mock_cuda_target(monkeypatch, architecture)
    elif backend == "hip":
        mock_rocm_target(monkeypatch, architecture)
    with FakeTensorMode():
        operand = torch.empty((1,), device="cpu" if backend == "cpu" else "cuda:0")
        for head_dim, expected in ((64, supported), (32, False)):
            selected = _backend.select_projection_backend(operand, head_dim=head_dim)
            assert (selected is not None) is expected
    if backend == "cpu":
        operands = _operands("cpu", head_dim=64)
        with pytest.raises(ValueError, match="projections are unavailable"):
            _launch_query_projection(
                *operands, 1e-6, 64**-0.5, head_dim=64, qk_quantization="per_warp"
            )


@pytest.mark.skipif(sys.platform != "linux", reason="offline ROCm compilation requires Linux")
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("affine", [False, True])
def test_production_query_launches_compile_for_rdna4(monkeypatch, head_dim, affine):
    function = projection._project_query_kernel
    kernel = MagicMock()
    monkeypatch.setattr(projection, "_project_query_kernel", kernel)
    mock_rocm_target(monkeypatch, "gfx1201")
    with FakeTensorMode():
        operands = _operands("cuda:0", sequence=193, head_dim=head_dim, affine=affine)
        bias = torch.empty(3 * head_dim, device="cuda:0", dtype=torch.bfloat16) if affine else None
        _launch_query_projection(
            *operands, 1e-6, head_dim**-0.5, bias, head_dim=head_dim, qk_quantization="per_warp"
        )
    calls = kernel.__getitem__.return_value.call_args_list
    assert len(calls) == 2
    assert [call.args[0] for call in kernel.__getitem__.call_args_list] == [(3, 3, 2), (1, 3, 2)]
    for call in calls:
        compiled = _compile_rdna4_launch(function, call, "gfx1201")
        assert "v_wmma_i32_16x16x16_iu8" in compiled.asm["amdgcn"]
        assert compiled.metadata.shared <= 65536
        assert "arith.truncf" not in compiled.asm["ttgir"]
        if rocm_fences_only_lds():
            assert "global_inv" not in compiled.asm["amdgcn"]


def _compile_rdna4_launch(function, call, arch):
    arguments = dict(zip(function.arg_names, call.args, strict=False))
    arguments.update(
        {name: item for name, item in call.kwargs.items() if name in function.arg_names}
    )
    constants, signature = {}, {}
    types = {torch.int8: "*i8", torch.float32: "*fp32", torch.bfloat16: "*bf16"}
    for parameter in function.params:
        argument = arguments[parameter.name]
        if parameter.is_constexpr:
            constants[parameter.name] = argument
        elif argument is None:
            constants[parameter.name] = None
            signature[parameter.name] = "constexpr"
        else:
            signature[parameter.name] = (
                types[argument.dtype] if isinstance(argument, torch.Tensor) else "i32"
            )
    compiled = triton.compile(
        ASTSource(function, signature, constexprs=constants),
        target=GPUTarget("hip", arch, 32),
        options={
            name: call.kwargs[name]
            for name in ("num_warps", "num_stages", "llvm_fn_attrs")
            if name in call.kwargs
        },
    )
    return compiled
