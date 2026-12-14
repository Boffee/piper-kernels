"""Dense fused Q emits only INT8 data/scales with the shared FP32 transform contract."""

import math
import sys

import pytest
import torch
import triton
import triton.language as tl
from _accelerators import (
    convrot_int8_dense_projection_available,
    forbid_device_probes,
    forbid_triton_driver,
    mock_cuda_target,
    mock_rocm_target,
)
from torch._subclasses.fake_tensor import FakeTensorMode

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._piper.dispatch import select_qk_quantization
from piper_kernels.attention._projected.convrot._tiles import _rmsnorm_rope_tile
from piper_kernels.attention._projected.convrot.int8_piper import (
    dispatch,
    reference,
    validation,
)
from piper_kernels.attention._projected.convrot.int8_piper.contracts import DenseQueryOperands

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
    shape = validation.validate_query_inputs(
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
        return validation.allocate_query_outputs(input_qdata, shape, qk_quantization)
    backend = dispatch.require_projection_backend(input_qdata, head_dim=shape[-1])
    output = validation.allocate_query_outputs(input_qdata, shape, qk_quantization)
    backend.project_query(
        DenseQueryOperands(
            input_qdata=input_qdata,
            input_scale=input_scale,
            weight_qdata=weight_qdata,
            weight_scale=weight_scale,
            norm_weight=norm_weight,
            cos=cos,
            sin=sin,
            norm_epsilon=norm_epsilon,
            softmax_scale=softmax_scale,
            out=output,
            bias=bias,
        )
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
    return reference.reference_project_query(
        *operands,
        1e-6,
        head_dim**-0.5,
        head_dim=head_dim,
        qk_quantization=granularity,
        bias=bias,
    )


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
    torch.testing.assert_close(scales.double(), expected_scales.double(), rtol=3e-5, atol=1e-7)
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
                    shape = validation.validate_query_inputs(
                        *operands, 1e-6, head_dim**-0.5, None, head_dim
                    )
                    codes, scales = validation.allocate_query_outputs(
                        operands[0], shape, granularity
                    )
            else:
                operands = _operands(device, head_dim=head_dim, affine=affine)
                shape = validation.validate_query_inputs(
                    *operands, 1e-6, head_dim**-0.5, None, head_dim
                )
                codes, scales = validation.allocate_query_outputs(operands[0], shape, granularity)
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
        validation.allocate_query_outputs(
            operands[0],
            validation.validate_query_inputs(*operands, epsilon, softmax, None, head_dim),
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
            selected = dispatch.select_projection_backend(operand, head_dim=head_dim)
            assert (selected is not None) is expected
    if backend == "cpu":
        operands = _operands("cpu", head_dim=64)
        with pytest.raises(ValueError, match="projections are unavailable"):
            _launch_query_projection(
                *operands, 1e-6, 64**-0.5, head_dim=64, qk_quantization="per_warp"
            )


@triton.jit
def _transform(
    input_ptr,
    norm_ptr,
    cos_ptr,
    sin_ptr,
    output_ptr,
    rows: tl.constexpr,
    rotary_dim: tl.constexpr,
    head_dim: tl.constexpr,
):
    row = tl.arange(0, 64)
    column = tl.arange(0, 2 * head_dim)
    offsets = row[:, None] * (2 * head_dim) + column[None, :]
    projection = tl.reshape(tl.load(input_ptr + offsets, row[:, None] < rows, 0), (64, 2, head_dim))
    transformed = _rmsnorm_rope_tile(
        projection,
        norm_ptr,
        cos_ptr,
        sin_ptr,
        row,
        rows,
        2,
        head_dim,
        rotary_dim,
        1e-6,
        True,
        64,
    )
    tl.store(output_ptr + offsets, tl.reshape(transformed, (64, 2 * head_dim)), row[:, None] < rows)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm")
@pytest.mark.parametrize("rows", [1, 63, 64])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("rotary_fraction", [0, 0.75, 1])
@pytest.mark.parametrize("affine", [True, False])
def test_portable_rmsnorm_rope_stays_fp32_and_matches_fp64(rows, head_dim, rotary_fraction, affine):
    rotary_dim = max(2, int(head_dim * rotary_fraction))
    generator = torch.Generator(device="cuda").manual_seed(336)
    projection = torch.randn((rows, 2, head_dim), device="cuda", generator=generator)
    projection *= torch.logspace(-5, 4, rows, device="cuda")[:, None, None]
    projection[0, 0] = 0
    norm = torch.rand(head_dim, dtype=torch.bfloat16, device="cuda", generator=generator) + 0.5
    if not affine:
        norm = None
    angle = torch.randn((rows, rotary_dim), device="cuda", generator=generator)
    cos, sin = angle.cos(), angle.sin()
    actual = torch.empty_like(projection)
    _transform[(1,)](projection, norm, cos, sin, actual, rows, rotary_dim, head_dim, num_warps=8)
    normalized = projection.double() * torch.rsqrt(
        projection.double().square().mean(-1, keepdim=True) + 1e-6
    )
    if norm is not None:
        normalized *= norm.double()
    half = rotary_dim // 2
    rotated = torch.cat((-normalized[..., half:rotary_dim], normalized[..., :half]), dim=-1)
    expected = normalized.clone()
    expected[..., :rotary_dim] = (
        normalized[..., :rotary_dim] * cos.double()[:, None, :] + rotated * sin.double()[:, None, :]
    )
    assert actual.dtype is torch.float32
    torch.testing.assert_close(actual.double(), expected, rtol=3e-6, atol=2e-6)
