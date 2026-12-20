"""Unified ``piper_kernels.ops._conv3d.conv3d`` dense, quantized, and validation contracts."""

from __future__ import annotations

import pytest
import torch
from torch.nn import functional

from piper_kernels.ops import conv3d
from piper_kernels.weights import ConvRotInt8Tensor, ConvRotTrellisTensor


def _dense_reference(  # noqa: PLR0913
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    stride: tuple[int, int, int] = (1, 1, 1),
    padding: tuple[int, int, int, int, int, int] = (0, 0, 0, 0, 0, 0),
    spatial_padding_mode: str = "zeros",
    norm_weight: torch.Tensor | None = None,
    norm_bias: torch.Tensor | None = None,
    norm_groups: int | None = None,
    norm_eps: float = 1e-5,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    value = x
    if norm_weight is not None:
        assert norm_bias is not None
        assert norm_groups is not None
        n, c, t, h, w = value.shape
        norm_dtype = torch.promote_types(
            value.dtype, torch.promote_types(norm_weight.dtype, norm_bias.dtype)
        )
        if norm_dtype in (torch.float16, torch.bfloat16):
            norm_dtype = torch.float32
        frames = value.permute(0, 2, 1, 3, 4).reshape(n * t, c, h, w).to(norm_dtype)
        frames = functional.silu(
            functional.group_norm(
                frames, norm_groups, norm_weight.to(norm_dtype), norm_bias.to(norm_dtype), norm_eps
            )
        )
        value = frames.to(value.dtype).reshape(n, t, c, h, w).permute(0, 2, 1, 3, 4)
    if any(padding[:4]):
        mode = "reflect" if spatial_padding_mode == "reflect" else "constant"
        value = functional.pad(value, (*padding[:4], 0, 0), mode=mode)
    if any(padding[4:]):
        value = functional.pad(value, (0, 0, 0, 0, *padding[4:]))
    out = functional.conv3d(value, weight, bias, stride=stride, padding=0)
    if residual is not None:
        out = out + residual
    return out


@pytest.mark.parametrize(
    (
        "padding",
        "expected_pad6",
        "spatial_mode",
        "stride",
        "kernel_size",
        "with_norm",
        "with_residual",
    ),
    [
        (0, (0, 0, 0, 0, 0, 0), "zeros", 1, (3, 3, 3), False, False),
        (1, (1, 1, 1, 1, 1, 1), "zeros", (1, 1, 1), (3, 3, 3), True, True),
        ((1, 2, 1), (1, 1, 2, 2, 1, 1), "zeros", (2, 1, 2), (3, 3, 3), False, True),
        ((1, 1, 1), (1, 1, 1, 1, 1, 1), "reflect", (1, 1, 1), (3, 3, 3), True, False),
        ((1, 1, 1, 1, 2, 0), (1, 1, 1, 1, 2, 0), "reflect", (1, 1, 1), (3, 3, 3), True, True),
        ((0, 1, 0, 1, 2, 0), (0, 1, 0, 1, 2, 0), "reflect", (1, 2, 2), (3, 3, 3), False, False),
        ((0, 0, 0, 0, 2, 0), (0, 0, 0, 0, 2, 0), "zeros", (2, 1, 1), (3, 3, 3), True, False),
        ((0, 0, 0, 0, 2, 0), (0, 0, 0, 0, 2, 0), "reflect", (1, 1, 1), (3, 3, 3), False, True),
        ((1, 1, 0, 0, 1, 0), (1, 1, 0, 0, 1, 0), "reflect", (1, 1, 1), (2, 1, 3), True, True),
        (1, (1, 1, 1, 1, 1, 1), "zeros", (1, 1, 1), (3, 3, 3), False, False),
    ],
)
def test_dense_conv3d_matches_explicit_pytorch(
    padding,
    expected_pad6,
    spatial_mode,
    stride,
    kernel_size,
    with_norm,
    with_residual,
) -> None:
    torch.manual_seed(42)
    stride_tuple = (stride, stride, stride) if isinstance(stride, int) else stride
    x = torch.randn(2, 8, 4, 5, 6, dtype=torch.float32)
    weight = torch.randn(6, 8, *kernel_size, dtype=torch.float32) * 0.1
    bias = torch.randn(6, dtype=torch.float32) * 0.05
    norm_weight = torch.randn(8, dtype=torch.float32) if with_norm else None
    norm_bias = torch.randn(8, dtype=torch.float32) if with_norm else None
    norm_groups = 4 if with_norm else None
    activation_fn = "silu" if with_norm else None

    expected_no_res = _dense_reference(
        x,
        weight,
        bias,
        stride=stride_tuple,
        padding=expected_pad6,
        spatial_padding_mode=spatial_mode,
        norm_weight=norm_weight,
        norm_bias=norm_bias,
        norm_groups=norm_groups,
        norm_eps=1e-6,
    )
    residual = torch.randn_like(expected_no_res) if with_residual else None
    expected = expected_no_res + residual if residual is not None else expected_no_res

    actual = conv3d(
        x,
        weight,
        bias,
        stride=stride,
        padding=padding,
        spatial_padding_mode=spatial_mode,
        norm_weight=norm_weight,
        norm_bias=norm_bias,
        norm_groups=norm_groups,
        norm_eps=1e-6,
        activation=activation_fn,
        residual=residual,
    )
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float64])
def test_dense_conv3d_norm_dtypes_and_mixed_fp32_affine(dtype: torch.dtype) -> None:
    torch.manual_seed(17)
    x = torch.randn(1, 8, 2, 4, 4, dtype=dtype)
    weight = torch.randn(4, 8, 3, 3, 3, dtype=dtype) * 0.1
    affine_dtype = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
    norm_weight = torch.randn(8, dtype=affine_dtype)
    norm_bias = torch.randn(8, dtype=affine_dtype)

    actual = conv3d(
        x,
        weight,
        padding=(1, 1, 1, 1, 2, 0),
        spatial_padding_mode="reflect",
        norm_weight=norm_weight,
        norm_bias=norm_bias,
        norm_groups=4,
        norm_eps=1e-5,
        activation="silu",
    )
    expected = _dense_reference(
        x,
        weight,
        padding=(1, 1, 1, 1, 2, 0),
        spatial_padding_mode="reflect",
        norm_weight=norm_weight,
        norm_bias=norm_bias,
        norm_groups=4,
        norm_eps=1e-5,
    )
    assert actual.dtype is dtype
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)


def test_dense_conv3d_supports_autograd() -> None:
    torch.manual_seed(7)
    x = torch.randn(1, 8, 3, 4, 4, dtype=torch.float64, requires_grad=True)
    weight = (torch.randn(4, 8, 3, 3, 3, dtype=torch.float64) * 0.1).requires_grad_()
    bias = torch.randn(4, dtype=torch.float64, requires_grad=True)
    norm_weight = torch.randn(8, dtype=torch.float64, requires_grad=True)
    norm_bias = torch.randn(8, dtype=torch.float64, requires_grad=True)
    residual = torch.randn(1, 4, 3, 4, 4, dtype=torch.float64, requires_grad=True)

    actual = conv3d(
        x,
        weight,
        bias,
        padding=(1, 1, 1, 1, 2, 0),
        spatial_padding_mode="reflect",
        norm_weight=norm_weight,
        norm_bias=norm_bias,
        norm_groups=4,
        norm_eps=1e-5,
        activation="silu",
        residual=residual,
    )
    actual_grads = torch.autograd.grad(
        actual.sum(), (x, weight, bias, norm_weight, norm_bias, residual)
    )

    ref = _dense_reference(
        x,
        weight,
        bias,
        padding=(1, 1, 1, 1, 2, 0),
        spatial_padding_mode="reflect",
        norm_weight=norm_weight,
        norm_bias=norm_bias,
        norm_groups=4,
        norm_eps=1e-5,
        residual=residual,
    )
    ref_grads = torch.autograd.grad(ref.sum(), (x, weight, bias, norm_weight, norm_bias, residual))
    for actual_grad, ref_grad in zip(actual_grads, ref_grads, strict=True):
        torch.testing.assert_close(actual_grad, ref_grad, atol=1e-10, rtol=1e-10)


def test_dense_conv3d_meta_and_dynamic_compile() -> None:
    x_meta = torch.empty(2, 8, 5, 6, 7, device="meta", dtype=torch.float32)
    w_meta = torch.empty(4, 8, 3, 3, 3, device="meta", dtype=torch.float32)
    nw_meta = torch.empty(8, device="meta", dtype=torch.float32)
    nb_meta = torch.empty(8, device="meta", dtype=torch.float32)
    out_meta = conv3d(
        x_meta,
        w_meta,
        stride=(1, 2, 2),
        padding=(0, 1, 0, 1, 2, 0),
        spatial_padding_mode="reflect",
        norm_weight=nw_meta,
        norm_bias=nb_meta,
        norm_groups=4,
        activation="silu",
    )
    assert out_meta.shape == (2, 4, 5, 3, 3)
    assert out_meta.device.type == "meta"

    weight = torch.randn(4, 8, 3, 3, 3) * 0.1
    nw = torch.ones(8)
    nb = torch.zeros(8)

    def run(inp: torch.Tensor) -> torch.Tensor:
        return conv3d(
            inp,
            weight,
            padding=(1, 1, 1, 1, 2, 0),
            spatial_padding_mode="reflect",
            norm_weight=nw,
            norm_bias=nb,
            norm_groups=4,
            activation="silu",
        )

    compiled = torch.compile(run, backend="eager", fullgraph=True, dynamic=True)
    for frames, height, width in ((2, 4, 5), (4, 6, 7)):
        inp = torch.randn(1, 8, frames, height, width)
        torch.testing.assert_close(compiled(inp), run(inp), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    ("kwargs", "exc_type", "message"),
    [
        ({"stride": 0}, ValueError, "stride"),
        ({"stride": (1, 0, 1)}, ValueError, "stride"),
        ({"stride": (1, 1)}, ValueError, "stride"),
        ({"stride": True}, TypeError, "stride"),
        ({"padding": -1}, ValueError, "padding"),
        ({"padding": (1, -1, 0)}, ValueError, "padding"),
        ({"padding": (1, 1)}, ValueError, "padding"),
        ({"padding": (1, 1, 1, 1, 2)}, ValueError, "padding"),
        ({"padding": "reflect"}, TypeError, "padding"),
        ({"spatial_padding_mode": "replicate"}, ValueError, "spatial_padding_mode"),
        ({"activation": "gelu"}, ValueError, "activation"),
        ({"activation": "silu"}, ValueError, "requires norm_weight"),
        (
            {"norm_weight": torch.ones(8), "norm_bias": torch.zeros(8), "norm_groups": 4},
            ValueError,
            "requires activation='silu'",
        ),
        (
            {"norm_weight": torch.ones(8), "activation": "silu"},
            ValueError,
            "together",
        ),
        (
            {
                "norm_weight": torch.ones(8),
                "norm_bias": torch.zeros(8),
                "norm_groups": 4,
                "norm_eps": 0.0,
                "activation": "silu",
            },
            ValueError,
            "epsilon",
        ),
        (
            {
                "norm_weight": torch.ones(8),
                "norm_bias": torch.zeros(8),
                "norm_groups": 3,
                "activation": "silu",
            },
            ValueError,
            "divide 8 channels",
        ),
        (
            {"residual": torch.zeros(1, 4, 1, 1, 1)},
            ValueError,
            "residual must have shape",
        ),
        (
            {"padding": (4, 4, 0, 0, 0, 0), "spatial_padding_mode": "reflect"},
            ValueError,
            "smaller than height and width",
        ),
    ],
)
def test_conv3d_validation_errors(kwargs, exc_type, message) -> None:
    x = torch.randn(1, 8, 3, 4, 4)
    w = torch.randn(4, 8, 3, 3, 3)
    with pytest.raises(exc_type, match=message):
        conv3d(x, w, **kwargs)


@pytest.mark.parametrize("bad_weight_shape", [(0, 8, 3, 3, 3), (4, 8, 0, 3, 3)])
def test_dense_conv3d_rejects_zero_sized_weight_dimensions(bad_weight_shape) -> None:
    x = torch.randn(1, 8, 3, 4, 4)
    w = torch.empty(bad_weight_shape)
    with pytest.raises(ValueError, match="weight dimensions must be positive"):
        conv3d(x, w)


def test_conv3d_rejects_unsupported_quantized_weight_types_and_shapes() -> None:
    x = torch.randn(1, 64, 3, 4, 4, dtype=torch.float16)

    w2d = ConvRotInt8Tensor.from_hp(
        torch.randn(16, 64, dtype=torch.float16),
        group_size=64,
        act_per_tensor_scale=torch.tensor(0.02),
    )
    with pytest.raises(TypeError, match="5-D ConvRotInt8Tensor"):
        conv3d(x, w2d)

    w_dynamic = ConvRotInt8Tensor.from_quantized(
        torch.zeros(16, 3, 3, 3, 64, dtype=torch.int8),
        torch.ones(16, 1),
        group_size=64,
        logical_dtype=torch.float16,
    )
    with pytest.raises(ValueError, match="static activation scale"):
        conv3d(x, w_dynamic)

    trellis = ConvRotTrellisTensor.from_quantized(
        torch.zeros(16 * 4 * 8, dtype=torch.uint8),
        torch.full((16, 4), 0x80, dtype=torch.uint8),
        torch.ones(16, 1, dtype=torch.float32),
        torch.arange(17, dtype=torch.int32) * 8,
        block_size=16,
        group_size=16,
        logical_dtype=torch.float16,
    )
    with pytest.raises(
        TypeError, match="does not support quantized weight type ConvRotTrellisTensor"
    ):
        conv3d(x, trellis)
