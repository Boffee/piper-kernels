"""Shared synthetic GPU workload builders for ConvRot INT8 Conv3D autotuning."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from piper_kernels.ops._conv3d.convrot.int8.contracts import Conv3dOperands, Padding

CAUSAL_REFLECT_PADDING: Padding = (1, 1, 1, 1, 2, 0)
STRIDE_UNIT: tuple[int, int, int] = (1, 1, 1)

_SPATIAL_DIMS_BY_ROWS: dict[int, tuple[int, int, int]] = {
    96: (1, 8, 12),
    1024: (1, 32, 32),
    1280: (1, 32, 40),
    2048: (2, 32, 32),
    4096: (1, 64, 64),
    5040: (1, 60, 84),
    5120: (5, 32, 32),
    20160: (5, 48, 84),
    40800: (5, 68, 120),
    80640: (5, 96, 168),
    293760: (9, 136, 240),
}


def spatial_dims_for_rows(rows: int) -> tuple[int, int, int]:
    """Return ``(frames, height, width)`` with ``frames * height * width == rows``."""
    if rows in _SPATIAL_DIMS_BY_ROWS:
        return _SPATIAL_DIMS_BY_ROWS[rows]
    raise ValueError(f"Unsupported Conv3D autotune row count {rows}")


def group_size_for_channels(channels: int) -> int:
    """Return the largest supported ConvRot group size dividing ``channels``."""
    return next(group for group in (256, 64, 16) if channels % group == 0)


@dataclass(frozen=True, slots=True)
class PreparationFixture:
    """Deterministic synthetic activation tensors for Conv3D input preparation autotuning."""

    activation: torch.Tensor
    input_scale: torch.Tensor
    group_size: int
    norm_weight: torch.Tensor | None
    norm_bias: torch.Tensor | None
    norm_groups: int
    norm_epsilon: float


@dataclass(frozen=True, slots=True)
class PreparedConv3dFixture:
    """Deterministic synthetic prepared INT8 tensors for Conv3D convolution autotuning."""

    input_qdata: torch.Tensor
    operands: Conv3dOperands
    channels: int
    outputs: int
    frames: int
    height: int
    width: int


def make_preparation_fixture(
    dev: torch.device,
    *,
    channels: int,
    frames: int,
    height: int,
    width: int,
    group_norm: bool,
    dtype: torch.dtype = torch.float16,
    seed: int = 101,
) -> PreparationFixture:
    """Allocate deterministic NCTHW activation and optional GroupNorm tensors on ``dev``."""
    gen = torch.Generator(device=dev).manual_seed(seed)
    activation = torch.randn(
        (1, channels, frames, height, width), generator=gen, device=dev, dtype=dtype
    )
    input_scale = torch.tensor(8.0 / 127.0, device=dev, dtype=torch.float32)
    group_size = group_size_for_channels(channels)
    norm_groups = min(32, channels)
    if group_norm:
        norm_weight = 1.0 + 0.1 * torch.randn(
            (channels,), generator=gen, device=dev, dtype=torch.float32
        )
        norm_bias = 0.1 * torch.randn((channels,), generator=gen, device=dev, dtype=torch.float32)
    else:
        norm_weight = None
        norm_bias = None
    return PreparationFixture(
        activation=activation,
        input_scale=input_scale,
        group_size=group_size,
        norm_weight=norm_weight,
        norm_bias=norm_bias,
        norm_groups=norm_groups,
        norm_epsilon=1e-6,
    )


def make_prepared_conv3d_fixture(
    dev: torch.device,
    *,
    channels: int,
    outputs: int,
    frames: int,
    height: int,
    width: int,
    with_bias_and_residual: bool = False,
    seed: int = 201,
) -> PreparedConv3dFixture:
    """Allocate deterministic prepared INT8 Conv3D tensors on ``dev``."""
    gen = torch.Generator(device=dev).manual_seed(seed)
    input_qdata = torch.randint(
        -127, 128, (1, frames, height, width, channels), generator=gen, device=dev, dtype=torch.int8
    )
    weight_qdata = torch.randint(
        -127, 128, (outputs, 3, 3, 3, channels), generator=gen, device=dev, dtype=torch.int8
    )
    scale_norm = max(1.0, (27.0 * channels / 256.0) ** 0.5)
    weight_scale = (
        torch.rand((outputs, 1), generator=gen, device=dev, dtype=torch.float32) * 0.02 + 0.005
    ) / scale_norm
    input_scale = torch.tensor(8.0 / 127.0, device=dev, dtype=torch.float32)
    bias: torch.Tensor | None = None
    residual: torch.Tensor | None = None
    if with_bias_and_residual:
        bias = torch.randn((outputs,), generator=gen, device=dev, dtype=torch.float16) * 0.05
        residual = (
            torch.randn(
                (1, outputs, frames, height, width),
                generator=gen,
                device=dev,
                dtype=torch.float16,
            )
            * 0.1
        )
    operands = Conv3dOperands(
        weight_qdata=weight_qdata,
        weight_scale=weight_scale,
        bias=bias,
        input_scale=input_scale,
        stride=STRIDE_UNIT,
        padding=CAUSAL_REFLECT_PADDING,
        spatial_reflection=True,
        residual=residual,
    )
    return PreparedConv3dFixture(
        input_qdata=input_qdata,
        operands=operands,
        channels=channels,
        outputs=outputs,
        frames=frames,
        height=height,
        width=width,
    )


__all__ = [
    "CAUSAL_REFLECT_PADDING",
    "STRIDE_UNIT",
    "PreparationFixture",
    "PreparedConv3dFixture",
    "group_size_for_channels",
    "make_preparation_fixture",
    "make_prepared_conv3d_fixture",
    "spatial_dims_for_rows",
]
