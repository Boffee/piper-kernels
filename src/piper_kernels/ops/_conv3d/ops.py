"""Public ``conv3d`` front door across dense and quantized weights."""

from __future__ import annotations

from typing import Literal

import torch

from . import dispatch
from .validation import SpatialPaddingMode, validate_conv3d_options


def conv3d(  # noqa: PLR0913
    input: torch.Tensor,  # noqa: A002 - match torch.nn.functional.conv3d
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    stride: int | tuple[int, int, int] = (1, 1, 1),
    padding: int | tuple[int, int, int] | tuple[int, int, int, int, int, int] = (0, 0, 0),
    spatial_padding_mode: SpatialPaddingMode = "zeros",
    norm_weight: torch.Tensor | None = None,
    norm_bias: torch.Tensor | None = None,
    norm_groups: int | None = None,
    norm_eps: float = 1e-5,
    activation: Literal["silu"] | None = None,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply a 3-D convolution across dense floating-point or quantized weights.

    Supports dense 5-D floating-point ``torch.Tensor`` weights (with autograd) and
    static-scale 5-D ``ConvRotInt8Tensor`` weights (inference-only on supported
    CUDA/ROCm GPUs, returning ``float16``).

    ``padding`` follows PyTorch conventions:
    - ``int``: symmetric padding on all six faces ``(p, p, p, p, p, p)``.
    - 3-tuple ``(T, H, W)``: symmetric padding per axis matching ``F.conv3d``.
    - 6-tuple ``(W_left, W_right, H_top, H_bottom, T_front, T_back)``: explicit
      asymmetric padding matching ``F.pad`` (e.g. ``(1, 1, 1, 1, 2, 0)`` for causal
      3x3x3 video convolution with spatial borders).

    Temporal borders always zero-pad; spatial borders use ``spatial_padding_mode``
    (``"zeros"`` or ``"reflect"``). Optionally fuses framewise GroupNorm + SiLU
    (normalizing each ``(N, T)`` frame over ``(C // norm_groups, H, W)``) when
    ``norm_weight``, ``norm_bias``, ``norm_groups``, and ``activation="silu"``
    are supplied together, and optionally adds ``residual`` to the output.
    """
    stride_tuple, pads, spatial_reflection, has_norm = validate_conv3d_options(
        input,
        weight,
        bias,
        stride=stride,
        padding=padding,
        spatial_padding_mode=spatial_padding_mode,
        norm_weight=norm_weight,
        norm_bias=norm_bias,
        norm_groups=norm_groups,
        activation=activation,
        residual=residual,
    )
    return dispatch.dispatch_conv3d(
        input,
        weight,
        bias,
        stride=stride_tuple,
        padding=pads,
        spatial_reflection=spatial_reflection,
        has_norm=has_norm,
        norm_weight=norm_weight,
        norm_bias=norm_bias,
        norm_groups=norm_groups,
        norm_eps=norm_eps,
        residual=residual,
    )


__all__ = ["SpatialPaddingMode", "conv3d"]
