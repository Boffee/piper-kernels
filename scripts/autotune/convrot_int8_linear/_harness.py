"""Shared synthetic W8A8 GPU workload builders for ConvRot INT8 linear autotuning."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from piper_kernels.ops._linear.convrot.int8.contracts import GemmOperands


@dataclass(frozen=True, slots=True)
class PreparedInt8Fixture:
    """Deterministic synthetic prepared W8A8 ConvRot INT8 tensors on a target GPU."""

    operands: GemmOperands
    bias_operands: GemmOperands
    dtype: torch.dtype


def make_prepared_int8_fixture(
    dev: torch.device,
    *,
    rows: int,
    out_features: int,
    in_features: int,
    dtype: torch.dtype = torch.bfloat16,
    seed: int = 101,
) -> PreparedInt8Fixture:
    """Allocate deterministic prepared INT8 activations, weights, scales, and bias on ``dev``."""
    gen = torch.Generator(device=dev).manual_seed(seed)
    input_qdata = torch.randint(
        -127, 128, (rows, in_features), generator=gen, device=dev, dtype=torch.int8
    )
    input_scale = torch.rand((rows,), generator=gen, device=dev, dtype=torch.float32) * 0.02 + 0.01
    weight_qdata = torch.randint(
        -127, 128, (out_features, in_features), generator=gen, device=dev, dtype=torch.int8
    )
    weight_scale = (
        torch.rand((out_features, 1), generator=gen, device=dev, dtype=torch.float32) * 0.02 + 0.005
    ) / max(1.0, (in_features / 256.0) ** 0.5)
    bias = torch.randn((out_features,), generator=gen, device=dev, dtype=dtype) * 0.1
    output = torch.empty((rows, out_features), device=dev, dtype=dtype)
    operands = GemmOperands(
        input_qdata=input_qdata,
        input_scale=input_scale,
        weight_qdata=weight_qdata,
        weight_scale=weight_scale,
        bias=None,
        output=output,
        second_weight=weight_qdata,
        second_scale=weight_scale,
        second_bias=None,
        paired=False,
    )
    bias_operands = GemmOperands(
        input_qdata=input_qdata,
        input_scale=input_scale,
        weight_qdata=weight_qdata,
        weight_scale=weight_scale,
        bias=bias,
        output=output,
        second_weight=weight_qdata,
        second_scale=weight_scale,
        second_bias=None,
        paired=False,
    )
    return PreparedInt8Fixture(operands=operands, bias_operands=bias_operands, dtype=dtype)


__all__ = [
    "PreparedInt8Fixture",
    "make_prepared_int8_fixture",
]
