"""Validation and output-buffer allocation for dense Piper Q projection."""

import torch

from piper_kernels._validation import validate_positive_finite_float
from piper_kernels.attention._kernels.qk_quantization.int8.sage.reference import (
    count_query_scales,
    validate_qk_quantization,
)

from ._interfaces import QueryOutput
from ._validation import validate_qk_inputs


def _validate_inputs(  # noqa: PLR0913, PLR0917
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    weight_qdata: torch.Tensor,
    weight_scale: torch.Tensor,
    norm_weight: torch.Tensor | None,
    cos: torch.Tensor,
    sin: torch.Tensor,
    norm_epsilon: float,
    softmax_scale: float,
    bias: torch.Tensor | None,
    head_dim: int | None,
) -> tuple[int, int, int, int]:
    shape = validate_qk_inputs(
        input_qdata,
        input_scale,
        weight_qdata,
        weight_scale,
        norm_weight,
        cos,
        sin,
        norm_epsilon=norm_epsilon,
        name="dense Piper Q",
        head_dim=head_dim,
        bias=bias,
    )
    validate_positive_finite_float(
        softmax_scale,
        "dense Piper Q projection softmax scale must be finite and positive",
    )
    return shape


def _new_outputs(
    input_qdata: torch.Tensor,
    shape: tuple[int, int, int, int],
    qk_quantization: str,
) -> QueryOutput:
    batch, sequence_length, heads, head_dim = shape
    storage_length = (sequence_length + 63) // 64 * 64
    num_scales = count_query_scales(storage_length, validate_qk_quantization(qk_quantization))
    return (
        input_qdata.new_empty((batch, heads, storage_length, head_dim)),
        input_qdata.new_empty((batch, heads, num_scales), dtype=torch.float32),
    )
