"""Attention residual-add operators take the add's arguments, then their output's."""

import pytest
import torch

from piper_kernels.fusions.convrot_int8_piper import output as _dense_output  # noqa: F401
from piper_kernels.fusions.convrot_int8_sparse_piper import output as _sparse_output  # noqa: F401
from piper_kernels.fusions.nvfp4_sparse_piper import output as _nvfp4_sparse_output  # noqa: F401

_kernels = torch.ops.piper_kernels
_PAIRS = {
    "dense": (
        _kernels.convrot_int8_piper_projected_query_attention_output.default,
        _kernels.convrot_int8_piper_projected_query_attention_residual_add_.default,
        (),
    ),
    "sparse": (
        _kernels.convrot_int8_sparse_piper_projected_query_attention_output.default,
        _kernels.convrot_int8_sparse_piper_projected_query_attention_residual_add_.default,
        ("head_slice_index", "num_head_slices"),
    ),
    "nvfp4_sparse": (
        _kernels.nvfp4_sparse_piper_projected_query_attention_output.default,
        _kernels.nvfp4_sparse_piper_projected_query_attention_residual_add_.default,
        (),
    ),
}


@pytest.mark.parametrize("name", _PAIRS)
def test_residual_add_takes_the_add_then_the_output_arguments(name):
    output, residual_add, slice_position = _PAIRS[name]
    output_names = [
        argument.name for argument in output._schema.arguments if argument.name != "output_dtype"
    ]

    # A head slice's position, when the add takes one, follows; its defaults mean one slice.
    assert [argument.name for argument in residual_add._schema.arguments] == [
        "base",
        "gate",
        "gate_indices",
        "python_indexing",
        *output_names,
        *slice_position,
    ]
