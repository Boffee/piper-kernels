"""Public schema contracts for head-sliced attention residual-add operators."""

import pytest
import torch

from piper_kernels.fusions.convrot_int8_piper import key as dense_key
from piper_kernels.fusions.convrot_int8_piper import output as dense_output
from piper_kernels.fusions.convrot_int8_piper import value as dense_value
from piper_kernels.fusions.convrot_int8_sparse_piper import key as sparse_key
from piper_kernels.fusions.convrot_int8_sparse_piper import output as sparse_output
from piper_kernels.fusions.convrot_int8_sparse_piper import value as sparse_value

_ = (dense_key, dense_output, dense_value, sparse_key, sparse_output, sparse_value)
_kernels = torch.ops.piper_kernels

_SLICING_CONTRACTS = {
    "dense": {
        "residual_add": (
            _kernels.convrot_int8_piper_projected_query_attention_residual_add_.default
        ),
        "producers": {
            _kernels.convrot_int8_piper_project_key.default: (
                "key",
                "key_scale",
                "key_center",
            ),
            _kernels.convrot_int8_piper_project_value.default: (
                "value",
                "multiplier",
                "log_scale",
                "value_mean",
            ),
        },
        "required_args": {
            "base",
            "query_weight",
            "query_weight_scale",
            "norm_weight",
            "query_bias",
            "weight_qdata",
            "weight_scale",
            "bias",
            "output_input_scale",
            "head_dim",
            "cos",
            "sin",
            "softmax_scale",
            "key_length",
            "is_causal",
            "query_chunk_rows",
            "comm_group_size",
            "comm_group_name",
        },
        "producer_rows": {"weight_qdata", "weight_scale", "bias"},
    },
    "sparse": {
        "residual_add": (
            _kernels.convrot_int8_sparse_piper_projected_query_attention_residual_add_.default
        ),
        "producers": {
            _kernels.convrot_int8_sparse_piper_project_key.default: (
                "key",
                "key_scale",
                "key_center",
                "key_center_scale",
                "key_summary",
                "key_aux",
            ),
            _kernels.convrot_int8_sparse_piper_project_value.default: (
                "value",
                "value_scale_multiplier",
                "value_mean",
            ),
        },
        "required_args": {
            "base",
            "query_weight_qdata",
            "query_weight_scale",
            "query_norm_weight",
            "query_bias",
            "weight_qdata",
            "weight_scale",
            "bias",
            "output_input_scale",
            "coarse_gate",
            "coarse_scale",
            "gate_weight_qdata",
            "gate_weight_scale",
            "gate_bias",
            "head_slice_index",
            "num_head_slices",
            "ratio_profile",
            "cos",
            "sin",
            "softmax_scale",
            "sparse_key_blocks",
            "logical_sequence_length",
            "routing_mode",
            "query_chunk_rows",
            "block_lengths",
            "coarse_key_blocks",
            "sparse_query_blocks",
            "force_tile_ids",
            "force_tile_counts",
            "comm_group_size",
            "comm_group_name",
        },
        "producer_rows": {"weight_qdata", "weight_scale", "bias"},
    },
}


def _names(operator: torch._ops.OpOverload) -> set[str]:
    return {argument.name for argument in operator._schema.arguments}


@pytest.mark.parametrize("name", _SLICING_CONTRACTS)
def test_head_slicing_names_arguments_its_operators_take(name):
    contract = _SLICING_CONTRACTS[name]
    residual_add = contract["residual_add"]
    add_args = _names(residual_add)

    assert contract["required_args"] <= add_args
    producers = contract["producers"]
    assert "head_dim" in add_args or all("head_dim" in _names(target) for target in producers)
    for target, outputs in producers.items():
        assert contract["producer_rows"] <= _names(target)
        assert set(outputs) <= add_args
        assert len(outputs) == len(target._schema.returns)
