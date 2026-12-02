"""Keep-ratio changes must preserve the complete sparse projection fusions."""

import pytest
import torch
from _accelerators import convrot_int8_sparse_output_available
from _compile_capture import TargetCapturePass

from piper_kernels import SparsePiperAttention, compile_options

from ._accuracy import assert_fusion_output_close
from .convrot_int8_sparse_piper import test_compile as int8_cases


@pytest.mark.gpu
@pytest.mark.skipif(
    not convrot_int8_sparse_output_available(),
    reason="ConvRot INT8 sparse projection and output fusion requires supported GPU",
)
@pytest.mark.parametrize("cudagraphs", [False, True])
def test_sparse_projection_and_output_reuse_graph_across_profiles(cudagraphs: bool) -> None:
    torch.manual_seed(300)
    options = compile_options(attention=True)
    model = int8_cases._SparseProjectionAttentionOutput(
        sequence_length=1024, sparse_key_blocks=12
    ).eval()
    inputs = torch.randn(
        (model.batch, model.sequence_length, model.input_features),
        device="cuda",
        dtype=torch.bfloat16,
    )
    options["triton.cudagraphs"] = cudagraphs
    capture = TargetCapturePass()
    torch._dynamo.reset()
    compiled = torch.compile(
        model, dynamic=False, fullgraph=True, options=capture.wrap_options(options)
    )
    profiles = [(index / 16, (index + 3) / 16) for index in range(1, 13)]
    # Exceed Dynamo's default eight variants, include a full physical budget,
    # then revisit earlier profiles to detect stale configuration in fused ops.
    profiles += [(1.0, 1.0), profiles[0], profiles[7]]
    specialization_count = None
    with int8_cases._reset_attention_kernel_cache() as attention_kernel, torch.no_grad():
        for profile in profiles:
            model.sparse_attention = SparsePiperAttention(profile, routing="mean")
            expected, _attention = int8_cases._run_explicit_attention_output(
                model, inputs, model.cos, model.sin, model.sparse_key_blocks
            )
            actual = compiled(inputs)
            assert_fusion_output_close(actual, expected)
            current_count = int8_cases._compiled_specialization_count(attention_kernel)
            if specialization_count is None:
                specialization_count = current_count
                assert specialization_count > 0
            assert current_count == specialization_count
    assert capture.calls == 1
    target = (
        torch.ops.piper_kernels.convrot_int8_sparse_piper_projected_query_attention_output.default
    )
    assert capture.targets.count(target) == 1
    assert torch.ops.piper_kernels.sparse_piper_attention.default not in capture.targets
