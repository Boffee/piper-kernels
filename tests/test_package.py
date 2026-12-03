"""Package-boundary and public-export smoke tests."""

import importlib
import subprocess
import sys
import textwrap

import pytest
import torch
import torch.nn.functional as F  # noqa: N812

import piper_kernels
import piper_kernels.attention
import piper_kernels.collectives
import piper_kernels.ops
import piper_kernels.weights
import piper_kernels.weights.gguf
import piper_kernels.weights.trellis
from piper_kernels import (
    SparsePiperAttention,
    causal_conv1d,
    conv3d,
    ffn,
    gated_delta_net,
    linear_prepared,
    linear_projections,
    moe_ffn,
    piper_attention,
    piper_attention_decode,
    prepare_input,
    projected_attention,
    rms_norm,
    softplus_decay_gates,
    sparse_piper_coarse_residual,
)
from piper_kernels.attention import (
    PiperKVChunkPool,
    freeze_kv_chunks_,
    kv_chunk_storage_specs,
    merge_attention_lse,
)
from piper_kernels.weights import (
    SUPPORTED_GROUP_SIZES,
    ByteRange,
    ConvRotInt8Tensor,
    ConvRotTrellisTensor,
    GgufTensor,
    QuantizedWeight,
    RowSlicePlan,
    SlotSpan,
    WeightCapabilities,
    shard_quantized_weight,
    trellis_row_shard_byte_range,
)


def test_public_package_exports_and_canonical_identities() -> None:
    assert piper_kernels.__name__ == "piper_kernels"
    assert piper_kernels.__all__ == [
        "SparsePiperAttention",
        "attention",
        "causal_conv1d",
        "collectives",
        "conv3d",
        "ffn",
        "gated_delta_net",
        "linear_prepared",
        "linear_projections",
        "moe_ffn",
        "ops",
        "piper_attention",
        "piper_attention_decode",
        "prepare_input",
        "projected_attention",
        "rms_norm",
        "softplus_decay_gates",
        "sparse_piper_coarse_residual",
        "weights",
    ]

    assert piper_kernels.attention.__all__ == [
        "PiperKVChunkPool",
        "ProjectedAttentionBackend",
        "SparsePiperAttention",
        "TrellisKVPagePool",
        "freeze_kv_chunks_",
        "freeze_trellis_kv_pages_",
        "kv_chunk_storage_specs",
        "merge_attention_lse",
        "piper_attention",
        "piper_attention_decode",
        "projected_attention",
        "sparse_piper_coarse_residual",
        "trellis_attention_decode",
        "trellis_kv_storage_specs",
    ]
    assert piper_kernels.ops.__all__ == [
        "ConvActivation",
        "LinearProjectionSpec",
        "MoEActivation",
        "MoEWeightFormat",
        "MoEWeights",
        "NormGateType",
        "PreparedInput",
        "PreparedInputFormat",
        "SpatialPaddingMode",
        "causal_conv1d",
        "conv3d",
        "ffn",
        "gated_delta_net",
        "linear_prepared",
        "linear_projections",
        "moe_ffn",
        "prepare_input",
        "rms_norm",
        "softplus_decay_gates",
    ]
    assert piper_kernels.weights.__all__ == [
        "SUPPORTED_GROUP_SIZES",
        "ByteRange",
        "ConvRotInt8Tensor",
        "ConvRotTrellisTensor",
        "GgufTensor",
        "QuantizedWeight",
        "RowSlicePlan",
        "SlotSpan",
        "WeightCapabilities",
        "gguf",
        "shard_quantized_weight",
        "trellis",
        "trellis_row_shard_byte_range",
    ]
    assert piper_kernels.weights.trellis.__all__ == [
        "TrellisHessian",
        "TrellisLayout",
        "TrellisStorage",
        "resolve_block_size",
        "resolve_layout",
    ]
    assert piper_kernels.weights.gguf.__all__ == [
        "GGUF_QUANT_SIZES",
        "SUPPORTED_GGUF_QUANT_TYPES",
        "GGUFQuantizationType",
        "logical_shape",
    ]
    assert piper_kernels.collectives.__all__ == [
        "CollectiveCapabilities",
        "CollectiveMailbox",
        "CollectiveMailboxSpecs",
        "CollectiveOp",
        "CollectiveTransport",
        "all_gather",
        "all_reduce",
        "barrier",
        "collective_capabilities",
        "collective_mailbox_specs",
        "reduce_scatter",
    ]

    # Top-level headline ops are exact re-exports from their canonical domain module.
    for name, obj in (
        ("SparsePiperAttention", SparsePiperAttention),
        ("piper_attention", piper_attention),
        ("piper_attention_decode", piper_attention_decode),
        ("projected_attention", projected_attention),
        ("sparse_piper_coarse_residual", sparse_piper_coarse_residual),
    ):
        assert getattr(piper_kernels, name) is obj
        assert getattr(piper_kernels.attention, name) is obj

    for name, obj in (
        ("causal_conv1d", causal_conv1d),
        ("conv3d", conv3d),
        ("ffn", ffn),
        ("gated_delta_net", gated_delta_net),
        ("linear_prepared", linear_prepared),
        ("linear_projections", linear_projections),
        ("moe_ffn", moe_ffn),
        ("prepare_input", prepare_input),
        ("rms_norm", rms_norm),
        ("softplus_decay_gates", softplus_decay_gates),
    ):
        assert getattr(piper_kernels, name) is obj
        assert getattr(piper_kernels.ops, name) is obj

    for name, obj in (
        ("ByteRange", ByteRange),
        ("ConvRotInt8Tensor", ConvRotInt8Tensor),
        ("ConvRotTrellisTensor", ConvRotTrellisTensor),
        ("GgufTensor", GgufTensor),
        ("QuantizedWeight", QuantizedWeight),
        ("RowSlicePlan", RowSlicePlan),
        ("SUPPORTED_GROUP_SIZES", SUPPORTED_GROUP_SIZES),
        ("SlotSpan", SlotSpan),
        ("WeightCapabilities", WeightCapabilities),
        ("shard_quantized_weight", shard_quantized_weight),
        ("trellis_row_shard_byte_range", trellis_row_shard_byte_range),
    ):
        assert getattr(piper_kernels.weights, name) is obj

    # Domain-only symbols are not leaked onto root.
    for non_root in (
        "PiperKVChunkPool",
        "ProjectedAttentionBackend",
        "TrellisKVPagePool",
        "freeze_kv_chunks_",
        "freeze_trellis_kv_pages_",
        "kv_chunk_storage_specs",
        "merge_attention_lse",
        "trellis_attention_decode",
        "trellis_kv_storage_specs",
        "ConvRotInt8Tensor",
        "ConvRotTrellisTensor",
        "GgufTensor",
        "QuantizedWeight",
        "MoEWeights",
        "PreparedInput",
        "CollectiveMailbox",
        "all_reduce",
        "barrier",
        "compile_options",
        "sage_attention_2pp",
        "mean_pool_block_values",
        "coarse_attention",
        "apply_coarse_attention_residual",
        "coarse_attention_residual",
    ):
        assert not hasattr(piper_kernels, non_root)

    # Removed legacy attributes on surviving domains.
    for attr in ("GgufTensor", "validate_storage"):
        assert not hasattr(piper_kernels.weights.gguf, attr)
    for attr in (
        "mean_pool_block_values",
        "coarse_attention",
        "apply_coarse_attention_residual",
        "coarse_attention_residual",
    ):
        assert not hasattr(piper_kernels.attention, attr)
    for attr in ("convrot_int8_linear", "convrot_trellis_linear"):
        assert not hasattr(piper_kernels.ops, attr)


def test_import_avoids_cuda_probes_is_torchao_free_and_rejects_cpu_compute() -> None:
    script = """
    import builtins
    import importlib.util
    import torch
    import torch.nn.functional as F

    original_import = builtins.__import__
    original_find_spec = importlib.util.find_spec

    def guarded_import(name, *args, **kwargs):
        if name == "torchao" or name.startswith("torchao."):
            raise ModuleNotFoundError(f"{name} intentionally unavailable", name=name)
        return original_import(name, *args, **kwargs)

    def guarded_find_spec(name, *args, **kwargs):
        if name == "torchao" or name.startswith("torchao."):
            return None
        return original_find_spec(name, *args, **kwargs)

    builtins.__import__ = guarded_import
    importlib.util.find_spec = guarded_find_spec

    orig_cap = torch.cuda.get_device_capability
    orig_prop = torch.cuda.get_device_properties
    torch.cuda.get_device_capability = lambda *_a: (_ for _ in ()).throw(AssertionError("probe"))
    torch.cuda.get_device_properties = lambda *_a: (_ for _ in ()).throw(AssertionError("probe"))

    import piper_kernels
    from piper_kernels.weights import ConvRotInt8Tensor

    weight = ConvRotInt8Tensor.from_quantized(
        torch.ones(7, 32, dtype=torch.int8),
        torch.ones(7, 1),
        group_size=16,
        logical_dtype=torch.float32,
    )
    qdata_before = weight.qdata.clone()
    scale_before = weight.scale.clone()
    for call in (
        lambda: F.linear(torch.ones(2, 32), weight),
        lambda: piper_kernels.prepare_input(torch.ones(2, 32), weight),
        lambda: weight.add_(torch.ones(7, 32)),
        lambda: weight.addmm_(torch.ones(7, 2), torch.ones(2, 32)),
    ):
        try:
            call()
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError on CPU compute")
    assert torch.equal(weight.qdata, qdata_before)
    assert torch.equal(weight.scale, scale_before)
    assert hasattr(torch.ops.piper_kernels, "convrot_int8_prepare_input")

    torch.cuda.get_device_capability, torch.cuda.get_device_properties = orig_cap, orig_prop
    """
    subprocess.run([sys.executable, "-c", textwrap.dedent(script)], check=True)


def test_kv_cache_cpu_storage_and_rejection_contracts() -> None:
    specs = kv_chunk_storage_specs(2, 2, 64, device="cpu", kv_dtype=torch.uint8)
    assert specs["key_scale"] == ((2, 2, 16), torch.float32)
    pool = PiperKVChunkPool.empty(2, 2, 64, device="cpu", kv_dtype=torch.uint8)
    pool_versions = (
        pool.key_int8._version,
        pool.key_scale._version,
        pool.key_center._version,
        pool.value_int8._version,
        pool.value_scale._version,
        pool.value_mean._version,
    )
    key = torch.randn(1, 2, 1024, 64, dtype=torch.bfloat16)
    value = torch.randn_like(key)
    slots = torch.tensor([1], dtype=torch.int32)
    with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
        freeze_kv_chunks_(key, value, pool, slots)
    assert (
        pool.key_int8._version,
        pool.key_scale._version,
        pool.key_center._version,
        pool.value_int8._version,
        pool.value_scale._version,
        pool.value_mean._version,
    ) == pool_versions

    q = torch.randn(1, 4, 2, 64, dtype=torch.bfloat16)
    c2s = torch.tensor([[1]], dtype=torch.int32)
    nc = torch.tensor([1], dtype=torch.int32)
    tk = torch.randn(1, 2, 4, 64, dtype=torch.bfloat16)
    tv = torch.randn_like(tk)
    tl = torch.tensor([4], dtype=torch.int32)
    with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
        piper_attention_decode(
            q, pool, c2s, nc, tail_key=tk, tail_value=tv, tail_len=tl, return_lse=True
        )

    out = torch.randn_like(q)
    lse = torch.randn(1, 4, 2, dtype=torch.float32)
    merged_out, merged_lse = merge_attention_lse(
        [out, torch.full_like(out, float("nan"))],
        [lse, torch.full_like(lse, -float("inf"))],
    )
    assert merged_out.shape == q.shape
    assert merged_lse.shape == lse.shape
    assert torch.isfinite(merged_out).all()
    assert torch.isfinite(merged_lse).all()


def test_removed_legacy_packages_and_ops_are_absent() -> None:
    removed_modules = (
        # Replaced top-level domains & legacy packages
        "piper_kernels.convrot",
        "piper_kernels.fusions",
        "piper_kernels.linear",
        "piper_kernels.ffn",
        "piper_kernels.moe",
        "piper_kernels.conv3d",
        "piper_kernels.recurrent",
        "piper_kernels.trellis",
        "piper_kernels.gguf",
        "piper_kernels.stochastic_quantization",
        # Replaced nested public paths
        "piper_kernels.attention.piper_attention",
        "piper_kernels.attention.sparse_piper_attention",
        "piper_kernels.attention.kernels",
        "piper_kernels.attention.scheduling",
        "piper_kernels.attention.sage_attention_2pp",
        "piper_kernels.weights.convrot",
        "piper_kernels.weights.convrot.int8",
        "piper_kernels.weights.convrot.trellis",
        "piper_kernels.weights.sharding",
        "piper_kernels.weights.gguf.tensor",
        "piper_kernels.collectives.triton",
        "piper_kernels.collectives.reference",
        # Removed FX compiler, NVFP4, distributed, and model specializations
        "piper_kernels.compiler",
        "piper_kernels._inductor_options",
        "piper_kernels._fx",
        "piper_kernels._distributed",
        "piper_kernels.weights._fsdp",
        "piper_kernels.weights.nvfp4",
        "piper_kernels.specializations",
    )
    for removed in removed_modules:
        with pytest.raises(ModuleNotFoundError) as error:
            importlib.import_module(removed)
        assert error.value.name is not None
        assert removed.startswith(error.value.name)

    for op_name in (
        "residual_add_",
        "convrot_int8_piper_project_query",
        "convrot_int8_sparse_piper_project_query",
        "convrot_int8_sparse_piper_attention_output",
        "convrot_int8_sparse_piper_projected_query_attention_output_",
        "piper_attention_from_quantized_query",
        "piper_attention_from_quantized",
        "sparse_piper_attention_from_quantized",
        "sparse_piper_coarse_residual",
        "convrot_int8_sparse_piper_gather_project_kv",
        "convrot_int8_group_norm_silu_conv3d",
        "nvfp4_linear",
        "nvfp4_ffn",
        "sage_attention_2pp",
    ):
        assert not hasattr(torch.ops.piper_kernels, op_name)

    # Sanity check F.linear dispatch registers cleanly without legacy wrapper exports.
    weight = ConvRotInt8Tensor.from_quantized(
        torch.ones(4, 16, dtype=torch.int8, device="meta"),
        torch.ones(4, 1, device="meta"),
        group_size=16,
        logical_dtype=torch.bfloat16,
    )
    out = F.linear(torch.empty(2, 16, dtype=torch.bfloat16, device="meta"), weight)
    assert out.shape == (2, 4)
