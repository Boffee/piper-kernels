"""Package-boundary and public-export smoke tests."""

import importlib
import subprocess
import sys
import textwrap
import typing

import pytest
import torch
import torch.nn.functional as F  # noqa: N812

import piper_kernels
import piper_kernels.attention
import piper_kernels.cache
import piper_kernels.collectives
import piper_kernels.ops
import piper_kernels.weights
import piper_kernels.weights.trellis
from piper_kernels.attention import (
    SparseIndexerKeyCache,
    SparsePiperAttention,
    merge_attention_lse,
    piper_attention,
    projected_attention,
    sparse_piper_coarse_residual,
)
from piper_kernels.cache import SlotCache
from piper_kernels.ops import (
    PreparedActivationFormat,
    causal_conv1d,
    conv3d,
    ffn,
    gated_delta_net,
    hc_prepare,
    linear,
    linear_projections,
    moe_ffn,
    moe_router,
    prepare_input,
    rms_norm,
    softplus_decay_gates,
)
from piper_kernels.weights import (
    SUPPORTED_GROUP_SIZES,
    SUPPORTED_WEIGHT_FORMATS,
    ColSlicePlan,
    ColSliceSlot,
    ConvRotInt8Tensor,
    ConvRotTrellisTensor,
    GatherSlotSpan,
    QuantizedWeight,
    RowSlicePlan,
    SlotSpan,
    StridedSlotSpan,
    WeightCapabilities,
    WeightFormatId,
    resolve_weight_format,
    shard_quantized_weight,
)


def test_public_package_exports_and_canonical_identities() -> None:
    assert piper_kernels.__name__ == "piper_kernels"
    assert piper_kernels.__all__ == [
        "attention",
        "cache",
        "collectives",
        "ops",
        "weights",
    ]

    assert piper_kernels.attention.__all__ == [
        "ProjectedAttentionBackend",
        "SparseIndexerKeyCache",
        "SparsePiperAttention",
        "SparseRouting",
        "TrellisKVPagePool",
        "freeze_trellis_kv_pages_",
        "merge_attention_lse",
        "piper_attention",
        "prepare_attention_qkv",
        "projected_attention",
        "sparse_indexer_topk",
        "sparse_piper_coarse_residual",
        "trellis_attention_decode",
        "trellis_kv_storage_specs",
        "update_sparse_indexer_keys_",
    ]
    assert piper_kernels.ops.__all__ == [
        "InputActivation",
        "LinearProjectionSpec",
        "MoERouterScoring",
        "NormGateType",
        "PreparedActivation",
        "PreparedActivationFormat",
        "ResidualScaleMode",
        "SpatialPaddingMode",
        "causal_conv1d",
        "conv3d",
        "ffn",
        "gated_delta_net",
        "hc_gate_mix",
        "hc_prepare",
        "linear",
        "linear_projections",
        "mhc_combine",
        "mhc_prepare",
        "moe_ffn",
        "moe_router",
        "prepare_input",
        "rms_norm",
        "softplus_decay_gates",
        "speculative_verify",
        "top_k_top_p_sample",
    ]
    assert piper_kernels.weights.__all__ == [
        "SUPPORTED_GROUP_SIZES",
        "SUPPORTED_WEIGHT_FORMATS",
        "ColSlicePlan",
        "ColSliceSlot",
        "ConvRotInt8Tensor",
        "ConvRotTrellisTensor",
        "GatherSlotSpan",
        "QuantizedWeight",
        "RowSlicePlan",
        "SlotSpan",
        "StridedSlotSpan",
        "WeightCapabilities",
        "WeightFormatId",
        "WeightMetadataSpec",
        "decode_weight_metadata",
        "encode_weight_metadata",
        "resolve_weight_format",
        "shard_quantized_weight",
        "trellis",
    ]
    assert piper_kernels.weights.trellis.__all__ == [
        "TrellisHessian",
        "TrellisLayout",
        "resolve_block_size",
        "supported_code_bits",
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
    assert piper_kernels.cache.__all__ == [
        "CacheMode",
        "CachePolicy",
        "SlotCache",
        "SlotCacheSpecs",
        "TieredSlab",
        "WavePlan",
        "cache_fetch_",
        "cache_plan_waves_",
        "cache_put_",
        "cache_rebalance_",
        "cache_stage_wave_",
        "slot_cache_storage_specs",
    ]

    # Operators live exclusively in their canonical domain modules (no top-level re-exports).
    for name, obj in (
        ("SparsePiperAttention", SparsePiperAttention),
        ("piper_attention", piper_attention),
        ("projected_attention", projected_attention),
        ("sparse_piper_coarse_residual", sparse_piper_coarse_residual),
    ):
        assert getattr(piper_kernels.attention, name) is obj
        assert not hasattr(piper_kernels, name)

    for name, obj in (
        ("causal_conv1d", causal_conv1d),
        ("conv3d", conv3d),
        ("ffn", ffn),
        ("gated_delta_net", gated_delta_net),
        ("linear", linear),
        ("linear_projections", linear_projections),
        ("moe_ffn", moe_ffn),
        ("moe_router", moe_router),
        ("prepare_input", prepare_input),
        ("rms_norm", rms_norm),
        ("softplus_decay_gates", softplus_decay_gates),
    ):
        assert getattr(piper_kernels.ops, name) is obj
        assert not hasattr(piper_kernels, name)

    for name, obj in (
        ("ColSlicePlan", ColSlicePlan),
        ("ColSliceSlot", ColSliceSlot),
        ("ConvRotInt8Tensor", ConvRotInt8Tensor),
        ("ConvRotTrellisTensor", ConvRotTrellisTensor),
        ("GatherSlotSpan", GatherSlotSpan),
        ("QuantizedWeight", QuantizedWeight),
        ("RowSlicePlan", RowSlicePlan),
        ("SUPPORTED_GROUP_SIZES", SUPPORTED_GROUP_SIZES),
        ("SlotSpan", SlotSpan),
        ("StridedSlotSpan", StridedSlotSpan),
        ("WeightCapabilities", WeightCapabilities),
        ("shard_quantized_weight", shard_quantized_weight),
    ):
        assert getattr(piper_kernels.weights, name) is obj

    # Domain-only and retired symbols are not leaked onto root.
    for non_root in (
        "PiperKVChunkPool",
        "ProjectedAttentionBackend",
        "SparseIndexerKeyCache",
        "TrellisKVPagePool",
        "freeze_kv_chunks_",
        "freeze_trellis_kv_pages_",
        "kv_chunk_storage_specs",
        "merge_attention_lse",
        "piper_attention_decode",
        "sparse_indexer_topk",
        "trellis_attention_decode",
        "trellis_kv_storage_specs",
        "update_sparse_indexer_keys_",
        "ConvRotInt8Tensor",
        "ConvRotTrellisTensor",
        "GgufTensor",
        "QuantizedWeight",
        "MoEWeights",
        "PreparedActivation",
        "PreparedInput",
        "linear_prepared",
        "HCActivation",
        "ResidualScaleMode",
        "hc_gate_mix",
        "hc_prepare",
        "mhc_combine",
        "mhc_prepare",
        "CollectiveMailbox",
        "SlotCache",
        "TieredSlab",
        "WavePlan",
        "all_reduce",
        "barrier",
        "cache_fetch_",
        "cache_plan_waves_",
        "cache_put_",
        "cache_rebalance_",
        "cache_stage_wave_",
        "slot_cache_storage_specs",
        "compile_options",
        "sage_attention_2pp",
        "mean_pool_block_values",
        "coarse_attention",
        "apply_coarse_attention_residual",
        "coarse_attention_residual",
    ):
        assert not hasattr(piper_kernels, non_root)

    # Removed legacy attributes on surviving domains.
    for attr in ("GgufTensor", "gguf"):
        assert not hasattr(piper_kernels.weights, attr)
    for attr in ("TrellisStorage", "resolve_layout"):
        assert not hasattr(piper_kernels.weights.trellis, attr)
    assert not hasattr(ConvRotTrellisTensor, "from_trellis_storage")
    for attr in ("MoEWeights", "MoEWeightFormat"):
        assert not hasattr(piper_kernels.ops, attr)
    assert not hasattr(QuantizedWeight, "default_active_type")
    for attr in (
        "PiperKVChunkPool",
        "freeze_kv_chunks_",
        "kv_chunk_storage_specs",
        "piper_attention_decode",
        "mean_pool_block_values",
        "coarse_attention",
        "apply_coarse_attention_residual",
        "coarse_attention_residual",
    ):
        assert not hasattr(piper_kernels.attention, attr)
    for attr in (
        "ConvActivation",
        "HCActivation",
        "convrot_int8_linear",
        "convrot_trellis_linear",
        "linear_prepared",
        "PreparedInput",
        "PreparedInputFormat",
    ):
        assert not hasattr(piper_kernels.ops, attr)

    with pytest.raises(TypeError, match=r"SlotCache\.empty"):
        SlotCache()

    default_idx_cache = SparseIndexerKeyCache.empty(1, 4, 64)
    assert default_idx_cache.device == torch.device("cpu")
    assert typing.get_args(WeightFormatId.__value__) == SUPPORTED_WEIGHT_FORMATS
    assert typing.get_args(PreparedActivationFormat.__value__) == ("dense", "convrot_int8")
    assert resolve_weight_format("convrot_int8") is ConvRotInt8Tensor
    assert resolve_weight_format("convrot_trellis") is ConvRotTrellisTensor

    with pytest.raises(ValueError, match="'silu' or None"):
        causal_conv1d(
            torch.zeros(1, 4, 8),
            torch.zeros(8, 3),
            activation="none",  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="'silu' or None"):
        hc_prepare(
            torch.zeros(1, 2, 8),
            torch.zeros(4, 16),
            torch.zeros(16, 4),
            activation="none",  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="'silu' or None"):
        gated_delta_net(
            torch.zeros(1, 1, 1, 8),
            torch.zeros(1, 1, 1, 8),
            torch.zeros(1, 1, 1, 8),
            None,
            torch.zeros(1, 1, 1),
            conv_activation="none",  # type: ignore[arg-type]
        )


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
    from piper_kernels.ops import prepare_input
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
        lambda: prepare_input(torch.ones(2, 32), weight),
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


def test_merge_attention_lse_cpu_contract() -> None:
    q = torch.randn(1, 4, 2, 64, dtype=torch.bfloat16)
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
        "piper_kernels.weights.gguf",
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
