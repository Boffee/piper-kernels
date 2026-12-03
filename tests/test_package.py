"""Package-boundary smoke tests."""

import importlib
import subprocess
import sys
import textwrap

import pytest
import torch

import piper_kernels
import piper_kernels.attention
import piper_kernels.attention.piper_attention
import piper_kernels.attention.sparse_piper_attention
import piper_kernels.conv3d.convrot.int8
import piper_kernels.ffn
import piper_kernels.fusions
import piper_kernels.fusions.convrot_int8_piper
import piper_kernels.fusions.convrot_int8_sparse_piper
import piper_kernels.fusions.residual_updates
import piper_kernels.linear
import piper_kernels.linear.convrot
import piper_kernels.linear.convrot.int8
import piper_kernels.linear.convrot.trellis
import piper_kernels.moe
import piper_kernels.recurrent
from piper_kernels import (
    PiperKVChunkPool,
    SparsePiperAttention,
    apply_coarse_attention_residual,
    causal_conv1d,
    coarse_attention,
    coarse_attention_residual,
    compile_options,
    freeze_kv_chunks_,
    gated_delta_net,
    kv_chunk_storage_specs,
    mean_pool_block_values,
    merge_attention_lse,
    piper_attention,
    piper_attention_decode,
    projected_attention,
    rms_norm,
    softplus_decay_gates,
    sparse_piper_coarse_residual,
)
from piper_kernels.ffn import ffn
from piper_kernels.linear.convrot import convrot_int8_linear
from piper_kernels.linear.convrot.trellis import convrot_trellis_linear
from piper_kernels.weights import (
    QuantizedWeight,
    RowSlicePlan,
    SlotSpan,
    WeightCapabilities,
    sharding,
)
from piper_kernels.weights.convrot import SUPPORTED_GROUP_SIZES
from piper_kernels.weights.convrot.int8 import ConvRotInt8Tensor
from piper_kernels.weights.gguf import GgufTensor


def test_removed_convrot_root_package_is_not_importable() -> None:
    with pytest.raises(ModuleNotFoundError) as error:
        importlib.import_module("piper_kernels.convrot")

    assert error.value.name == "piper_kernels.convrot"


def test_ffn_package_exports_and_legacy_fusion_removed() -> None:
    assert piper_kernels.ffn.__name__ == "piper_kernels.ffn"
    assert piper_kernels.ffn.ffn is ffn
    assert piper_kernels.ffn.__all__ == ["ffn"]
    with pytest.raises(ModuleNotFoundError) as error:
        importlib.import_module("piper_kernels.fusions.ffn")
    assert error.value.name == "piper_kernels.fusions.ffn"


def test_convrot_int8_shared_ops_avoid_cuda_probes_and_reject_cpu_compute() -> None:
    script = """
import sys

import torch
orig_cap = torch.cuda.get_device_capability
orig_prop = torch.cuda.get_device_properties
torch.cuda.get_device_capability = lambda *_a: (_ for _ in ()).throw(AssertionError("probe"))
torch.cuda.get_device_properties = lambda *_a: (_ for _ in ()).throw(AssertionError("probe"))
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.weights.convrot.int8 import ConvRotInt8Tensor
from piper_kernels.linear.convrot import convrot_int8_linear
from piper_kernels.linear.convrot.int8 import _backend, _generic, _ops
import piper_kernels.fusions.convrot_int8_sparse_piper._backend as sparse_proj_backend
from piper_kernels._residual import ResidualAdd, validate_residual_add
residual_input = torch.ones(2, 32)
validate_residual_add(
    residual_input,
    ResidualAdd(residual_input, torch.ones(1, 32), torch.zeros(2, dtype=torch.int64), False),
    32,
)

weight = ConvRotInt8Tensor.from_quantized(
    torch.ones(7, 32, dtype=torch.int8), torch.ones(7, 1),
    group_size=16, logical_dtype=torch.float32,
)
assert _backend.select_linear_backend(torch.ones(1)) is None
assert _backend.select_linear_backend_for_target(AcceleratorTarget("cuda", "sm120")) is not None
assert _backend.select_linear_backend_for_target(AcceleratorTarget("hip", "gfx1201")) is not None
assert sparse_proj_backend.select_projection_backend(torch.ones(1)) is None
assert hasattr(torch.ops.piper_kernels, "convrot_int8_prepare_input")
assert _generic._triton_backend is not None
from piper_kernels.fusions.convrot_int8_projection._validation import validate_qk_projection_inputs
assert validate_qk_projection_inputs(
    torch.ones(1, 64, 32, dtype=torch.int8),
    torch.ones(1, 64),
    torch.ones(128, 32, dtype=torch.int8),
    torch.ones(128, 1),
    torch.ones(128, dtype=torch.bfloat16),
    torch.ones(64, 96),
    torch.zeros(64, 96),
    norm_epsilon=1e-6,
    name="Q",
) == (1, 64, 1)
assert "piper_kernels.fusions.attention._projected_qk_compile" not in sys.modules
assert "piper_kernels.linear._compile_fx" not in sys.modules
from piper_kernels.attention.piper_attention._nvidia import policy as n_pol
sm120 = AcceleratorTarget("cuda", "sm120")
n_plan = n_pol.select_execution_plan(sm120, head_dim=128, is_causal=False, query_length=128)
assert isinstance(n_plan, n_pol.PiperAttentionExecutionPlan)
qdata_before = weight.qdata.clone()
scale_before = weight.scale.clone()
for call in (
    lambda: convrot_int8_linear(torch.ones(2, 32), weight),
    lambda: _ops.prepare_input(torch.ones(2, 32), 16),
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
torch.cuda.get_device_capability, torch.cuda.get_device_properties = orig_cap, orig_prop
"""
    subprocess.run([sys.executable, "-c", script], check=True)


def test_compile_options_is_lazy_and_torchao_free() -> None:
    script = """
import builtins
import importlib.util
import sys

original_import = builtins.__import__
original_find_spec = importlib.util.find_spec
blocked = ("torchao",)

def guarded_import(name, *args, **kwargs):
    if any(name == pkg or name.startswith(pkg + ".") for pkg in blocked):
        raise ModuleNotFoundError(f"{name} intentionally unavailable", name=name)
    return original_import(name, *args, **kwargs)

def guarded_find_spec(name, *args, **kwargs):
    if any(name == pkg or name.startswith(pkg + ".") for pkg in blocked):
        return None
    return original_find_spec(name, *args, **kwargs)

builtins.__import__ = guarded_import
importlib.util.find_spec = guarded_find_spec

import piper_kernels
assert "piper_kernels._inductor_options" not in sys.modules

options = piper_kernels.compile_options(
    attention=True,
    attention_output=True,
    residual_updates=True,
)
assert options["allow_buffer_reuse"] is False
assert "pre_grad_custom_pass" not in options
post = options["post_grad_custom_pre_pass"]
assert isinstance(post, tuple) and len(post) == 1
assert post[0].uuid()

for forbidden_prefix in (
    "torchao",
    "piper_kernels.linear",
    "piper_kernels.conv3d",
    "piper_kernels.fusions",
    "piper_kernels.attention.sparse_piper_attention._quantized_dispatch",
):
    assert not any(
        mod == forbidden_prefix or mod.startswith(forbidden_prefix + ".")
        for mod in sys.modules
    ), f"unexpected eager import of {forbidden_prefix}"
"""
    subprocess.run([sys.executable, "-c", script], check=True)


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


@pytest.mark.parametrize("family", ["sparse_piper", "projection"])
def test_convrot_int8_fusion_packages_have_explicit_names(family: str) -> None:
    current = f"piper_kernels.fusions.convrot_int8_{family}"
    assert importlib.import_module(current).__name__ == current
    previous = f"piper_kernels.fusions.convrot_{family}"
    with pytest.raises(ModuleNotFoundError) as error:
        importlib.import_module(previous)
    assert error.value.name == previous


def test_subpackages_keep_compiler_modules_lazy_on_import() -> None:
    script = """
import sys
import piper_kernels.conv3d
import piper_kernels.linear.convrot
import piper_kernels.linear.convrot.trellis
import piper_kernels.ffn
import piper_kernels.moe
import piper_kernels.fusions.residual_updates
import piper_kernels.fusions.convrot_int8_piper
import piper_kernels.fusions.convrot_int8_sparse_piper

for forbidden in (
    "piper_kernels.compiler",
    "piper_kernels._inductor_options",
    "piper_kernels.conv3d.convrot.int8.triton",
    "piper_kernels.linear.convrot.trellis._compile",
    "piper_kernels.ffn._convrot_int8",
    "piper_kernels.moe._compile",
    "piper_kernels.moe.triton",
    "piper_kernels.fusions.residual_updates._compile",
    "piper_kernels.fusions.convrot_int8_piper._compile",
    "piper_kernels.fusions.convrot_int8_piper._output_compile",
    "piper_kernels.fusions.convrot_int8_sparse_piper._compile",
    "piper_kernels.fusions.convrot_int8_sparse_piper._output_compile",
):
    assert forbidden not in sys.modules, f"unexpected eager import: {forbidden}"
"""
    subprocess.run([sys.executable, "-c", script], check=True)


def test_sparse_attention_does_not_load_convrot() -> None:
    script = """
import sys
import piper_kernels.attention.sparse_piper_attention

assert "piper_kernels.linear.convrot" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", script], check=True)


def test_convrot_int8_projection_does_not_load_sparse_piper_fusion() -> None:
    script = """
import sys
import piper_kernels.fusions.convrot_int8_projection.triton

assert "piper_kernels.fusions.convrot_int8_sparse_piper._compile" not in sys.modules
assert "piper_kernels.fusions.convrot_int8_sparse_piper.query" not in sys.modules
assert "piper_kernels.fusions.convrot_int8_sparse_piper.key" not in sys.modules
assert "piper_kernels.attention.sparse_piper_attention._quantized_dispatch" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", script], check=True)


def test_public_packages_import() -> None:
    assert piper_kernels.__name__ == "piper_kernels"
    assert piper_kernels.PiperKVChunkPool is PiperKVChunkPool
    assert piper_kernels.compile_options is compile_options
    assert piper_kernels.freeze_kv_chunks_ is freeze_kv_chunks_
    assert piper_kernels.kv_chunk_storage_specs is kv_chunk_storage_specs
    assert piper_kernels.merge_attention_lse is merge_attention_lse
    assert piper_kernels.piper_attention is piper_attention
    assert piper_kernels.piper_attention_decode is piper_attention_decode
    assert piper_kernels.projected_attention is projected_attention
    assert piper_kernels.attention.projected_attention is projected_attention
    assert piper_kernels.attention.__all__ == ["projected_attention"]
    assert piper_kernels.SparsePiperAttention is SparsePiperAttention
    assert piper_kernels.apply_coarse_attention_residual is apply_coarse_attention_residual
    assert piper_kernels.coarse_attention is coarse_attention
    assert piper_kernels.coarse_attention_residual is coarse_attention_residual
    assert piper_kernels.mean_pool_block_values is mean_pool_block_values
    assert piper_kernels.sparse_piper_coarse_residual is sparse_piper_coarse_residual
    assert piper_kernels.__all__ == [
        "PiperKVChunkPool",
        "SparsePiperAttention",
        "apply_coarse_attention_residual",
        "causal_conv1d",
        "coarse_attention",
        "coarse_attention_residual",
        "compile_options",
        "freeze_kv_chunks_",
        "gated_delta_net",
        "kv_chunk_storage_specs",
        "mean_pool_block_values",
        "merge_attention_lse",
        "piper_attention",
        "piper_attention_decode",
        "projected_attention",
        "rms_norm",
        "softplus_decay_gates",
        "sparse_piper_coarse_residual",
    ]
    assert piper_kernels.attention.__name__ == "piper_kernels.attention"
    assert piper_kernels.attention.piper_attention.__name__ == (
        "piper_kernels.attention.piper_attention"
    )
    assert piper_kernels.attention.sparse_piper_attention.__name__ == (
        "piper_kernels.attention.sparse_piper_attention"
    )
    assert piper_kernels.fusions.__name__ == "piper_kernels.fusions"
    assert piper_kernels.fusions.convrot_int8_sparse_piper.__name__ == (
        "piper_kernels.fusions.convrot_int8_sparse_piper"
    )
    assert piper_kernels.linear.__name__ == "piper_kernels.linear"
    assert piper_kernels.linear.convrot.__name__ == "piper_kernels.linear.convrot"
    assert piper_kernels.linear.convrot.int8.__name__ == "piper_kernels.linear.convrot.int8"
    assert piper_kernels.weights.convrot.SUPPORTED_GROUP_SIZES is SUPPORTED_GROUP_SIZES
    assert piper_kernels.weights.convrot.int8.ConvRotInt8Tensor is ConvRotInt8Tensor
    assert piper_kernels.linear.convrot.convrot_int8_linear is convrot_int8_linear
    assert convrot_int8_linear.__module__ == "piper_kernels.linear.convrot.int8._functional"
    assert not hasattr(piper_kernels.linear.convrot, "convrot_linear")
    assert not hasattr(piper_kernels.linear.convrot, "convrot_compile_options")
    assert not hasattr(piper_kernels.linear.convrot, "convrot_int8_compile_options")
    assert not hasattr(piper_kernels.conv3d.convrot.int8, "convrot_int8_conv3d_compile_options")
    assert not hasattr(piper_kernels.fusions.residual_updates, "residual_updates_compile_options")
    assert not hasattr(
        piper_kernels.fusions.convrot_int8_piper, "convrot_int8_piper_compile_options"
    )
    assert not hasattr(
        piper_kernels.fusions.convrot_int8_sparse_piper, "convrot_int8_sparse_piper_compile_options"
    )
    assert not hasattr(piper_kernels.linear.convrot.int8, "convrot_int8_linear")
    assert not hasattr(piper_kernels.linear.convrot, "linear_input_act")
    assert not hasattr(piper_kernels.linear.convrot.int8, "linear_input_act")
    assert piper_kernels.linear.convrot.__all__ == [
        "convrot_int8_linear",
    ]
    assert not hasattr(piper_kernels.linear.convrot.int8, "ConvRotInt8Tensor")


def test_recurrent_package_exports() -> None:
    assert piper_kernels.recurrent.__name__ == "piper_kernels.recurrent"
    assert piper_kernels.causal_conv1d is causal_conv1d
    assert piper_kernels.gated_delta_net is gated_delta_net
    assert piper_kernels.rms_norm is rms_norm
    assert piper_kernels.softplus_decay_gates is softplus_decay_gates
    assert piper_kernels.recurrent.causal_conv1d is causal_conv1d
    assert piper_kernels.recurrent.gated_delta_net is gated_delta_net
    assert piper_kernels.recurrent.rms_norm is rms_norm
    assert piper_kernels.recurrent.softplus_decay_gates is softplus_decay_gates
    assert piper_kernels.recurrent.__all__ == [
        "ConvActivation",
        "NormGateType",
        "causal_conv1d",
        "gated_delta_net",
        "rms_norm",
        "softplus_decay_gates",
    ]


def test_convrot_trellis_package_exports() -> None:
    assert piper_kernels.linear.convrot.trellis.__name__ == "piper_kernels.linear.convrot.trellis"
    assert piper_kernels.linear.convrot.trellis.convrot_trellis_linear is convrot_trellis_linear
    assert piper_kernels.linear.convrot.trellis.__all__ == [
        "convrot_trellis_linear",
    ]


def test_linear_prepared_public_exports() -> None:
    assert piper_kernels.linear.__all__ == [
        "LinearProjectionSpec",
        "PreparedInput",
        "PreparedInputFormat",
        "linear_prepared",
        "linear_projections",
        "prepare_input",
    ]
    for name in piper_kernels.linear.__all__:
        assert hasattr(piper_kernels.linear, name)
    for removed_attr in ("PreparedLinearFormat", "PreparedLinearInput", "prepare_linear_input"):
        assert not hasattr(piper_kernels.linear, removed_attr)
    for removed in (
        "piper_kernels.linear._preparation_sharing",
        "piper_kernels.linear._input_activation_compile",
        "piper_kernels.linear.convrot.int8._compile",
        "piper_kernels.linear.convrot.int8._distributed_compile",
    ):
        with pytest.raises(ModuleNotFoundError) as error:
            importlib.import_module(removed)
        assert error.value.name == removed


def test_moe_package_exports() -> None:
    assert piper_kernels.moe.__name__ == "piper_kernels.moe"
    assert piper_kernels.moe.__all__ == [
        "MoEActivation",
        "MoEWeightFormat",
        "MoEWeights",
        "PreparedInput",
        "moe_ffn",
        "prepare_input",
    ]
    for name in piper_kernels.moe.__all__:
        assert hasattr(piper_kernels.moe, name)
    for removed_attr in ("PreparedMoEInput", "prepare_moe_input"):
        assert not hasattr(piper_kernels.moe, removed_attr)
    assert piper_kernels.moe.PreparedInput is piper_kernels.linear.PreparedInput
    assert piper_kernels.moe.prepare_input is piper_kernels.linear.prepare_input


def test_compiler_module_public_exports_and_lazy_imports() -> None:
    script = """
    import sys

    import piper_kernels.compiler as compiler

    assert set(compiler.__all__) == {
        "argument_metadata",
        "bind_arguments",
        "bind_call",
        "call_in_schema_order",
        "compile_options",
        "node_tensor_metadata",
        "schema_name",
    }
    for name in (
        "argument_metadata",
        "bind_arguments",
        "bind_call",
        "call_in_schema_order",
        "node_tensor_metadata",
        "schema_name",
    ):
        assert callable(getattr(compiler, name))
    assert not hasattr(compiler, "GraphPassHook")
    assert not hasattr(compiler, "add_pre_grad_hook")
    assert "piper_kernels._inductor_options" not in sys.modules
    assert not any(mod.startswith("piper_kernels.linear") for mod in sys.modules)

    assert callable(compiler.compile_options)
    assert not any(mod.startswith("piper_kernels.linear") for mod in sys.modules)
    """
    subprocess.run([sys.executable, "-c", textwrap.dedent(script)], check=True)


def test_weights_public_exports() -> None:
    assert piper_kernels.weights.__all__ == [
        "QuantizedWeight",
        "RowSlicePlan",
        "SlotSpan",
        "WeightCapabilities",
    ]
    assert piper_kernels.weights.QuantizedWeight is QuantizedWeight
    assert piper_kernels.weights.RowSlicePlan is RowSlicePlan
    assert piper_kernels.weights.SlotSpan is SlotSpan
    assert piper_kernels.weights.WeightCapabilities is WeightCapabilities
    assert piper_kernels.weights.gguf.GgufTensor is GgufTensor
    assert piper_kernels.weights.gguf.__all__ == ["GgufTensor", "validate_storage"]
    assert sharding.__all__ == [
        "ByteRange",
        "shard_quantized_weight",
        "trellis_row_shard_byte_range",
    ]
    assert hasattr(sharding, "ByteRange")
    assert hasattr(sharding, "shard_quantized_weight")
    assert hasattr(sharding, "trellis_row_shard_byte_range")


def test_removed_distributed_and_fsdp_modules_are_absent() -> None:
    for removed in (
        "piper_kernels._distributed",
        "piper_kernels.weights._fsdp",
        "piper_kernels.fusions.attention._distributed_fold",
        "piper_kernels.fusions.convrot_int8_piper.distributed_output",
        "piper_kernels.fusions.convrot_int8_sparse_piper._distributed_compile",
        "piper_kernels.fusions.convrot_int8_sparse_piper.distributed_output",
        "piper_kernels.fusions.convrot_int8_sparse_piper.kv_gather",
    ):
        with pytest.raises(ModuleNotFoundError) as error:
            importlib.import_module(removed)
        assert error.value.name == removed
    assert not hasattr(torch.ops.piper_kernels, "convrot_int8_sparse_piper_gather_project_kv")


def test_removed_nvfp4_modules_and_ops_are_absent() -> None:
    for removed in (
        "piper_kernels.weights.nvfp4",
        "piper_kernels.weights.convrot.nvfp4",
        "piper_kernels.linear.nvfp4",
        "piper_kernels.linear.convrot.nvfp4",
        "piper_kernels.ffn._nvfp4",
        "piper_kernels.moe._nvfp4_triton",
        "piper_kernels.fusions.nvfp4_sparse_piper",
    ):
        with pytest.raises(ModuleNotFoundError) as error:
            importlib.import_module(removed)
        assert error.value.name == removed
    for op_name in (
        "nvfp4_linear",
        "nvfp4_prepare_input",
        "nvfp4_linear_prepared",
        "nvfp4_add_",
        "nvfp4_addmm_",
        "nvfp4_ffn",
        "nvfp4_ffn_update_",
        "nvfp4_sparse_piper_project_query",
        "nvfp4_sparse_piper_project_key",
        "nvfp4_sparse_piper_project_value",
        "nvfp4_sparse_piper_attention_output",
        "nvfp4_sparse_piper_projected_query_attention_output",
        "nvfp4_sparse_piper_projected_query_attention_residual_add",
    ):
        assert not hasattr(torch.ops.piper_kernels, op_name)


def test_collectives_package_exports_and_lazy_triton_import() -> None:
    script = """
    import sys

    import piper_kernels.collectives as collectives

    assert collectives.__all__ == [
        "CollectiveCapabilities",
        "CollectiveMailbox",
        "CollectiveMailboxSpecs",
        "CollectiveTransport",
        "all_reduce",
        "barrier",
        "collective_capabilities",
        "collective_mailbox_specs",
    ]
    for name in collectives.__all__:
        assert hasattr(collectives, name)
    assert "piper_kernels.collectives.triton" not in sys.modules
    """
    subprocess.run([sys.executable, "-c", textwrap.dedent(script)], check=True)


def test_conv3d_public_exports_and_removed_h3_specializations() -> None:
    assert piper_kernels.conv3d.__all__ == [
        "SpatialPaddingMode",
        "conv3d",
    ]
    for name in piper_kernels.conv3d.__all__:
        assert hasattr(piper_kernels.conv3d, name)
    for removed_attr in ("ConvRotInt8Conv3d", "SpatialPadding", "conv3d", "group_norm_silu_conv3d"):
        assert not hasattr(piper_kernels.conv3d.convrot.int8, removed_attr)
    for removed in (
        "piper_kernels.specializations",
        "piper_kernels.specializations.minimax_h3_vae",
        "piper_kernels.conv3d.convrot.int8._compile",
        "piper_kernels.conv3d.convrot.int8.module",
    ):
        with pytest.raises(ModuleNotFoundError) as error:
            importlib.import_module(removed)
        assert error.value.name is not None
        assert removed.startswith(error.value.name)
    assert not hasattr(torch.ops.piper_kernels, "convrot_int8_group_norm_silu_conv3d")


def test_removed_sage_attention_is_absent() -> None:
    assert not hasattr(piper_kernels, "sage_attention_2pp")
    with pytest.raises(ModuleNotFoundError) as error:
        importlib.import_module("piper_kernels.attention.sage_attention_2pp")
    assert error.value.name == "piper_kernels.attention.sage_attention_2pp"
    assert not hasattr(torch.ops.piper_kernels, "sage_attention_2pp")
