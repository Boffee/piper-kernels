"""Compile the actual K/V producer launch configurations for RDNA4."""

import re
import sys
from unittest.mock import MagicMock

import pytest
import torch
import triton
from _accelerators import mock_rocm_target, rocm_fences_only_lds
from torch._subclasses.fake_tensor import FakeTensorMode
from triton.backends.compiler import GPUTarget
from triton.experimental.gluon._runtime import GluonASTSource

from piper_kernels._triton.amd_compiler_workarounds import LDS_ONLY_FENCE_ATTRS
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._projected.convrot.int8_piper import (
    _launch,
    validation,
)
from piper_kernels.attention._projected.convrot.int8_piper._amd import backend as amd_backend
from piper_kernels.attention._projected.convrot.int8_piper._amd import kernels as amd_kernels
from piper_kernels.attention._projected.convrot.int8_piper._amd import launch as amd_launch
from piper_kernels.attention._projected.convrot.int8_piper.contracts import (
    DenseKeyOperands,
    DenseProjectionInputs,
    DenseValueOperands,
)

from .test_query import _compile_rdna4_launch, _operands

_GFX1201_TARGET = AcceleratorTarget("hip", "gfx1201")


@pytest.mark.skipif(sys.platform != "linux", reason="offline ROCm compilation requires Linux")
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("operation", ["key", "value"])
def test_context_launches_compile_for_rdna4(monkeypatch, head_dim, operation):
    function = (
        _launch.int8_piper_project_key_kernel
        if operation == "key"
        else _launch.int8_piper_project_value_kernel
    )
    kernel = MagicMock()
    monkeypatch.setattr(_launch, function.__name__, kernel)
    mock_rocm_target(monkeypatch, "gfx1201")
    with FakeTensorMode():
        operands = _operands("cuda:0", sequence=193, head_dim=head_dim)
        bias = torch.empty(3 * head_dim, device="cuda:0", dtype=torch.bfloat16)
        if operation == "key":
            monkeypatch.setattr(
                _launch._piper_dispatch,
                "prepare_chunk_centered_key",
                lambda *args, **kwargs: validation.allocate_key_outputs(
                    operands[0], (2, 193, 3, head_dim), "per_warp"
                ),
            )
            amd_backend.BACKEND.project_key(
                DenseKeyOperands(
                    input_qdata=operands[0],
                    input_scale=operands[1],
                    weight_qdata=operands[2],
                    weight_scale=operands[3],
                    norm_weight=operands[4],
                    cos=operands[5],
                    sin=operands[6],
                    norm_epsilon=1e-6,
                    out=validation.allocate_key_outputs(
                        operands[0], (2, 193, 3, head_dim), "per_warp"
                    ),
                    bias=bias,
                )
            )
        else:
            chunk_function = _launch.int8_piper_chunk_dequantized_input_mean_kernel
            mean_function = _launch.int8_piper_project_prepared_chunk_means_kernel
            chunk_mean_kernel = MagicMock()
            project_mean_kernel = MagicMock()
            monkeypatch.setattr(
                _launch, "int8_piper_chunk_dequantized_input_mean_kernel", chunk_mean_kernel
            )
            monkeypatch.setattr(
                _launch, "int8_piper_project_prepared_chunk_means_kernel", project_mean_kernel
            )
            amd_backend.BACKEND.project_value(
                DenseValueOperands(
                    input_qdata=operands[0],
                    input_scale=operands[1],
                    weight_qdata=operands[2],
                    weight_scale=operands[3],
                    is_causal=False,
                    out=validation.allocate_value_outputs(operands[0], (2, 193, 3, head_dim)),
                    bias=bias,
                )
            )
            chunk_call = chunk_mean_kernel.__getitem__.return_value.call_args
            compiled_chunk = _compile_rdna4_launch(chunk_function, chunk_call, "gfx1201")
            assert compiled_chunk.metadata.shared <= 65536
            assert "arith.truncf" not in compiled_chunk.asm["ttgir"]
            mean_call = project_mean_kernel.__getitem__.return_value.call_args
            compiled_mean = _compile_rdna4_launch(mean_function, mean_call, "gfx1201")
            assert compiled_mean.metadata.shared <= 65536
            assert "arith.truncf" not in compiled_mean.asm["ttgir"]
    calls = kernel.__getitem__.return_value.call_args_list
    assert len(calls) == 2
    for call in calls:
        compiled = _compile_rdna4_launch(function, call, "gfx1201")
        assert "v_wmma_i32_16x16x16_iu8" in compiled.asm["amdgcn"]
        assert compiled.metadata.shared <= 65536
        assert ("arith.truncf" in compiled.asm["ttgir"]) is (operation == "key")
        if rocm_fences_only_lds():
            assert "global_inv" not in compiled.asm["amdgcn"]


def _amd_plan_for(
    q_in: torch.Tensor,
    w: torch.Tensor,
    *,
    operation: str,
    head_dim: int,
    rotary_dim: int = 0,
    storage_sequence_length: int | None = None,
    per_thread_scales: bool = False,
):
    aligned = amd_launch.check_operands_aligned(
        q_in,
        w,
        operation=operation,
        head_dim=head_dim,
        rotary_dim=rotary_dim,
        storage_sequence_length=storage_sequence_length,
    )
    return amd_backend.BACKEND.plan_projection(
        _GFX1201_TARGET,
        DenseProjectionInputs(
            operation=operation,
            head_dim=head_dim,
            input_features=q_in.shape[2],
            heads=w.shape[0] // head_dim,
            rotary_dim=rotary_dim,
            operands_aligned=aligned,
            per_thread_scales=per_thread_scales,
        ),
    )


def test_amd_dense_policy_and_gluon_eligibility_contracts():
    with FakeTensorMode():
        q_in = torch.empty((1, 256, 256), device="cuda:0", dtype=torch.int8)
        w_d64_even = torch.empty((4 * 64, 256), device="cuda:0", dtype=torch.int8)
        w_d64_odd = torch.empty((3 * 64, 256), device="cuda:0", dtype=torch.int8)
        w_d128 = torch.empty((3 * 128, 256), device="cuda:0", dtype=torch.int8)

        assert (
            _amd_plan_for(q_in, w_d64_even, operation="query", head_dim=64, rotary_dim=48).kernel
            == "gluon"
        )
        assert (
            _amd_plan_for(q_in, w_d128, operation="key", head_dim=128, rotary_dim=96).kernel
            == "gluon"
        )
        assert (
            _amd_plan_for(
                q_in,
                w_d128,
                operation="query",
                head_dim=128,
                rotary_dim=96,
                per_thread_scales=True,
            ).kernel
            == "triton"
        )
        assert (
            _amd_plan_for(
                q_in,
                w_d128,
                operation="key",
                head_dim=128,
                rotary_dim=96,
                per_thread_scales=True,
            ).kernel
            == "gluon"
        )
        assert _amd_plan_for(q_in, w_d64_odd, operation="value", head_dim=64).kernel == "triton"
        assert (
            _amd_plan_for(
                q_in[:, ::2], w_d64_even, operation="query", head_dim=64, rotary_dim=48
            ).kernel
            == "triton"
        )
        assert (
            _amd_plan_for(q_in, w_d64_even[:, ::2], operation="value", head_dim=64).kernel
            == "triton"
        )
        # Signed 32-bit byte-offset check for BF16 key storage: 8_388_608 * 128 * 2 == 2**31,
        # while FP32 rotary indexing (8_388_608 * 32 + 64) * 4 stays under 2**31 for query.
        q_large = torch.empty((1, 8_388_608, 64), device="cuda:0", dtype=torch.int8)
        w_small = torch.empty((2 * 64, 64), device="cuda:0", dtype=torch.int8)
        assert (
            _amd_plan_for(
                q_large,
                w_small,
                operation="query",
                head_dim=64,
                rotary_dim=32,
                storage_sequence_length=8_388_608,
            ).kernel
            == "gluon"
        )
        assert (
            _amd_plan_for(
                q_large,
                w_small,
                operation="key",
                head_dim=64,
                rotary_dim=32,
                storage_sequence_length=8_388_608,
            ).kernel
            == "triton"
        )


_AMD_GLUON_POINTER_TYPES = {
    "input_ptr": "*i8",
    "weight_ptr": "*i8",
    "query_ptr": "*i8",
    "value_ptr": "*i8",
    "stored_ptr": "*bf16",
    "norm_weight_ptr": "*bf16",
    "bias_ptr": "*bf16",
}

_AMD_GLUON_COMPILE_CASES = [
    ("query", "full_tiles", True, False, False, False),
    ("query", "ragged_tail", True, False, True, False),
    ("query", "bias_without_norm", False, True, True, False),
    ("query", "full_rotary", True, True, False, True),
    ("key", "full_tiles", True, False, False, False),
    ("key", "ragged_tail", True, False, True, False),
    ("key", "bias_without_norm", False, True, True, False),
    ("key", "full_rotary", True, True, False, True),
    ("value", "full_tiles", False, False, False, False),
    ("value", "ragged_tail", False, False, True, False),
    ("value", "bias_tail", False, True, True, False),
]


def _compile_amd_gluon_dense_kernel(
    architecture: str,
    operation: str,
    *,
    head_dim: int,
    rotary_dim: int,
    affine: bool,
    with_bias: bool,
    mask_rows: bool,
):
    function = getattr(amd_kernels, f"int8_piper_project_{operation}_amd_kernel")
    input_features = 2048 if head_dim == 64 else 5376
    heads = 32 if head_dim == 64 else 56
    plan = amd_backend.BACKEND.plan_projection(
        AcceleratorTarget("hip", architecture),
        DenseProjectionInputs(
            operation=operation,
            head_dim=head_dim,
            input_features=input_features,
            heads=heads,
            rotary_dim=rotary_dim,
            operands_aligned=True,
        ),
    )
    assert plan.kernel == "gluon"
    constants = {
        "input_features": input_features,
        "heads": heads,
        "head_dim": head_dim,
        "rotary_dim": rotary_dim,
        "norm_epsilon": 1e-6,
        "softmax_scale": head_dim**-0.5,
        "mask_rows": mask_rows,
        "group_m": plan.group_m,
    }
    constants = {name: item for name, item in constants.items() if name in function.arg_names}
    signature, attributes = {}, {}
    for index, name in enumerate(function.arg_names):
        if name in constants:
            continue
        if (name == "bias_ptr" and not with_bias) or (name == "norm_weight_ptr" and not affine):
            constants[name], signature[name] = None, "constexpr"
        elif name.endswith("_ptr"):
            signature[name] = _AMD_GLUON_POINTER_TYPES.get(name, "*fp32")
            attributes[(index,)] = [["tt.divisibility", 16]]
        else:
            signature[name] = "i32"
    attrs = LDS_ONLY_FENCE_ATTRS
    if plan.waves_per_eu is not None:
        attrs = (("amdgpu-waves-per-eu", plan.waves_per_eu), *attrs)
    extra = {"llvm_fn_attrs": attrs} if attrs else {}
    compiled = triton.compile(
        GluonASTSource(function, signature, constexprs=constants, attrs=attributes),
        target=GPUTarget("hip", architecture, 32),
        options={"num_warps": plan.num_warps, **extra},
    )
    amdgcn = compiled.asm["amdgcn"]
    assert "v_wmma_i32_16x16x16_iu8" in amdgcn
    if operation == "query" or (operation == "key" and head_dim == 64 and rotary_dim == 48):
        assert "v_permlanex16_b32" in amdgcn
    assert "buffer_load_b64" in amdgcn
    expected_store = "buffer_store_b128" if operation == "key" else "buffer_store_b64"
    assert expected_store in amdgcn
    assert compiled.metadata.shared <= 16384
    spill_match = re.search(r"\.vgpr_spill_count:\s*(\d+)", amdgcn)
    assert spill_match is not None
    assert int(spill_match.group(1)) == 0
    if rocm_fences_only_lds():
        assert "global_inv" not in amdgcn
    truncations = [line for line in compiled.asm["ttgir"].splitlines() if "arith.truncf" in line]
    assert bool(truncations) is (operation == "key")
    assert all("f32" in line and "bf16" in line for line in truncations)
    return compiled


@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize(
    ("operation", "variant", "affine", "with_bias", "mask_rows", "full_rotary"),
    _AMD_GLUON_COMPILE_CASES,
)
def test_amd_gluon_dense_kernels_compile_offline_without_spills(
    head_dim,
    operation,
    variant,
    affine,
    with_bias,
    mask_rows,
    full_rotary,
):
    del variant
    if sys.platform != "linux":
        pytest.skip("ROCm support is Linux-only")
    fallback_rotary = 48 if head_dim == 64 else 96
    rotary_dim = 0 if operation == "value" else (head_dim if full_rotary else fallback_rotary)
    _compile_amd_gluon_dense_kernel(
        "gfx1201",
        operation,
        head_dim=head_dim,
        rotary_dim=rotary_dim,
        affine=affine,
        with_bias=with_bias,
        mask_rows=mask_rows,
    )
