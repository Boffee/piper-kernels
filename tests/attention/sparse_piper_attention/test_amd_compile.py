"""Offline RDNA4 compilation and zero-spill checks for Unified-K64 AMD sparse attention."""

import pytest
import triton
from _compile_resources import REQUIRES_LINUX_HIP, assert_amdgcn_clean, hip_target
from triton.experimental.gluon._runtime import GluonASTSource

from piper_kernels._triton.amd_compiler_workarounds import LDS_ONLY_FENCE_ATTRS
from piper_kernels.attention._piper._amd.kernels import (
    piper_attention_amd_kernel,
    piper_prepare_key_amd_kernel,
    piper_prepare_query_amd_kernel,
    piper_prepare_value_amd_kernel,
)

pytestmark = REQUIRES_LINUX_HIP


def _compile_attention(  # noqa: PLR0913
    architecture,
    mask_block_lengths,
    has_dense_query_suffix,
    apply_coarse_residual,
    *,
    head_dim=128,
    output_dtype="bf16",
    query_heads_per_kv_head=1,
    skip_dense_routing=False,
    paired_k128=None,
    has_sink=False,
    per_query_routes=False,
    route_head_group_size=1,
    wgp_mode=True,
    wide_offsets=False,
    mask_ragged_tail=False,
    store_lse=False,
    window_mode="none",
):
    kernel = piper_attention_amd_kernel
    if paired_k128 is None:
        paired_k128 = head_dim != 256
    constants: dict[str, object] = {
        "head_dim": head_dim,
        "query_heads_per_kv_head": query_heads_per_kv_head,
        "wide_query_offsets": wide_offsets,
        "wide_context_offsets": wide_offsets,
        "mask_block_lengths": mask_block_lengths,
        "mask_ragged_tail": mask_ragged_tail,
        "has_dense_query_suffix": has_dense_query_suffix,
        "apply_coarse_residual": apply_coarse_residual,
        "paired_k128": paired_k128,
        "skip_dense_routing": skip_dense_routing,
        "aligned_output": True,
        "has_sink": has_sink,
        "per_query_routes": per_query_routes,
        "route_head_group_size": route_head_group_size,
        "store_lse": store_lse,
        "window_mode": window_mode,
    }
    if not has_sink:
        constants["sinks_ptr"] = None
    if not store_lse:
        constants["lse_ptr"] = None
    if per_query_routes:
        constants["head_keep_blocks_ptr"] = None
        constants["route_head_offsets_ptr"] = None
    else:
        constants["route_counts_ptr"] = None

    signature = {name: "i32" for name in kernel.arg_names if name not in constants}
    signature.update(
        {
            "query_ptr": "*i8",
            "key_ptr": "*i8",
            "value_ptr": "*i8",
            "query_scale_ptr": "*fp32",
            "key_scale_ptr": "*fp32",
            "key_center_ptr": "*i8",
            "key_center_scale_ptr": "*fp32",
            "value_scale_multiplier_ptr": "*fp32",
            "value_mean_ptr": "*bf16",
            "coarse_output_ptr": "*fp32",
            "coarse_gate_ptr": f"*{output_dtype}",
            "block_lengths_ptr": "*i32",
            "routes_ptr": "*i32" if per_query_routes else "*u16",
            "output_ptr": f"*{output_dtype}",
            "stride_ob": "i64",
            "stride_oh": "i64",
            "stride_on": "i64",
        }
    )
    if has_sink:
        signature["sinks_ptr"] = "*fp32"
        signature["stride_s"] = "i64"
    if store_lse:
        signature["lse_ptr"] = "*fp32"
        signature["stride_lb"] = "i64"
        signature["stride_lh"] = "i64"
        signature["stride_lm"] = "i64"
    if per_query_routes:
        signature["route_counts_ptr"] = "*i32"
    else:
        signature["head_keep_blocks_ptr"] = "*i32"
        signature["route_head_offsets_ptr"] = "*i32"
    attrs = (("target-features", "-cumode" if wgp_mode else "+cumode"), *LDS_ONLY_FENCE_ATTRS)
    return triton.compile(
        GluonASTSource(kernel, signature, constexprs=constants),
        target=hip_target(architecture),
        options={
            "num_warps": 4,
            "num_stages": 1,
            "llvm_fn_attrs": attrs,
        },
    )


@pytest.mark.parametrize(
    (
        "head_dim",
        "mask_block_lengths",
        "has_dense_query_suffix",
        "apply_coarse_residual",
        "skip_dense_routing",
    ),
    [
        pytest.param(64, False, False, False, False, id="d64-base"),
        pytest.param(64, False, False, False, True, id="d64-skip"),
        pytest.param(64, True, True, True, False, id="d64-all"),
        pytest.param(128, False, False, False, False, id="d128-base"),
        pytest.param(128, False, False, False, True, id="d128-skip"),
        pytest.param(128, True, True, True, False, id="d128-all"),
        pytest.param(256, False, False, False, False, id="d256-base"),
        pytest.param(256, False, False, False, True, id="d256-skip"),
        pytest.param(256, True, True, True, False, id="d256-all"),
    ],
)
def test_fused_amd_compilation(
    head_dim,
    mask_block_lengths,
    has_dense_query_suffix,
    apply_coarse_residual,
    skip_dense_routing,
):
    compiled = _compile_attention(
        "gfx1201",
        mask_block_lengths,
        has_dense_query_suffix,
        apply_coarse_residual,
        head_dim=head_dim,
        skip_dense_routing=skip_dense_routing,
    )
    amdgcn = assert_amdgcn_clean(compiled, check_global_scratch=True, check_lds_only_fences=True)
    assert "v_wmma_i32_16x16x16_iu8" in amdgcn
    assert "v_wmma_f32_16x16x16_bf16" in amdgcn
    assert "v_dual_fmac_f32" in amdgcn
    assert compiled.metadata.shared <= (10240 if head_dim != 256 else 12288)


@pytest.mark.parametrize(
    ("head_dim", "paired_k128", "wide_offsets"),
    [
        pytest.param(64, False, False, id="d64-single-k64"),
        pytest.param(128, False, False, id="d128-single-k64"),
        pytest.param(256, False, True, id="d256-wide-offsets"),
    ],
)
def test_fused_amd_single_k64_and_wide_offsets_compile_zero_spills(
    head_dim, paired_k128, wide_offsets
):
    compiled = _compile_attention(
        "gfx1201",
        mask_block_lengths=True,
        has_dense_query_suffix=True,
        apply_coarse_residual=True,
        head_dim=head_dim,
        paired_k128=paired_k128,
        wide_offsets=wide_offsets,
    )
    assert_amdgcn_clean(compiled, check_global_scratch=True, check_lds_only_fences=True)
    assert compiled.metadata.shared <= 12288


@pytest.mark.parametrize(
    ("architecture", "head_dim", "route_head_group_size", "has_sink", "wgp_mode"),
    [
        pytest.param("gfx1201", 64, 1, True, True, id="gfx1201-d64-g1-sink"),
        pytest.param("gfx1201", 128, 4, True, False, id="gfx1201-d128-g4-sink-cu"),
        pytest.param("gfx1201", 256, 4, True, True, id="gfx1201-d256-g4-sink"),
        pytest.param("gfx1200", 256, 4, True, True, id="gfx1200-d256-g4-sink"),
    ],
)
def test_sparse_amd_per_query_routes_and_sinks_compile_zero_spills(
    architecture, head_dim, route_head_group_size, has_sink, wgp_mode
):
    compiled = _compile_attention(
        architecture,
        mask_block_lengths=True,
        has_dense_query_suffix=True,
        apply_coarse_residual=False,
        head_dim=head_dim,
        query_heads_per_kv_head=route_head_group_size,
        has_sink=has_sink,
        per_query_routes=True,
        route_head_group_size=route_head_group_size,
        wgp_mode=wgp_mode,
    )
    assert_amdgcn_clean(compiled, check_global_scratch=True, check_lds_only_fences=True)
    assert compiled.metadata.shared <= (10240 if head_dim != 256 else 12288)


@pytest.mark.parametrize(
    (
        "architecture",
        "head_dim",
        "window_mode",
        "mask_ragged_tail",
        "store_lse",
        "has_sink",
        "wide_offsets",
    ),
    [
        pytest.param("gfx1201", 64, "causal", False, False, False, False, id="1201-d64-causal"),
        pytest.param("gfx1201", 64, "windowed", False, True, True, False, id="1201-d64-win-lse-s"),
        pytest.param("gfx1201", 128, "causal", False, False, False, False, id="1201-d128-causal"),
        pytest.param(
            "gfx1201", 128, "windowed", False, True, True, False, id="1201-d128-win-lse-s"
        ),
        pytest.param("gfx1201", 256, "none", True, True, True, False, id="1201-d256-none-lse-s"),
        pytest.param("gfx1201", 256, "causal", False, False, False, False, id="1201-d256-causal"),
        pytest.param(
            "gfx1201", 256, "causal", False, True, True, False, id="1201-d256-causal-lse-s"
        ),
        pytest.param(
            "gfx1201", 256, "windowed", False, True, True, False, id="1201-d256-win-lse-s"
        ),
        pytest.param("gfx1201", 256, "windowed", False, True, True, True, id="1201-d256-win-wide"),
        pytest.param(
            "gfx1200", 256, "windowed", False, True, True, False, id="1200-d256-win-lse-s"
        ),
    ],
)
def test_dense_mode_windows_lse_sinks_compile_zero_spills(
    architecture,
    head_dim,
    window_mode,
    mask_ragged_tail,
    store_lse,
    has_sink,
    wide_offsets,
):
    compiled = _compile_attention(
        architecture,
        mask_block_lengths=False,
        has_dense_query_suffix=False,
        apply_coarse_residual=False,
        head_dim=head_dim,
        skip_dense_routing=True,
        mask_ragged_tail=mask_ragged_tail,
        store_lse=store_lse,
        has_sink=has_sink,
        wide_offsets=wide_offsets,
        window_mode=window_mode,
    )
    assert_amdgcn_clean(compiled, check_global_scratch=True, check_lds_only_fences=True)
    assert compiled.metadata.shared <= (10240 if head_dim != 256 else 12288)


def test_d256_sparse_per_query_with_sink_and_coarse_residual_compiles_zero_spills():
    compiled = _compile_attention(
        "gfx1201",
        mask_block_lengths=False,
        has_dense_query_suffix=True,
        apply_coarse_residual=True,
        head_dim=256,
        query_heads_per_kv_head=4,
        has_sink=True,
        per_query_routes=True,
        route_head_group_size=4,
    )
    assert_amdgcn_clean(compiled, check_global_scratch=True, check_lds_only_fences=True)
    assert compiled.metadata.shared <= 12288


@pytest.mark.parametrize(
    ("dtype", "head_dim", "apply_coarse_residual"),
    [
        pytest.param("fp16", 64, False, id="fp16-d64-nocoarse"),
        pytest.param("fp16", 128, True, id="fp16-d128-coarse"),
        pytest.param("fp32", 128, False, id="fp32-d128-nocoarse"),
        pytest.param("fp32", 256, True, id="fp32-d256-coarse"),
    ],
)
def test_output_dtype_amd_compilation(dtype, head_dim, apply_coarse_residual):
    compiled = _compile_attention(
        "gfx1201",
        True,
        True,
        apply_coarse_residual,
        head_dim=head_dim,
        output_dtype=dtype,
    )
    assert_amdgcn_clean(compiled, check_global_scratch=True, check_lds_only_fences=True)
    assert f'!tt.ptr<{dtype.replace("fp", "f")}> loc("output_ptr"' in compiled.asm["ttgir"]


def _compile_preparation(
    architecture,
    kind,
    *,
    head_dim=128,
    input_dtype="bf16",
    emit_summaries=False,
    mask_block_lengths=False,
    mask_rows=False,
    mask_heads=False,
    aligned_16b=True,
):
    kernels = {
        "query": piper_prepare_query_amd_kernel,
        "key": piper_prepare_key_amd_kernel,
        "value": piper_prepare_value_amd_kernel,
    }
    kernel = kernels[kind]
    constants: dict[str, object] = {
        "head_dim": head_dim,
        "mask_block_lengths": mask_block_lengths,
        "mask_rows": mask_rows,
        "mask_heads": mask_heads,
        "aligned_16b": aligned_16b,
    }
    if "emit_summaries" in kernel.arg_names:
        constants["emit_summaries"] = emit_summaries

    pointer_types = {
        "query_ptr": f"*{input_dtype}",
        "key_ptr": f"*{input_dtype}",
        "value_ptr": f"*{input_dtype}",
        "query_int8_ptr": "*i8",
        "key_int8_ptr": "*i8",
        "key_center_ptr": "*i8",
        "value_int8_ptr": "*i8",
        "block_lengths_ptr": "*i32",
        "value_mean_ptr": "*bf16",
    }
    signature = {}
    for name in kernel.arg_names:
        if name in constants:
            continue
        if name in pointer_types:
            signature[name] = pointer_types[name]
        elif name.endswith("_ptr"):
            signature[name] = "*fp32"
        elif name == "softmax_scale":
            signature[name] = "fp32"
        else:
            signature[name] = "i32"

    input_ptr_name = f"{kind}_ptr"
    attrs = {
        (kernel.arg_names.index(name),): [["tt.divisibility", 16]]
        for name, arg_type in signature.items()
        if arg_type.startswith("*") and (aligned_16b or name != input_ptr_name)
    }
    compile_options: dict[str, object] = {
        "num_warps": 8,
        "num_stages": 1,
        "llvm_fn_attrs": LDS_ONLY_FENCE_ATTRS,
    }
    if kind == "key":
        compile_options["enable_fp_fusion"] = False
    return kernel, triton.compile(
        GluonASTSource(kernel, signature, constexprs=constants, attrs=attrs),
        target=hip_target(architecture),
        options=compile_options,
    )


@pytest.mark.parametrize(
    ("kind", "emit_summaries", "head_dim", "input_dtype", "mask_block_lengths"),
    [
        pytest.param("query", False, 64, "bf16", True, id="q-nosum-d64-bf16-blklen"),
        pytest.param("query", True, 128, "bf16", True, id="q-sum-d128-bf16-blklen"),
        pytest.param("query", False, 256, "bf16", False, id="q-nosum-d256-bf16-dense"),
        pytest.param("query", True, 256, "bf16", True, id="q-sum-d256-bf16-blklen"),
        pytest.param("key", False, 64, "fp16", True, id="k-nosum-d64-fp16-blklen"),
        pytest.param("key", True, 128, "fp16", True, id="k-sum-d128-fp16-blklen"),
        pytest.param("key", False, 256, "bf16", False, id="k-nosum-d256-bf16-dense"),
        pytest.param("key", True, 256, "bf16", True, id="k-sum-d256-bf16-blklen"),
        pytest.param("value", False, 64, "bf16", False, id="v-d64-bf16-full"),
        pytest.param("value", False, 128, "fp16", True, id="v-d128-fp16-blklen"),
        pytest.param("value", False, 256, "bf16", True, id="v-d256-bf16-blklen"),
    ],
)
def test_vectorized_preparation_compiles_for_rdna4(
    kind,
    emit_summaries,
    head_dim,
    input_dtype,
    mask_block_lengths,
):
    kernel, compiled = _compile_preparation(
        "gfx1201",
        kind,
        head_dim=head_dim,
        input_dtype=input_dtype,
        emit_summaries=emit_summaries,
        mask_block_lengths=mask_block_lengths,
        mask_rows=mask_block_lengths,
        mask_heads=False,
        aligned_16b=True,
    )
    amdgcn = assert_amdgcn_clean(compiled, check_global_scratch=True, check_lds_only_fences=True)
    assert "global_load_b128" in amdgcn
    if kind in ("query", "key"):
        assert "ds_swizzle_b32" in amdgcn
        assert "s_wait_dscnt" in amdgcn
    for name in (
        "logical_sequence_length",
        "storage_tiles",
        "stride_b",
        "stride_h",
        "stride_n",
        "heads",
        "heads_inner",
    ):
        assert name in kernel.do_not_specialize
    if kind == "query":
        assert "%softmax_scale: f32" in compiled.asm["ttgir"]
    elif kind == "key":
        assert "sparse_key_blocks" in kernel.do_not_specialize


@pytest.mark.parametrize(
    ("kind", "architecture", "head_dim"),
    [
        pytest.param("query", "gfx1201", 64, id="query-gfx1201-d64"),
        pytest.param("key", "gfx1201", 64, id="key-gfx1201-d64"),
        pytest.param("value", "gfx1201", 64, id="value-gfx1201-d64"),
        pytest.param("key", "gfx1200", 256, id="key-gfx1200-d256-smoke"),
    ],
)
def test_vectorized_preparation_odd_heads_unaligned_and_fp32_smoke(kind, architecture, head_dim):
    _kernel, compiled = _compile_preparation(
        architecture,
        kind,
        head_dim=head_dim,
        input_dtype="fp32",
        emit_summaries=(kind != "value"),
        mask_block_lengths=False,
        mask_rows=True,
        mask_heads=(head_dim == 64),
        aligned_16b=False,
    )
    assert_amdgcn_clean(compiled, check_global_scratch=True, check_lds_only_fences=True)
