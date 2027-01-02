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
        pytest.param(64, True, False, False, True, id="d64-skip-bl"),
        pytest.param(64, True, True, True, False, id="d64-all"),
        pytest.param(128, False, False, False, False, id="d128-base"),
        pytest.param(128, False, False, False, True, id="d128-skip"),
        pytest.param(128, True, False, False, True, id="d128-skip-bl"),
        pytest.param(128, True, True, True, False, id="d128-all"),
        pytest.param(256, False, False, False, False, id="d256-base"),
        pytest.param(256, False, False, False, True, id="d256-skip"),
        pytest.param(256, True, False, False, True, id="d256-skip-bl"),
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
    assert amdgcn.count("v_wmma_f32_16x16x16_bf16") == head_dim // 16
    assert "v_dual_fmac_f32" in amdgcn
    assert compiled.metadata.shared <= (10240 if head_dim != 256 else 12288)


@pytest.mark.parametrize("output_dtype", ["bf16", "fp16", "fp32"])
@pytest.mark.parametrize("head_dim", [64, 128, 256])
def test_amd_vmean_wmma_term_count_by_output_dtype(output_dtype: str, head_dim: int) -> None:
    """BF16 outputs emit 1-term value_mean WMMA; FP16/FP32 emit 2-term, all with zero spills."""
    compiled = _compile_attention(
        "gfx1201",
        mask_block_lengths=False,
        has_dense_query_suffix=False,
        apply_coarse_residual=False,
        head_dim=head_dim,
        output_dtype=output_dtype,
        skip_dense_routing=True,
    )
    amdgcn = assert_amdgcn_clean(compiled, check_global_scratch=True, check_lds_only_fences=True)
    expected_wmmas = (head_dim // 16) * (1 if output_dtype == "bf16" else 2)
    assert amdgcn.count("v_wmma_f32_16x16x16_bf16") == expected_wmmas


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
        pytest.param("gfx1201", 128, "none", False, True, False, False, id="1201-d128-none-lse"),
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


def _compile_preparation(  # noqa: PLR0913
    architecture,
    kind,
    *,
    head_dim=128,
    input_dtype="bf16",
    emit_summaries=False,
    mean_pool_summary=False,
    mask_block_lengths=False,
    mask_rows=False,
    mask_heads=False,
    aligned_16b=True,
    has_norm=False,
    has_norm_weight=False,
    has_rope=False,
    partial_rope=False,
    rope_dtype=None,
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
    if "mean_pool_summary" in kernel.arg_names:
        constants["mean_pool_summary"] = emit_summaries and mean_pool_summary
    if "has_norm" in kernel.arg_names:
        constants["has_norm"] = has_norm
        constants["has_norm_weight"] = has_norm_weight
        constants["has_rope"] = has_rope
        constants["partial_rope"] = partial_rope
        if not has_norm_weight:
            constants["norm_weight_ptr"] = None
        if not has_rope:
            constants["cos_ptr"] = None
            constants["sin_ptr"] = None

    resolved_rope_dtype = input_dtype if rope_dtype is None else rope_dtype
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
        "norm_weight_ptr": "*fp32",
        "cos_ptr": f"*{resolved_rope_dtype}",
        "sin_ptr": f"*{resolved_rope_dtype}",
    }
    signature = {}
    for name in kernel.arg_names:
        if name in constants:
            continue
        if name in pointer_types:
            signature[name] = pointer_types[name]
        elif name.endswith("_ptr"):
            signature[name] = "*fp32"
        elif name in ("softmax_scale", "norm_eps"):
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
        assert "global_block_offset" in kernel.do_not_specialize
    elif kind == "value":
        assert "global_block_offset" in kernel.do_not_specialize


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


@pytest.mark.parametrize("architecture", ["gfx1200", "gfx1201"])
@pytest.mark.parametrize("kind", ["query", "key"])
@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("emit_summaries", [False, True], ids=["dense", "sparse"])
@pytest.mark.parametrize("partial_rope", [False, True], ids=["full-rope", "partial-rope"])
def test_vectorized_fused_qk_norm_rope_preparation_compiles_zero_spills_rdna4(
    architecture,
    kind,
    head_dim,
    emit_summaries,
    partial_rope,
):
    """Verify fused RMSNorm + full/partial RoPE Q/K prep compiles zero-spill across RDNA4."""
    kernel, compiled = _compile_preparation(
        architecture,
        kind,
        head_dim=head_dim,
        input_dtype="bf16",
        emit_summaries=emit_summaries,
        mask_block_lengths=True,
        mask_rows=True,
        mask_heads=(head_dim == 64),
        aligned_16b=True,
        has_norm=True,
        has_norm_weight=True,
        has_rope=True,
        partial_rope=partial_rope,
    )
    amdgcn = assert_amdgcn_clean(compiled, check_global_scratch=True, check_lds_only_fences=True)
    assert "global_load_b128" in amdgcn
    assert "ds_swizzle_b32" in amdgcn
    assert "norm_eps" in kernel.do_not_specialize
    assert "rotary_dim" in kernel.do_not_specialize


@pytest.mark.parametrize(
    ("input_dtype", "rope_dtype", "emit_summaries", "partial_rope"),
    [
        pytest.param("bf16", "fp32", False, False, id="bf16-fp32rope-dense-full"),
        pytest.param("bf16", "fp32", True, True, id="bf16-fp32rope-sparse-partial"),
        pytest.param("fp32", "fp32", False, False, id="fp32-fp32rope-dense-full"),
    ],
)
def test_vectorized_fused_qk_d256_fp32_rope_zero_spills_rdna4(
    input_dtype,
    rope_dtype,
    emit_summaries,
    partial_rope,
):
    """Regression: dense ragged D=256 key prep with FP32 RoPE tables must compile zero-spill."""
    _kernel, compiled = _compile_preparation(
        "gfx1201",
        "key",
        head_dim=256,
        input_dtype=input_dtype,
        rope_dtype=rope_dtype,
        emit_summaries=emit_summaries,
        mask_block_lengths=emit_summaries,
        mask_rows=True,
        mask_heads=False,
        aligned_16b=True,
        has_norm=True,
        has_norm_weight=True,
        has_rope=True,
        partial_rope=partial_rope,
    )
    assert_amdgcn_clean(compiled, check_global_scratch=True, check_lds_only_fences=True)


@pytest.mark.parametrize("architecture", ["gfx1200", "gfx1201"])
@pytest.mark.parametrize("kind", ["query", "key"])
@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize(
    ("has_norm", "has_rope", "partial_rope", "mask_block_lengths", "input_dtype", "rope_dtype"),
    [
        pytest.param(False, False, False, False, "bf16", "bf16", id="plain-bf16"),
        pytest.param(True, False, False, True, "fp32", "fp32", id="norm-fp32-blklen"),
        pytest.param(True, True, False, True, "bf16", "fp32", id="full-rope-fp32rope"),
        pytest.param(True, True, True, True, "fp16", "fp16", id="partial-rope-fp16"),
    ],
)
def test_vectorized_fused_mean_pool_summary_prep_compiles_zero_spills_rdna4(
    architecture,
    kind,
    head_dim,
    has_norm,
    has_rope,
    partial_rope,
    mask_block_lengths,
    input_dtype,
    rope_dtype,
):
    """Verify fused mean_pool_summary=True Q/K prep compiles zero-spill across RDNA4."""
    _kernel, compiled = _compile_preparation(
        architecture,
        kind,
        head_dim=head_dim,
        input_dtype=input_dtype,
        rope_dtype=rope_dtype,
        emit_summaries=True,
        mean_pool_summary=True,
        mask_block_lengths=mask_block_lengths,
        mask_rows=True,
        mask_heads=(head_dim == 64),
        aligned_16b=True,
        has_norm=has_norm,
        has_norm_weight=has_norm,
        has_rope=has_rope,
        partial_rope=partial_rope,
    )
    assert_amdgcn_clean(compiled, check_global_scratch=True, check_lds_only_fences=True)
