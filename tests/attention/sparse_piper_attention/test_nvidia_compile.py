"""Offline compilation and zero-spill checks for NVIDIA Unified-K64/K128 sparse attention."""

import sys

import pytest
from _nvidia_resources import (
    compile_with_spill_stores,
    stack_frame_bytes,
)
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.experimental.gluon._runtime import GluonASTSource

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning import TileConfig
from piper_kernels.attention._piper._nvidia import backend as nv_backend
from piper_kernels.attention._piper._nvidia import tuning as nv_tuning
from piper_kernels.attention._piper._nvidia.kernels import (
    piper_attention_nvidia_kernel,
)
from piper_kernels.attention._piper.contracts import (
    AttentionInputs,
    AttentionPlan,
)
from piper_kernels.attention._piper.kernels import (
    piper_prepare_key_kernel,
    piper_prepare_query_kernel,
    piper_prepare_value_kernel,
    sparse_piper_minmax_scores_kernel,
)

pytestmark = pytest.mark.skipif(
    sys.platform != "linux", reason="requires Linux NVIDIA compiler tooling"
)

# SM86/SM89/SM120 have 101,376 B user shared memory per SM; <= 50,688 B allows 2 CTAs/SM.
_TWO_CTA_SHARED_MEMORY_LIMIT = 50_688
_VECTORIZED_GLOBAL_STORE_OPS = (
    "st.global.b32",
    "st.global.v2",
    "st.global.v4",
    "st.global.b64",
    "st.global.b128",
)


def _assert_vectorized_global_stores(ptx: str) -> None:
    assert any(op in ptx for op in _VECTORIZED_GLOBAL_STORE_OPS)
    assert "st.global.b16" not in ptx


def _planned_attention(arch: int, head_dim: int) -> AttentionPlan:
    return nv_backend.BACKEND.plan_attention(
        AcceleratorTarget("cuda", f"sm{arch}"),
        AttentionInputs(head_dim=head_dim),
    )


def _compile_nvidia_sparse(  # noqa: PLR0913
    *,
    arch: int,
    head_dim: int,
    paired_k128: bool = False,
    query_heads_per_kv_head: int = 1,
    mask_block_lengths: bool = False,
    mask_ragged_tail: bool = False,
    has_dense_query_suffix: bool = False,
    apply_coarse_residual: bool = False,
    skip_dense_routing: bool = False,
    has_sink: bool = False,
    per_query_routes: bool = False,
    route_head_group_size: int = 1,
    output_dtype: str = "bf16",
    max_registers: int | None = None,
    store_lse: bool = False,
    window_mode: str = "none",
):
    kernel = piper_attention_nvidia_kernel
    constants: dict[str, object] = {
        "query_heads_per_kv_head": query_heads_per_kv_head,
        "head_dim": head_dim,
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
        query_ptr="*i8",
        key_ptr="*i8",
        value_ptr="*i8",
        query_scale_ptr="*fp32",
        key_scale_ptr="*fp32",
        key_center_ptr="*i8",
        key_center_scale_ptr="*fp32",
        value_scale_multiplier_ptr="*fp32",
        value_mean_ptr="*bf16",
        coarse_output_ptr="*fp32",
        coarse_gate_ptr=f"*{output_dtype}",
        block_lengths_ptr="*i32",
        routes_ptr="*i32" if per_query_routes else "*u16",
        output_ptr=f"*{output_dtype}",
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

    aligned = [
        name
        for name, dtype in signature.items()
        if dtype.startswith("*")
        or name in ("query_storage_sequence_length", "storage_sequence_length")
    ]
    attrs = {(kernel.arg_names.index(name),): [["tt.divisibility", 16]] for name in aligned}
    options: dict[str, object] = {"num_warps": 4, "num_stages": 1}
    if max_registers is not None:
        options["maxnreg"] = max_registers
    return compile_with_spill_stores(
        GluonASTSource(kernel, signature, constexprs=constants, attrs=attrs),
        GPUTarget("cuda", arch, 32),
        options,
    )


@pytest.mark.parametrize(
    (
        "head_dim",
        "paired_k128",
        "mask_block_lengths",
        "has_dense_query_suffix",
        "apply_coarse_residual",
        "skip_dense_routing",
        "query_heads_per_kv_head",
    ),
    [
        pytest.param(64, False, False, False, False, False, 1, id="d64-k64-base"),
        pytest.param(64, True, False, False, False, True, 4, id="d64-k128-skip-gqa4"),
        pytest.param(64, True, True, False, False, True, 4, id="d64-k128-skip-bl-gqa4"),
        pytest.param(64, False, True, True, True, False, 1, id="d64-k64-all"),
        pytest.param(128, False, False, False, False, False, 1, id="d128-k64-base"),
        pytest.param(128, True, False, False, False, False, 1, id="d128-k128-base"),
        pytest.param(128, True, False, False, False, True, 4, id="d128-k128-skip-gqa4"),
        pytest.param(128, True, True, False, False, True, 4, id="d128-k128-skip-bl-gqa4"),
        pytest.param(128, True, True, True, True, False, 1, id="d128-k128-all"),
        pytest.param(256, False, False, False, False, False, 1, id="d256-k64-base"),
        pytest.param(256, False, False, False, False, True, 4, id="d256-k64-skip-gqa4"),
        pytest.param(256, False, True, False, False, True, 4, id="d256-k64-skip-bl-gqa4"),
        pytest.param(256, False, True, True, True, False, 1, id="d256-k64-all"),
    ],
)
def test_sm120_unified_k64_compiles_with_zero_spills_and_direct_mma(
    head_dim,
    paired_k128,
    mask_block_lengths,
    has_dense_query_suffix,
    apply_coarse_residual,
    skip_dense_routing,
    query_heads_per_kv_head,
):
    plan = _planned_attention(120, head_dim)
    compiled, spill_store_bytes = _compile_nvidia_sparse(
        arch=120,
        head_dim=head_dim,
        paired_k128=paired_k128,
        query_heads_per_kv_head=query_heads_per_kv_head,
        mask_block_lengths=mask_block_lengths,
        has_dense_query_suffix=has_dense_query_suffix,
        apply_coarse_residual=apply_coarse_residual,
        skip_dense_routing=skip_dense_routing,
        max_registers=plan.max_registers if paired_k128 == plan.paired_k128 else None,
    )
    ptx = compiled.asm["ptx"]
    assert compiled.asm["cubin"]
    assert "cp.async.cg" in ptx
    assert ".s32.s8.s8.s32" in ptx
    assert ".s32.u8.s8.s32" in ptx
    assert ".f32.bf16.bf16.f32" in ptx
    assert compiled.metadata.shared <= _TWO_CTA_SHARED_MEMORY_LIMIT
    assert spill_store_bytes == 0
    assert stack_frame_bytes(compiled) == 0


@pytest.mark.parametrize(
    ("arch", "head_dim"),
    [
        *(
            pytest.param(arch, hd, id=f"sm{arch}-d{hd}")
            for arch in (80, 89)
            for hd in (64, 128, 256)
        ),
        pytest.param(86, 256, id="sm86-d256-canary"),
        pytest.param(121, 256, id="sm121-d256-canary"),
    ],
)
def test_all_nvidia_archs_compile_with_zero_spills(arch, head_dim):
    plan = _planned_attention(arch, head_dim)
    compiled, spill_store_bytes = _compile_nvidia_sparse(
        arch=arch,
        head_dim=head_dim,
        paired_k128=plan.paired_k128,
        query_heads_per_kv_head=3,
        has_dense_query_suffix=True,
        apply_coarse_residual=True,
        has_sink=True,
        max_registers=plan.max_registers,
    )
    ptx = compiled.asm["ptx"]
    assert compiled.asm["cubin"]
    assert "cp.async" in ptx
    assert ".s32.s8.s8.s32" in ptx
    assert ".s32.u8.s8.s32" in ptx
    assert compiled.metadata.shared <= _TWO_CTA_SHARED_MEMORY_LIMIT
    assert spill_store_bytes == 0
    assert stack_frame_bytes(compiled) == 0


@pytest.mark.parametrize(
    ("arch", "head_dim", "route_head_group_size", "output_dtype"),
    [
        pytest.param(80, 64, 1, "fp16", id="sm80-d64-g1-fp16"),
        pytest.param(89, 128, 4, "bf16", id="sm89-d128-g4-bf16"),
        pytest.param(120, 128, 4, "fp32", id="sm120-d128-g4-fp32"),
        pytest.param(120, 256, 4, "bf16", id="sm120-d256-g4-bf16"),
    ],
)
def test_nvidia_sparse_per_query_routes_and_sinks_compile_zero_spills(
    arch, head_dim, route_head_group_size, output_dtype
):
    plan = _planned_attention(arch, head_dim)
    compiled, spill_store_bytes = _compile_nvidia_sparse(
        arch=arch,
        head_dim=head_dim,
        paired_k128=plan.paired_k128,
        query_heads_per_kv_head=route_head_group_size,
        mask_block_lengths=True,
        has_dense_query_suffix=True,
        apply_coarse_residual=False,
        has_sink=True,
        per_query_routes=True,
        route_head_group_size=route_head_group_size,
        output_dtype=output_dtype,
        max_registers=plan.max_registers,
    )
    assert compiled.asm["cubin"]
    _assert_vectorized_global_stores(compiled.asm["ptx"])
    assert compiled.metadata.shared <= _TWO_CTA_SHARED_MEMORY_LIMIT
    assert spill_store_bytes == 0
    assert stack_frame_bytes(compiled) == 0


@pytest.mark.parametrize(
    ("arch", "head_dim", "window_mode", "mask_ragged_tail", "store_lse", "has_sink"),
    [
        pytest.param(80, 64, "causal", False, False, False, id="sm80-d64-causal"),
        pytest.param(80, 128, "windowed", False, True, True, id="sm80-d128-win-lse-s"),
        pytest.param(80, 256, "windowed", False, True, True, id="sm80-d256-win-lse-s"),
        pytest.param(86, 256, "causal", False, True, True, id="sm86-d256-causal-lse-s"),
        pytest.param(89, 256, "causal", False, True, True, id="sm89-d256-causal-lse-s"),
        pytest.param(120, 64, "windowed", False, True, True, id="sm120-d64-win-lse-s"),
        pytest.param(120, 128, "causal", False, True, True, id="sm120-d128-causal-lse-s"),
        pytest.param(120, 256, "none", False, False, False, id="sm120-d256-none"),
        pytest.param(120, 256, "none", True, True, True, id="sm120-d256-none-rag-lse-s"),
        pytest.param(120, 256, "causal", False, False, False, id="sm120-d256-causal"),
        pytest.param(120, 256, "windowed", False, True, True, id="sm120-d256-win-lse-s"),
        pytest.param(121, 256, "windowed", False, True, True, id="sm121-d256-win-lse-s"),
    ],
)
def test_nvidia_dense_mode_windows_lse_sinks_compile_zero_spills(
    arch, head_dim, window_mode, mask_ragged_tail, store_lse, has_sink
):
    plan = _planned_attention(arch, head_dim)
    compiled, spill_store_bytes = _compile_nvidia_sparse(
        arch=arch,
        head_dim=head_dim,
        paired_k128=plan.paired_k128,
        mask_ragged_tail=mask_ragged_tail,
        skip_dense_routing=True,
        has_sink=has_sink,
        store_lse=store_lse,
        window_mode=window_mode,
        max_registers=plan.max_registers,
    )
    assert compiled.asm["cubin"]
    _assert_vectorized_global_stores(compiled.asm["ptx"])
    assert compiled.metadata.shared <= _TWO_CTA_SHARED_MEMORY_LIMIT
    assert spill_store_bytes == 0
    assert stack_frame_bytes(compiled) == 0


_NVIDIA_MINMAX_SCORE_CASES = [
    pytest.param(
        arch,
        head_dim,
        cfg,
        id=(
            f"sm{arch}-d{head_dim}-{cfg.block_m}x{cfg.block_n}x{cfg.block_k}"
            f"-w{cfg.num_warps}-s{cfg.num_stages}"
        ),
    )
    for arch, arch_key in ((80, "sm80"), (89, "sm89"), (120, "sm120"))
    for head_dim in (128, 256)
    for cfg in dict.fromkeys(
        entry.config for entry in nv_tuning.ARCH_TUNINGS[arch_key].minmax_score.tiles
    )
]


@pytest.mark.parametrize(("arch", "head_dim", "cfg"), _NVIDIA_MINMAX_SCORE_CASES)
def test_nvidia_minmax_score_production_tiles_compile_zero_spills(
    arch: int, head_dim: int, cfg: TileConfig
) -> None:
    """Verify NVIDIA minmax_score production tiles compile 0B spills on non-div16 grids."""
    kernel = sparse_piper_minmax_scores_kernel
    constants: dict[str, object] = {
        "has_score_scale": True,
        "head_dim": head_dim,
        "block_m": cfg.block_m,
        "block_n": cfg.block_n,
        "block_k": cfg.block_k,
    }
    signature = {name: "i32" for name in kernel.arg_names if name not in constants}
    signature.update(
        query_ptr="*fp32",
        primary_ptr="*fp32",
        auxiliary_ptr="*fp32",
        output_ptr="*fp32",
        query_batch_stride="i64",
        query_head_stride="i64",
        query_block_stride="i64",
        primary_batch_stride="i64",
        primary_head_stride="i64",
        primary_block_stride="i64",
        auxiliary_batch_stride="i64",
        auxiliary_head_stride="i64",
        auxiliary_block_stride="i64",
        score_scale="fp32",
    )
    # Only pointer args have 16B alignment; query_blocks/key_blocks are non-div16 (e.g. 157x157).
    attrs = {(idx,): [["tt.divisibility", 16]] for idx in (0, 1, 2, 3)}
    source = ASTSource(kernel, signature, constants, attrs)
    compiled, spill_store_bytes = compile_with_spill_stores(
        source,
        target=GPUTarget("cuda", arch, 32),
        options={"num_warps": cfg.num_warps, "num_stages": cfg.num_stages},
    )
    assert compiled.asm["cubin"]
    assert spill_store_bytes == 0
    assert stack_frame_bytes(compiled) == 0


def _compile_nvidia_prep(  # noqa: PLR0913
    arch: int,
    kind: str,
    *,
    head_dim: int,
    emit_summaries: bool = False,
    mean_pool_summary: bool = False,
    mask_block_lengths: bool = False,
    has_norm: bool = False,
    has_norm_weight: bool = False,
    has_rope: bool = False,
    partial_rope: bool = False,
    input_dtype: str = "bf16",
    rope_dtype: str | None = None,
) -> None:
    """Compile one NVIDIA unified Q/K/V preparation kernel at production warp counts."""
    prep_cfg = nv_tuning.ARCH_TUNINGS[f"sm{arch}"].prep.select(head_dim=head_dim)
    resolved_rope_dtype = input_dtype if rope_dtype is None else rope_dtype
    if kind == "query":
        kernel = piper_prepare_query_kernel
        q_block_m = 64 if emit_summaries else prep_cfg.block_size
        warps = prep_cfg.num_warps
        constants: dict[str, object] = {
            "head_dim": head_dim,
            "block_m": q_block_m,
            "tile_rows": 64,
            "emit_summaries": emit_summaries,
            "mean_pool_summary": emit_summaries and mean_pool_summary,
            "mask_block_lengths": mask_block_lengths,
            "has_norm": has_norm,
            "has_norm_weight": has_norm_weight,
            "has_rope": has_rope,
            "partial_rope": partial_rope,
        }
        if not has_norm_weight:
            constants["norm_weight_ptr"] = None
        if not has_rope:
            constants["cos_ptr"] = None
            constants["sin_ptr"] = None
        sig_overrides: dict[str, str] = {
            "query_ptr": f"*{input_dtype}",
            "query_int8_ptr": "*i8",
            "query_scale_ptr": "*fp32",
            "query_summary_ptr": "*fp32",
            "block_lengths_ptr": "*i32",
            "norm_weight_ptr": "*fp32",
            "cos_ptr": f"*{resolved_rope_dtype}",
            "sin_ptr": f"*{resolved_rope_dtype}",
            "stride_qb": "i64",
            "stride_qh": "i64",
            "stride_qn": "i64",
            "softmax_scale": "fp32",
            "norm_eps": "fp32",
        }
    elif kind == "key":
        kernel = piper_prepare_key_kernel
        warps = prep_cfg.num_warps
        constants = {
            "head_dim": head_dim,
            "block_n": 64,
            "emit_summaries": emit_summaries,
            "mean_pool_summary": emit_summaries and mean_pool_summary,
            "mask_block_lengths": mask_block_lengths,
            "has_norm": has_norm,
            "has_norm_weight": has_norm_weight,
            "has_rope": has_rope,
            "partial_rope": partial_rope,
        }
        if not has_norm_weight:
            constants["norm_weight_ptr"] = None
        if not has_rope:
            constants["cos_ptr"] = None
            constants["sin_ptr"] = None
        sig_overrides = {
            "key_ptr": f"*{input_dtype}",
            "key_int8_ptr": "*i8",
            "key_scale_ptr": "*fp32",
            "key_center_ptr": "*i8",
            "key_center_scale_ptr": "*fp32",
            "key_summary_ptr": "*fp32",
            "key_aux_ptr": "*fp32",
            "block_lengths_ptr": "*i32",
            "norm_weight_ptr": "*fp32",
            "cos_ptr": f"*{resolved_rope_dtype}",
            "sin_ptr": f"*{resolved_rope_dtype}",
            "stride_kb": "i64",
            "stride_kh": "i64",
            "stride_kn": "i64",
            "norm_eps": "fp32",
        }
    else:
        kernel = piper_prepare_value_kernel
        warps = 4
        constants = {
            "head_dim": head_dim,
            "block_n": 64,
            "mask_block_lengths": mask_block_lengths,
        }
        sig_overrides = {
            "value_ptr": f"*{input_dtype}",
            "value_mean_ptr": "*bf16",
            "value_scale_ptr": "*fp32",
            "output_ptr": "*i8",
            "block_lengths_ptr": "*i32",
            "stride_vb": "i64",
            "stride_vh": "i64",
            "stride_vn": "i64",
        }
    sig = {
        name: sig_overrides.get(name, "i32") for name in kernel.arg_names if name not in constants
    }
    attrs = {
        (kernel.arg_names.index(n),): [["tt.divisibility", 16]]
        for n, dt in sig.items()
        if dt.startswith("*")
    }
    compiled, spills = compile_with_spill_stores(
        ASTSource(kernel, sig, constants, attrs),
        target=GPUTarget("cuda", arch, 32),
        options={"num_warps": warps},
    )
    assert compiled.asm["cubin"]
    assert spills == 0
    assert stack_frame_bytes(compiled) == 0


@pytest.mark.parametrize(
    ("arch", "head_dim"),
    [
        *(
            pytest.param(arch, hd, id=f"sm{arch}-d{hd}")
            for arch in (80, 89, 120)
            for hd in (64, 128, 256)
        ),
        pytest.param(86, 256, id="sm86-d256-canary"),
        pytest.param(121, 256, id="sm121-d256-canary"),
    ],
)
@pytest.mark.parametrize(
    ("emit_summaries", "mask_block_lengths"),
    [
        pytest.param(False, False, id="dense"),
        pytest.param(False, True, id="dense-masked"),
        pytest.param(True, False, id="sparse"),
        pytest.param(True, True, id="sparse-masked"),
    ],
)
def test_nvidia_unified_preparation_kernels_compile_zero_spills(
    arch: int,
    head_dim: int,
    emit_summaries: bool,
    mask_block_lengths: bool,
) -> None:
    """Verify unified NVIDIA Q/K/V preparation kernels compile zero-spill at production warps."""
    _compile_nvidia_prep(
        arch,
        "query",
        head_dim=head_dim,
        emit_summaries=emit_summaries,
        mask_block_lengths=mask_block_lengths,
    )
    _compile_nvidia_prep(
        arch,
        "key",
        head_dim=head_dim,
        emit_summaries=emit_summaries,
        mask_block_lengths=mask_block_lengths,
    )
    if not emit_summaries:
        _compile_nvidia_prep(
            arch,
            "value",
            head_dim=head_dim,
            mask_block_lengths=mask_block_lengths,
        )


@pytest.mark.parametrize(
    ("arch", "head_dim"),
    [
        *(
            pytest.param(arch, hd, id=f"sm{arch}-d{hd}")
            for arch in (80, 86, 89, 120, 121)
            for hd in (64, 128, 256)
        ),
    ],
)
@pytest.mark.parametrize("emit_summaries", [False, True], ids=["dense", "sparse"])
@pytest.mark.parametrize("partial_rope", [False, True], ids=["full-rope", "partial-rope"])
def test_nvidia_fused_qk_norm_rope_preparation_compiles_zero_spills(
    arch: int,
    head_dim: int,
    emit_summaries: bool,
    partial_rope: bool,
) -> None:
    """Verify fused RMSNorm + full/partial RoPE Q/K prep compiles zero-spill across SM80-SM121."""
    for kind in ("query", "key"):
        _compile_nvidia_prep(
            arch,
            kind,
            head_dim=head_dim,
            emit_summaries=emit_summaries,
            mask_block_lengths=True,
            has_norm=True,
            has_norm_weight=True,
            has_rope=True,
            partial_rope=partial_rope,
        )


@pytest.mark.parametrize(
    ("kind", "head_dim", "emit_summaries", "mask_block_lengths", "partial_rope", "rope_dtype"),
    [
        pytest.param("query", 64, True, False, True, "bf16", id="q-d64-sparse-compact-partial"),
        pytest.param("query", 128, True, False, True, "fp32", id="q-d128-sparse-compact-fp32rope"),
        pytest.param("query", 128, True, True, True, "fp32", id="q-d128-sparse-blklen-fp32rope"),
        pytest.param("query", 256, True, False, False, "fp32", id="q-d256-sparse-compact-fp32rope"),
        pytest.param("key", 256, False, False, False, "fp32", id="k-d256-dense-compact-fp32rope"),
        pytest.param("key", 256, True, False, False, "fp32", id="k-d256-sparse-compact-fp32rope"),
        pytest.param("key", 256, True, True, False, "fp32", id="k-d256-sparse-blklen-fp32rope"),
    ],
)
def test_nvidia_fused_qk_norm_rope_compact_and_fp32_rope_zero_spills_sm120(
    kind: str,
    head_dim: int,
    emit_summaries: bool,
    mask_block_lengths: bool,
    partial_rope: bool,
    rope_dtype: str,
) -> None:
    """Regression: compact and FP32-RoPE fused Q/K prep must compile zero-spill on SM120."""
    _compile_nvidia_prep(
        120,
        kind,
        head_dim=head_dim,
        emit_summaries=emit_summaries,
        mask_block_lengths=mask_block_lengths,
        has_norm=True,
        has_norm_weight=True,
        has_rope=True,
        partial_rope=partial_rope,
        input_dtype="bf16",
        rope_dtype=rope_dtype,
    )


@pytest.mark.parametrize(
    ("arch", "kind", "head_dim", "has_norm_weight", "input_dtype"),
    [
        pytest.param(86, "query", 256, False, "bf16", id="sm86-q-d256-norm-only-weightless"),
        pytest.param(89, "query", 256, False, "bf16", id="sm89-q-d256-norm-only-weightless"),
        pytest.param(120, "key", 64, True, "fp32", id="sm120-k-d64-norm-only-fp32"),
        pytest.param(121, "key", 64, True, "fp32", id="sm121-k-d64-norm-only-fp32"),
    ],
)
def test_nvidia_norm_only_sparse_prep_zero_spills(
    arch: int,
    kind: str,
    head_dim: int,
    has_norm_weight: bool,
    input_dtype: str,
) -> None:
    """Regression: norm-only (no RoPE) sparse Q/K prep must compile zero-spill across archs."""
    _compile_nvidia_prep(
        arch,
        kind,
        head_dim=head_dim,
        emit_summaries=True,
        mask_block_lengths=False,
        has_norm=True,
        has_norm_weight=has_norm_weight,
        has_rope=False,
        partial_rope=False,
        input_dtype=input_dtype,
    )


@pytest.mark.parametrize(
    ("arch", "head_dim"),
    [
        *(
            pytest.param(arch, hd, id=f"sm{arch}-d{hd}")
            for arch in (80, 86, 89, 120, 121)
            for hd in (64, 128, 256)
        ),
    ],
)
@pytest.mark.parametrize(
    ("has_norm", "has_rope", "partial_rope", "mask_block_lengths", "input_dtype", "rope_dtype"),
    [
        pytest.param(False, False, False, False, "bf16", "bf16", id="plain-bf16"),
        pytest.param(True, False, False, True, "fp32", "fp32", id="norm-fp32-blklen"),
        pytest.param(True, True, False, True, "bf16", "fp32", id="full-rope-fp32rope"),
        pytest.param(True, True, True, True, "fp16", "fp16", id="partial-rope-fp16"),
    ],
)
def test_nvidia_fused_mean_pool_summary_prep_compiles_zero_spills(
    arch: int,
    head_dim: int,
    has_norm: bool,
    has_rope: bool,
    partial_rope: bool,
    mask_block_lengths: bool,
    input_dtype: str,
    rope_dtype: str,
) -> None:
    """Verify fused mean_pool_summary=True Q/K prep compiles zero-spill across SM80-SM121."""
    for kind in ("query", "key"):
        _compile_nvidia_prep(
            arch,
            kind,
            head_dim=head_dim,
            emit_summaries=True,
            mean_pool_summary=True,
            mask_block_lengths=mask_block_lengths,
            has_norm=has_norm,
            has_norm_weight=has_norm,
            has_rope=has_rope,
            partial_rope=partial_rope,
            input_dtype=input_dtype,
            rope_dtype=rope_dtype,
        )


@pytest.mark.parametrize(
    (
        "arch",
        "kind",
        "head_dim",
        "emit_summaries",
        "mean_pool_summary",
        "mask_block_lengths",
        "has_norm",
        "has_norm_weight",
        "partial_rope",
        "input_dtype",
        "rope_dtype",
    ),
    [
        pytest.param(
            120,
            "key",
            128,
            True,
            True,
            False,
            True,
            True,
            True,
            "fp32",
            "fp32",
            id="sm120-k-d128-mean-partial-fp32",
        ),
        pytest.param(
            120,
            "key",
            64,
            True,
            False,
            True,
            True,
            True,
            False,
            "fp32",
            "fp32",
            id="sm120-k-d64-minmax-norm-rope-fp32",
        ),
        pytest.param(
            89,
            "key",
            64,
            True,
            False,
            False,
            False,
            False,
            False,
            "bf16",
            "fp32",
            id="sm89-k-d64-minmax-rope-only-fp32rope",
        ),
        pytest.param(
            89,
            "query",
            256,
            True,
            False,
            False,
            False,
            False,
            False,
            "bf16",
            "fp32",
            id="sm89-q-d256-minmax-rope-only-fp32rope",
        ),
        pytest.param(
            89,
            "key",
            256,
            True,
            True,
            True,
            True,
            False,
            False,
            "bf16",
            "fp32",
            id="sm89-k-d256-mean-weightless-norm-fp32rope",
        ),
        pytest.param(
            89,
            "key",
            64,
            True,
            True,
            True,
            True,
            True,
            False,
            "fp32",
            "fp32",
            id="sm89-k-d64-mean-norm-rope-fp32",
        ),
        pytest.param(
            89,
            "query",
            256,
            False,
            False,
            True,
            True,
            False,
            False,
            "fp32",
            "fp32",
            id="sm89-q-d256-dense-weightless-norm-rope-fp32",
        ),
        pytest.param(
            120,
            "key",
            256,
            True,
            False,
            False,
            False,
            False,
            False,
            "bf16",
            "fp32",
            id="sm120-k-d256-minmax-rope-only-fp32rope",
        ),
    ],
)
def test_nvidia_fp32_rope_and_partial_rope_prep_zero_spills(  # noqa: PLR0913, PLR0917
    arch: int,
    kind: str,
    head_dim: int,
    emit_summaries: bool,
    mean_pool_summary: bool,
    mask_block_lengths: bool,
    has_norm: bool,
    has_norm_weight: bool,
    partial_rope: bool,
    input_dtype: str,
    rope_dtype: str,
) -> None:
    """Regression: FP32/partial-RoPE Q/K prep edge cases must compile zero-spill on SM8x/SM12x."""
    _compile_nvidia_prep(
        arch,
        kind,
        head_dim=head_dim,
        emit_summaries=emit_summaries,
        mean_pool_summary=mean_pool_summary,
        mask_block_lengths=mask_block_lengths,
        has_norm=has_norm,
        has_norm_weight=has_norm_weight,
        has_rope=True,
        partial_rope=partial_rope,
        input_dtype=input_dtype,
        rope_dtype=rope_dtype,
    )
