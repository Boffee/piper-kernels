"""Offline smoke coverage for NVIDIA dense Piper sync and SM12x TMA WS kernels."""

import sys
from collections.abc import Callable

import pytest
import torch
import triton
from _compile_matrix import arch_covering_params
from _compile_resources import assert_amdgcn_clean, cuda_target, hip_target
from _nvidia_resources import (
    ATTENTION_STACK_BUDGET_BYTES,
    compile_with_spill_stores,
    stack_frame_bytes,
)
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.experimental.gluon import language as gl
from triton.experimental.gluon._runtime import GluonASTSource

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._piper import dispatch as _piper_dispatch
from piper_kernels.attention._piper import kernels as _piper_kernels
from piper_kernels.attention._piper._nvidia.kernels import (
    piper_attention_nvidia_kernel,
    piper_attention_ws_nvidia_kernel,
)
from piper_kernels.attention._piper.dispatch import select_execution_plan

pytestmark = pytest.mark.skipif(
    sys.platform != "linux", reason="offline compiler coverage on Linux"
)

_NVIDIA_SMEM_LIMIT_BYTES = 99 * 1024


def _compile_nvidia_sync_dense(
    architecture: int,
    head_dim: int,
    window_mode: str,
    store_lse: bool,
    *,
    block_m: int | None = None,
    n_stages: int | None = None,
    has_sink: bool = False,
    aligned_output: bool = True,
    dtype: str = "bf16",
) -> str:
    causal = window_mode != "none"
    plan = select_execution_plan(
        AcceleratorTarget("cuda", f"sm{architecture}"),
        head_dim=head_dim,
        is_causal=causal,
        window_mode=window_mode,
    )
    resolved_bm = plan.block_m if block_m is None else block_m
    resolved_stages = plan.num_stages if n_stages is None else n_stages
    constants = {
        "query_heads_per_kv_head": 3,
        "head_dim": head_dim,
        "window_mode": window_mode,
        "block_m": resolved_bm,
        "n_stages": resolved_stages,
        "aligned_output": aligned_output,
        "store_lse": store_lse,
        "has_sink": has_sink,
    }
    if not store_lse:
        constants["lse_ptr"] = None
    if not has_sink:
        constants["sinks_ptr"] = None
    kernel = piper_attention_nvidia_kernel
    signature = {name: "i32" for name in kernel.arg_names if name not in constants}
    signature.update(
        query_ptr="*i8",
        key_ptr="*i8",
        value_ptr="*i8",
        query_scale_ptr="*fp32",
        key_scale_ptr="*fp32",
        key_center_ptr="*fp32",
        multiplier_ptr="*fp32",
        value_mean_ptr="*fp32",
        output_ptr=f"*{dtype}",
        stride_ob="i64",
        stride_oh="i64",
        stride_om="i64",
        stride_lb="i64",
        stride_lh="i64",
        stride_lm="i64",
        stride_s="i64",
        window_left="i64",
        window_right="i64",
    )
    signature["lse_ptr"] = "*fp32" if store_lse else "constexpr"
    signature["sinks_ptr"] = "*fp32" if has_sink else "constexpr"
    attrs = {
        (kernel.arg_names.index(name),): [["tt.divisibility", 16]]
        for name in signature
        if name not in constants and name.endswith("_ptr")
    }
    options: dict[str, object] = {"num_warps": resolved_bm // 16, "num_stages": 1}
    if plan.max_registers is not None:
        options["maxnreg"] = plan.max_registers
    compiled = triton.compile(
        GluonASTSource(kernel, signature, constexprs=constants, attrs=attrs),
        target=cuda_target(architecture),
        options=options,
    )
    assert compiled.asm["cubin"]
    assert compiled.metadata.shared <= _NVIDIA_SMEM_LIMIT_BYTES
    ptx = compiled.asm["ptx"]
    assert ".s32.s8.s8.s32" in ptx
    assert ".s32.u8.s8.s32" in ptx
    assert "piper_attention_u8s8_dot_marker" not in ptx
    stack_bytes = stack_frame_bytes(compiled)
    assert stack_bytes <= (0 if head_dim in (64, 128) else min(48, ATTENTION_STACK_BUDGET_BYTES))
    return ptx


def _compile_nvidia_ws_dense(
    architecture: int,
    head_dim: int,
    window_mode: str,
    store_lse: bool,
    *,
    n_stages: int | None = None,
    has_sink: bool = False,
    aligned_output: bool = True,
    dtype: str = "bf16",
) -> str:
    plan = select_execution_plan(
        AcceleratorTarget("cuda", f"sm{architecture}"),
        head_dim=head_dim,
        is_causal=window_mode == "causal",
        window_mode=window_mode,
    )
    resolved_stages = (2 if head_dim == 256 else plan.num_stages) if n_stages is None else n_stages
    constants = {
        "query_heads_per_kv_head": 3,
        "head_dim": head_dim,
        "window_mode": window_mode,
        "n_stages": resolved_stages,
        "aligned_output": aligned_output,
        "store_lse": store_lse,
        "has_sink": has_sink,
    }
    if not store_lse:
        constants["lse_ptr"] = None
    if not has_sink:
        constants["sinks_ptr"] = None
    k_cols = 64 if head_dim == 64 else 128
    k_layout = gl.NVMMASharedLayout.get_default_for([64, k_cols], gl.int8)
    v_layout = gl.NVMMASharedLayout.get_default_for([head_dim, 64], gl.int8)
    kernel = piper_attention_ws_nvidia_kernel
    signature = {name: "i32" for name in kernel.arg_names if name not in constants}
    signature.update(
        query_ptr="*i8",
        k_desc=f"tensordesc<i8[64,{k_cols}],{k_layout!r}>",
        v_desc=f"tensordesc<i8[{head_dim},64],{v_layout!r}>",
        query_scale_ptr="*fp32",
        key_scale_ptr="*fp32",
        key_center_ptr="*fp32",
        multiplier_ptr="*fp32",
        value_mean_ptr="*fp32",
        output_ptr=f"*{dtype}",
        stride_ob="i64",
        stride_oh="i64",
        stride_om="i64",
        stride_lb="i64",
        stride_lh="i64",
        stride_lm="i64",
        stride_s="i64",
        window_left="i64",
        window_right="i64",
    )
    signature["lse_ptr"] = "*fp32" if store_lse else "constexpr"
    signature["sinks_ptr"] = "*fp32" if has_sink else "constexpr"
    attrs = {
        (kernel.arg_names.index(name),): [["tt.divisibility", 16]]
        for name in signature
        if name not in constants and name.endswith("_ptr")
    }
    compiled = triton.compile(
        GluonASTSource(kernel, signature, constexprs=constants, attrs=attrs),
        target=cuda_target(architecture),
        options={"num_warps": 8, "num_stages": 1},
    )
    assert compiled.asm["cubin"]
    assert compiled.metadata.shared <= _NVIDIA_SMEM_LIMIT_BYTES
    ptx = compiled.asm["ptx"]
    assert ".s32.s8.s8.s32" in ptx
    assert ".s32.u8.s8.s32" in ptx
    assert "cp.async.bulk.tensor" in ptx
    assert "setmaxnreg" in ptx
    assert "piper_attention_u8s8_dot_marker" not in ptx
    stack_bytes = stack_frame_bytes(compiled)
    assert stack_bytes <= (0 if head_dim in (64, 128) else min(48, ATTENTION_STACK_BUDGET_BYTES))
    return ptx


_DENSE_WINDOW_MODES = (("none", False), ("causal", False), ("windowed", True))
_NVIDIA_SYNC_DENSE_CASES = [
    pytest.param(
        arch,
        head_dim,
        window_mode,
        store_lse,
        id=f"sm{arch}-d{head_dim}-{window_mode}-{'lse' if store_lse else 'nolse'}",
    )
    for arch in (80, 89, 120)
    for head_dim in (64, 128, 256)
    for window_mode, store_lse in _DENSE_WINDOW_MODES
]


@pytest.mark.parametrize(
    ("architecture", "head_dim", "window_mode", "store_lse"),
    _NVIDIA_SYNC_DENSE_CASES,
)
def test_nvidia_sync_gluon_kernel_retains_signed_and_mixed_mma(
    architecture, head_dim, window_mode, store_lse
):
    _compile_nvidia_sync_dense(architecture, head_dim, window_mode, store_lse)


@pytest.mark.parametrize("architecture", [120, 121])
@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize(("window_mode", "store_lse"), _DENSE_WINDOW_MODES)
def test_nvidia_sm12x_ws_tma_kernel_compiles_cleanly(
    architecture, head_dim, window_mode, store_lse
):
    if architecture == 121 and head_dim != 256:
        pytest.skip("SM121 smoke canary runs D256; SM120 covers the full WS matrix")
    _compile_nvidia_ws_dense(architecture, head_dim, window_mode, store_lse)


def test_nvidia_gluon_dense_sm86_smoke():
    """Keep lightweight SM86 target coverage without duplicating SM89's identical-PTX matrix."""
    _compile_nvidia_sync_dense(86, 256, "windowed", store_lse=True)


@pytest.mark.parametrize("architecture", [89, 120])
@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("dtype", ["bf16", "fp16"])
def test_nvidia_aligned_output_emits_vectorized_stores(architecture, head_dim, dtype):
    ptx = _compile_nvidia_sync_dense(
        architecture,
        head_dim,
        "none",
        store_lse=False,
        aligned_output=True,
        dtype=dtype,
    )
    assert "st.global.b32" in ptx
    assert "st.global.b16" not in ptx


@pytest.mark.parametrize("head_dim", [64, 128, 256])
def test_nvidia_unaligned_output_falls_back_cleanly(head_dim):
    ptx = _compile_nvidia_sync_dense(120, head_dim, "none", store_lse=False, aligned_output=False)
    assert "st.global.b16" in ptx


# Covering matrix across SM89/SM120 sync and SM120 WS, D64/D128/D256, all window modes, sinks+LSE.
_NVIDIA_DENSE_SINK_CASES = arch_covering_params(
    (
        (64, "none", False),
        (64, "causal", True),
        (64, "windowed", False),
        (128, "none", True),
        (128, "causal", False),
        (128, "windowed", True),
        (256, "none", False),
        (256, "causal", True),
        (256, "windowed", True),
    ),
    primary=120,
    canaries=(
        (89, (64, "none", True)),
        (89, (128, "causal", True)),
        (89, (256, "windowed", True)),
    ),
    id_fn=lambda a, c: f"sm{a}-d{c[0]}-{c[1]}-{'lse' if c[2] else 'nolse'}",
)


@pytest.mark.parametrize(
    ("architecture", "head_dim", "window_mode", "store_lse"),
    _NVIDIA_DENSE_SINK_CASES,
)
def test_nvidia_dense_sinks_compile(architecture, head_dim, window_mode, store_lse):
    _compile_nvidia_sync_dense(
        architecture,
        head_dim,
        window_mode,
        store_lse=store_lse,
        has_sink=True,
    )
    if architecture == 120:
        _compile_nvidia_ws_dense(
            architecture,
            head_dim,
            window_mode,
            store_lse=store_lse,
            has_sink=True,
        )


@pytest.mark.parametrize("architecture", [89, 120])
@pytest.mark.parametrize("head_dim", [64, 128, 256])
def test_nvidia_value_preparation_accepts_runtime_head_count(architecture, head_dim):
    constants = {"head_dim": head_dim, "tile_rows": 16 if head_dim == 256 else 32}
    kernel = _piper_kernels.piper_quantize_value_k1024_kernel
    signature = {name: "i32" for name in kernel.arg_names if name not in constants}
    signature.update(
        value_ptr="*fp16",
        output_ptr="*i8",
        scale_multiplier_ptr="*fp32",
        value_mean_ptr="*fp32",
    )
    compiled = triton.compile(
        ASTSource(kernel, signature, constexprs=constants),
        target=cuda_target(architecture),
        options={"num_warps": 4},
    )
    assert compiled.asm["cubin"]


def _merge_case_id(target: GPUTarget, case: tuple[int, bool, bool]) -> str:
    return (
        f"{target.backend}-{target.arch}-w{case[0]}-"
        f"{'contig' if case[1] else 'strided'}-{'sink' if case[2] else 'nosink'}"
    )


# Covering matrix across primary targets (SM80, SM89, SM120, gfx1201) plus worst-case
# smoke canaries on identical-ISA targets (SM86, SM121), replacing the 6x3x2x2 Cartesian
# sweep while preserving worst-case (num_waves=8, non-contiguous, has_sink=True) everywhere.
_MERGE_CORE_MODES = (
    (1, True, False),
    (1, False, True),
    (2, True, True),
    (2, False, False),
    (8, True, False),
    (8, False, True),
)
_MERGE_COMPILE_CASES = [
    *arch_covering_params(
        _MERGE_CORE_MODES,
        primary=cuda_target(120),
        split=(cuda_target(89), cuda_target(80)),
        both=(-1,),
        canaries=(
            (cuda_target(86), (8, False, True)),
            (cuda_target(121), (8, False, True)),
        ),
        id_fn=_merge_case_id,
    ),
    *arch_covering_params(
        _MERGE_CORE_MODES,
        primary=hip_target("gfx1201"),
        canaries=((hip_target("gfx1201"), (8, False, False)),),
        id_fn=_merge_case_id,
    ),
]


def _assert_zero_spill_kernels(
    target: GPUTarget,
    expected_count: int,
    compile_call: Callable[
        [Callable[[object, object, dict[str, object]], object] | None], tuple[object, ...]
    ],
    *,
    check_sgpr_spills: bool = True,
) -> None:
    if target.backend == "cuda":
        spill_counts: list[int] = []

        def _compile_cuda(source: object, tgt: object, options: dict[str, object]) -> object:
            compiled, spills = compile_with_spill_stores(source, tgt, options)  # type: ignore[arg-type]
            assert compiled.asm.get("cubin")
            spill_counts.append(spills)
            return compiled

        compile_call(_compile_cuda)
        assert spill_counts == [0] * expected_count
        return

    compiled_kernels = compile_call(None)
    assert len(compiled_kernels) == expected_count
    for compiled in compiled_kernels:
        assert_amdgcn_clean(
            compiled,  # type: ignore[arg-type]
            max_sgpr_spills=0 if check_sgpr_spills else None,
            check_global_scratch=True,
        )


@pytest.mark.parametrize(
    ("target", "num_waves", "is_contiguous", "has_sink"),
    _MERGE_COMPILE_CASES,
)
def test_merge_attention_lse_9_target_compile_zero_spills(
    target: GPUTarget,
    num_waves: int,
    is_contiguous: bool,
    has_sink: bool,
) -> None:
    _assert_zero_spill_kernels(
        target,
        1,
        lambda compile_fn: (
            _piper_dispatch.compile_merge_attention_lse(
                target,
                dtype=torch.bfloat16,
                head_dim=128 if is_contiguous else 96,
                num_waves=num_waves,
                is_contiguous=is_contiguous,
                has_sink=has_sink,
                compile_fn=compile_fn,
            ),
        ),
        check_sgpr_spills=not (target.backend == "hip" and not is_contiguous and num_waves == 8),
    )
