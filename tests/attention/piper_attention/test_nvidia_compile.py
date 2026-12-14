"""Offline smoke coverage after separating NVIDIA dense Piper execution."""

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
from triton.experimental.gluon._runtime import GluonASTSource

from piper_kernels._triton.mixed_int8 import _MixedInt8StageHook
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._piper import dispatch as _piper_dispatch
from piper_kernels.attention._piper import kernels as _piper_kernels
from piper_kernels.attention._piper._nvidia.kernels import piper_attention_nvidia_kernel
from piper_kernels.attention._piper.dispatch import select_execution_plan

pytestmark = pytest.mark.skipif(
    sys.platform != "linux", reason="offline compiler coverage on Linux"
)


def _compile_nvidia_gluon_dense(
    monkeypatch: pytest.MonkeyPatch,
    architecture: int,
    head_dim: int,
    window_mode: str,
    store_lse: bool,
    full_launch: bool,
    quantized_query: bool,
    *,
    has_sink: bool = False,
    aligned_output: bool | None = None,
) -> str:
    causal = window_mode != "none"
    plan = select_execution_plan(
        AcceleratorTarget("cuda", f"sm{architecture}"),
        head_dim=head_dim,
        is_causal=causal,
        quantized_query=quantized_query,
        window_mode=window_mode,
    )
    constants = {
        "query_heads_per_kv_head": 3,
        "head_dim": head_dim,
        "window_mode": window_mode,
        "store_lse": store_lse,
        "has_sink": has_sink,
        "block_q": plan.block_m,
        "quantize_query": plan.fuse_query_quantization,
        "full_query": full_launch,
        "aligned_output": full_launch if aligned_output is None else aligned_output,
    }
    if plan.fuse_query_quantization:
        constants["query_scale_ptr"] = None
    if not store_lse:
        constants["lse_ptr"] = None
    if not has_sink:
        constants["sinks_ptr"] = None
    signature = {
        name: "i32" for name in piper_attention_nvidia_kernel.arg_names if name not in constants
    }
    signature.update(
        query_ptr="*bf16" if plan.fuse_query_quantization else "*i8",
        key_ptr="*i8",
        value_ptr="*i8",
        query_scale_ptr="constexpr" if plan.fuse_query_quantization else "*fp32",
        key_scale_ptr="*fp32",
        key_center_ptr="*fp32",
        multiplier_ptr="*fp32",
        value_mean_ptr="*fp32",
        output_ptr="*bf16",
        softmax_scale="fp32",
        window_left="i64",
        window_right="i64",
    )
    signature["lse_ptr"] = "*fp32" if store_lse else "constexpr"
    signature["sinks_ptr"] = "*fp32" if has_sink else "constexpr"
    if has_sink:
        signature.update(stride_s="i64")
    # A launch specializes pointers, K64/Q64-padded storage lengths, and Q strides
    # as 16-byte aligned, which every cp.async copy requires. Window coordinates and
    # output strides stay unspecialized.
    aligned = [
        name
        for name in signature
        if name not in constants
        and (name.endswith(("_ptr", "_storage")) or name.startswith("stride_q"))
    ]
    attrs = {
        (piper_attention_nvidia_kernel.arg_names.index(name),): [["tt.divisibility", 16]]
        for name in aligned
    }
    options = {"num_warps": 4, "num_stages": 1}
    if plan.max_registers is not None:
        options["maxnreg"] = plan.max_registers
    # Install only the compiler-stage rewrite; no device/driver probe is needed.
    monkeypatch.setattr(
        triton.knobs.runtime, "add_stages_inspection_hook", _MixedInt8StageHook(None)
    )
    compiled = triton.compile(
        GluonASTSource(piper_attention_nvidia_kernel, signature, constexprs=constants, attrs=attrs),
        target=cuda_target(architecture),
        options=options,
    )
    assert compiled.asm["cubin"]
    ptx = compiled.asm["ptx"]
    assert ".s32.s8.s8.s32" in ptx
    assert ".s32.u8.s8.s32" in ptx
    assert "piper_attention_u8s8_dot_marker" not in ptx
    assert stack_frame_bytes(compiled) <= ATTENTION_STACK_BUDGET_BYTES
    return ptx


# Primary NVIDIA architectures cover distinct dense Gluon codegen paths:
# - SM80: full-launch pre-quantized/fused paths across D64/D128 and all window modes.
# - SM89 / SM120: full/strided launches across D64/D128 and window modes (skipping
#   quantized_query=True at D128, where select_execution_plan ignores quantized_query).
# SM86 compiles identical PTX to SM89 and is covered by a dedicated smoke canary below.
_DENSE_WINDOW_MODES = (("none", False), ("causal", False), ("windowed", True))
_NVIDIA_GLUON_DENSE_CASES = [
    pytest.param(
        arch,
        head_dim,
        window_mode,
        store_lse,
        full_launch,
        quantized_query,
        id=(
            f"sm{arch}-d{head_dim}-{window_mode}-"
            f"{'full' if full_launch else 'strided'}-{'qq' if quantized_query else 'fpq'}"
        ),
    )
    for arch in (80, 89, 120)
    for head_dim in (64, 128)
    for window_mode, store_lse in _DENSE_WINDOW_MODES
    for full_launch in ((True,) if arch == 80 else (False, True))
    for quantized_query in ((False, True) if arch != 80 and head_dim == 64 else (False,))
]


@pytest.mark.parametrize(
    ("architecture", "head_dim", "window_mode", "store_lse", "full_launch", "quantized_query"),
    _NVIDIA_GLUON_DENSE_CASES,
)
def test_nvidia_gluon_kernel_retains_signed_and_mixed_mma(
    monkeypatch, architecture, head_dim, window_mode, store_lse, full_launch, quantized_query
):
    _compile_nvidia_gluon_dense(
        monkeypatch, architecture, head_dim, window_mode, store_lse, full_launch, quantized_query
    )


def test_nvidia_gluon_dense_sm86_smoke(monkeypatch):
    """Keep lightweight SM86 target coverage without duplicating SM89's identical-PTX matrix."""
    _compile_nvidia_gluon_dense(
        monkeypatch,
        86,
        128,
        "windowed",
        store_lse=True,
        full_launch=True,
        quantized_query=False,
    )


@pytest.mark.parametrize("architecture", [89, 120])
@pytest.mark.parametrize("head_dim", [64, 128])
def test_nvidia_aligned_strided_output_emits_vectorized_stores(monkeypatch, architecture, head_dim):
    ptx = _compile_nvidia_gluon_dense(
        monkeypatch,
        architecture,
        head_dim,
        "none",
        store_lse=False,
        full_launch=False,
        quantized_query=False,
        aligned_output=True,
    )
    assert "st.global.b32" in ptx
    assert "st.global.b16" not in ptx


@pytest.mark.parametrize("architecture", [89, 120])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("window_mode", ["none", "causal"])
def test_nvidia_dense_store_lse_non_windowed_compile(
    monkeypatch, architecture, head_dim, window_mode
):
    _compile_nvidia_gluon_dense(
        monkeypatch,
        architecture,
        head_dim,
        window_mode,
        store_lse=True,
        full_launch=True,
        quantized_query=False,
    )


# Covering matrix instead of the 2x2x3x2 (24-case) Cartesian product: covers SM89/SM120,
# D64/D128, all 3 window modes, and both store_lse flags across every window mode and head_dim.
_NVIDIA_DENSE_SINK_CASES = arch_covering_params(
    (
        (64, "none", False),
        (64, "causal", True),
        (64, "windowed", False),
        (128, "none", True),
        (128, "causal", False),
        (128, "windowed", True),
    ),
    primary=120,
    canaries=(
        (89, (64, "none", True)),
        (89, (64, "windowed", True)),
        (89, (128, "causal", True)),
        (89, (128, "windowed", False)),
    ),
    id_fn=lambda a, c: f"sm{a}-d{c[0]}-{c[1]}-{'lse' if c[2] else 'nolse'}",
)


@pytest.mark.parametrize(
    ("architecture", "head_dim", "window_mode", "store_lse"),
    _NVIDIA_DENSE_SINK_CASES,
)
def test_nvidia_dense_sinks_compile(monkeypatch, architecture, head_dim, window_mode, store_lse):
    _compile_nvidia_gluon_dense(
        monkeypatch,
        architecture,
        head_dim,
        window_mode,
        store_lse=store_lse,
        full_launch=True,
        quantized_query=False,
        has_sink=True,
    )


@pytest.mark.parametrize("architecture", [89, 120])
@pytest.mark.parametrize("head_dim", [64, 128])
def test_nvidia_value_preparation_accepts_runtime_head_count(architecture, head_dim):
    constants = {"head_dim": head_dim}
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
