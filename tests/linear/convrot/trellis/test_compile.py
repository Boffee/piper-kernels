"""Offline multi-target Triton/Gluon compile, spill, and policy tests for ConvRot Trellis linear."""

from __future__ import annotations

import re
from dataclasses import replace
from typing import Any, cast

import pytest
import torch
import triton
from _compile_resources import (
    REQUIRES_LINUX_HIP,
    assert_amdgcn_clean,
    assert_lds_only_fences,
    compile_and_assert_zero_spills,
    cuda_target,
    hip_target,
)
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops._linear.convrot.trellis._amd import backend as amd_backend
from piper_kernels.ops._linear.convrot.trellis._amd import tuning as amd_tuning
from piper_kernels.ops._linear.convrot.trellis._compile import compile_trellis_kernels
from piper_kernels.ops._linear.convrot.trellis._nvidia import backend as nvidia_backend
from piper_kernels.ops._linear.convrot.trellis.contracts import LinearPlanInputs


def _hip_target_param(arch: str) -> object:
    return pytest.param(
        hip_target(arch),
        marks=REQUIRES_LINUX_HIP,
        id=f"hip-{arch}",
    )


_PRIMARY_ISA_TARGETS = [
    pytest.param(cuda_target(80), id="cuda-80"),
    pytest.param(cuda_target(120), id="cuda-120"),
    _hip_target_param("gfx1201"),
]

_SECONDARY_ISA_TARGETS = [
    pytest.param(cuda_target(86), id="cuda-86"),
    pytest.param(cuda_target(89), id="cuda-89"),
    pytest.param(cuda_target(121), id="cuda-121"),
    _hip_target_param("gfx1200"),
]


def _capture_compile_asts(
    target: GPUTarget,
    *,
    rows: int,
    out_features: int,
    input_features: int,
    block_size: int,
    input_dtype: torch.dtype,
    bias_dtype: torch.dtype | None = None,
    num_sms: int = 64,
    num_projs: int = 1,
) -> dict[str, ASTSource]:
    """Capture offline Triton/Gluon ASTSources produced by ``compile_trellis_kernels``."""

    def _capture_src(
        src: ASTSource,
        _target: GPUTarget,
        _options: dict[str, object],
    ) -> triton.compiler.CompiledKernel:
        return cast(triton.compiler.CompiledKernel, src)

    compiled = compile_trellis_kernels(
        target,
        rows=rows,
        out_features=out_features,
        input_features=input_features,
        block_size=block_size,
        input_dtype=input_dtype,
        bias_dtype=bias_dtype,
        num_sms=num_sms,
        num_projs=num_projs,
        compile_fn=_capture_src,
    )
    return {name: cast(ASTSource, src) for name, src in compiled.items()}


def _plan_nvidia_gemv(
    accel: AcceleratorTarget,
    num_sms: int,
    rows: int,
    *,
    out_features: int,
    in_features: int,
    block_size: int,
    stream_bytes: int | None = None,
    has_bias: bool = False,
) -> Any:
    plan = nvidia_backend.BACKEND.plan_prepared(
        LinearPlanInputs(
            target=accel,
            rows=rows,
            out_features=out_features,
            in_features=in_features,
            block_size=block_size,
            num_sms=num_sms,
            stream_bytes=stream_bytes,
            min_stream_bytes=stream_bytes,
            has_bias=has_bias,
        )
    )
    if plan.kernel is None or plan.kernel.name != "gemv":
        return None
    assert type(plan.kernel.config).__name__ == "NvidiaGemvLaunch"
    return plan.kernel.config


def test_rdna4_trellis_policy_contract() -> None:
    for arch in ("gfx1200", "gfx1201"):
        target = hip_target(arch)
        for block_size in (64, 128, 256):
            for out_features in (128, 1024, 2048, 4096, 14336):
                for in_features in (512, 1024, 2048, 4096):
                    for rows in range(1, 17):
                        kernels = _capture_compile_asts(
                            target,
                            rows=rows,
                            out_features=out_features,
                            input_features=in_features,
                            block_size=block_size,
                            input_dtype=torch.bfloat16,
                            num_sms=32,
                        )
                        has_gemv = "gemv" in kernels
                        has_wmma = "gemm" in kernels
                        assert has_gemv ^ has_wmma, (
                            f"{arch} bs={block_size} {out_features}x{in_features} M={rows}: "
                            f"keys={sorted(kernels)}"
                        )

    gfx1201 = hip_target()
    # Deep-K bs=256 shapes stay on GEMV through M = 8 (including N >= K) and switch at M = 9.
    for out_f, in_f in ((4096, 4096), (14336, 4096), (5120, 2048), (151936, 2048)):
        k8 = _capture_compile_asts(
            gfx1201,
            rows=8,
            out_features=out_f,
            input_features=in_f,
            block_size=256,
            input_dtype=torch.bfloat16,
            num_sms=32,
        )
        k9 = _capture_compile_asts(
            gfx1201,
            rows=9,
            out_features=out_f,
            input_features=in_f,
            block_size=256,
            input_dtype=torch.bfloat16,
            num_sms=32,
        )
        assert "gemv" in k8
        assert "gemm" in k9

    # Shallow-K wide-N bs=256 (e.g. shared_dn 2048x512): fast_bpr2 at M=1, GEMV at M=4, WMMA at M=5.
    k1_shallow = _capture_compile_asts(
        gfx1201,
        rows=1,
        out_features=2048,
        input_features=512,
        block_size=256,
        input_dtype=torch.bfloat16,
        num_sms=32,
    )
    assert "gemv" in k1_shallow
    fast_bpr2_idx = (k1_shallow["gemv"].fn.arg_names.index("fast_bpr2"),)
    assert k1_shallow["gemv"].constants[fast_bpr2_idx] is True
    k4_shallow = _capture_compile_asts(
        gfx1201,
        rows=4,
        out_features=2048,
        input_features=512,
        block_size=256,
        input_dtype=torch.bfloat16,
        num_sms=32,
    )
    assert "gemv" in k4_shallow
    assert k4_shallow["gemv"].constants[fast_bpr2_idx] is False
    k5_shallow = _capture_compile_asts(
        gfx1201,
        rows=5,
        out_features=2048,
        input_features=512,
        block_size=256,
        input_dtype=torch.bfloat16,
        num_sms=32,
    )
    assert "gemm" in k5_shallow

    # Wide-N bs=128 hands off to WMMA at M = 5; wide-N bs=64 hands off at M = 2.
    assert "gemm" in _capture_compile_asts(
        gfx1201,
        rows=5,
        out_features=4096,
        input_features=14336,
        block_size=128,
        input_dtype=torch.bfloat16,
        num_sms=32,
    )
    assert "gemm" in _capture_compile_asts(
        gfx1201,
        rows=2,
        out_features=4096,
        input_features=4096,
        block_size=64,
        input_dtype=torch.bfloat16,
        num_sms=32,
    )

    # Validate AMD tuning invariants reject invalid WMMA/LDS tiles or missing catch-all.
    gfx_table = amd_tuning.ARCH_TUNINGS["gfx1201"]
    with pytest.raises(ValueError, match="catch-all"):
        amd_tuning.validate_tuning(
            replace(gfx_table, gemm=replace(gfx_table.gemm, rules=gfx_table.gemm.rules[:-1])),
            arch="gfx1201",
        )
    with pytest.raises(ValueError, match="gemv"):
        amd_tuning.validate_tuning(
            replace(gfx_table, gemv=replace(gfx_table.gemv, wave_grid_pad_offset=-1)),
            arch="gfx1201",
        )
    base_rule = gfx_table.gemm.rules[0]
    catchall_rule = gfx_table.gemm.rules[-1]
    for bad_rule in (
        # Illegal WMMA warp shape (16 warps only supports warps_m in {4, 8}).
        replace(base_rule, cfg=replace(base_rule.cfg, num_warps=16, warps_m=2, block_n=64)),
        # WMMA M-warp minimum: block_m < 16 * warps_m.
        replace(base_rule, cfg=replace(base_rule.cfg, block_m=16, warps_m=2, num_warps=4)),
        # Hard rows_per_thread >= 2 static_assert: block_n < 4 * num_warps.
        replace(
            base_rule, cfg=replace(base_rule.cfg, block_m=64, block_n=32, warps_m=4, num_warps=16)
        ),
        # Catch-all with block_k=64 and num_stages=2 violates k_chunks<=2 at block_size=256.
        replace(
            catchall_rule, cfg=replace(catchall_rule.cfg, block_m=128, block_n=128, num_stages=2)
        ),
        # RDNA4 64 KiB LDS overflow: 2 * (256 + 64) * 128 = 81,920 > 65,536.
        replace(
            base_rule,
            cfg=replace(
                base_rule.cfg,
                block_m=256,
                block_n=64,
                warps_m=8,
                num_warps=16,
                block_k=128,
                num_stages=2,
            ),
        ),
    ):
        bad_rules = (
            (*gfx_table.gemm.rules[:-1], bad_rule)
            if bad_rule.max_rows is None
            else (bad_rule, *gfx_table.gemm.rules[1:])
        )
        with pytest.raises(ValueError, match="AmdGemmTileRule"):
            amd_tuning.validate_tuning(
                replace(gfx_table, gemm=replace(gfx_table.gemm, rules=bad_rules)),
                arch="gfx1201",
            )

    # Validate AMD GEMV & fused-GEMV declarative table invariants.
    with pytest.raises(ValueError, match="catch-all"):
        amd_tuning.validate_tuning(
            replace(gfx_table, gemv=replace(gfx_table.gemv, rules=gfx_table.gemv.rules[:-1])),
            arch="gfx1201",
        )
    wave_catchall = gfx_table.gemv.rules[-1]
    for bad_gemv_rule in (
        amd_tuning.AmdGemvRule(
            block_size=128, max_rows=1, cfg=amd_tuning.AmdGemvSplitkConfig(warps_k=8)
        ),
        amd_tuning.AmdGemvRule(
            block_size=256, max_rows=9, cfg=amd_tuning.AmdGemvSplitkConfig(warps_k=8)
        ),
        amd_tuning.AmdGemvRule(
            block_size=256, max_rows=1, cfg=amd_tuning.AmdGemvSplitkConfig(warps_k=6)
        ),
        amd_tuning.AmdGemvRule(
            block_size=256, max_rows=None, cfg=amd_tuning.AmdGemvLdsConfig(num_warps=8)
        ),
        amd_tuning.AmdGemvRule(
            block_size=256,
            max_rows=2,
            cfg=amd_tuning.AmdGemvLdsConfig(num_warps=8, rows_per_warp=8),
        ),
        amd_tuning.AmdGemvRule(
            block_size=256, cfg=amd_tuning.AmdGemvWaveConfig(unroll_k=8, max_split_k=1)
        ),
    ):
        with pytest.raises(ValueError, match="AmdGemv"):
            amd_tuning.validate_tuning(
                replace(
                    gfx_table,
                    gemv=replace(gfx_table.gemv, rules=(bad_gemv_rule, wave_catchall)),
                ),
                arch="gfx1201",
            )
    # Fused rotquant GEMV: enforce 2-pass ABI limit (K=4096 M=4 requires 32 warps) and K catch-alls.
    with pytest.raises(ValueError, match="2-pass ABI"):
        amd_tuning.validate_tuning(
            replace(
                gfx_table,
                gemv_fused=replace(
                    gfx_table.gemv_fused,
                    rules=(
                        amd_tuning.AmdGemvFusedRule(
                            in_features=4096,
                            max_rows=4,
                            cfg=amd_tuning.AmdGemvFusedConfig(num_warps=16, rows_per_warp=2),
                        ),
                        *gfx_table.gemv_fused.rules,
                    ),
                ),
            ),
            arch="gfx1201",
        )
    with pytest.raises(ValueError, match="missing catch-all"):
        amd_tuning.validate_tuning(
            replace(
                gfx_table,
                gemv_fused=replace(
                    gfx_table.gemv_fused,
                    rules=tuple(r for r in gfx_table.gemv_fused.rules if r.in_features != 4096),
                ),
            ),
            arch="gfx1201",
        )

    # AMD 1-shot plan_prepared resolves wave-cliff-padded grid_n for GEMV directly.
    amd_plan = amd_backend.BACKEND.plan_prepared(
        LinearPlanInputs(
            target=AcceleratorTarget("hip", "gfx1201"),
            rows=1,
            out_features=2048,
            in_features=512,
            block_size=256,
            num_sms=32,
        )
    )
    assert amd_plan.kernel is not None
    assert amd_plan.kernel.name == "gemv"
    amd_cfg: Any = amd_plan.kernel.config
    assert type(amd_cfg).__name__ == "AmdGemvLaunch"
    assert amd_cfg.grid_n == 2304
    pinned_amd = amd_backend.make_backend(amd_tuning.ARCH_TUNINGS["gfx1200"]).plan_prepared(
        LinearPlanInputs(
            target=AcceleratorTarget("hip", "gfx1201"),
            rows=1,
            out_features=2048,
            in_features=4096,
            block_size=256,
            num_sms=32,
        )
    )
    assert pinned_amd.kernel is not None
    assert type(pinned_amd.kernel.config).__name__ == "AmdGemvLdsLaunch"


# ---------------------------------------------------------------------------
# Offline multi-target compile and register-spill checks
# ---------------------------------------------------------------------------


def _compile_and_assert_zero_spills(
    target: GPUTarget,
    *,
    rows: int,
    out_features: int,
    input_features: int,
    block_size: int,
    input_dtype: torch.dtype,
    bias_dtype: torch.dtype | None = None,
    num_sms: int = 64,
    num_projs: int = 1,
    has_row_offsets: bool = True,
) -> dict[str, triton.compiler.CompiledKernel]:
    kernels = compile_trellis_kernels(
        target,
        rows=rows,
        out_features=out_features,
        input_features=input_features,
        block_size=block_size,
        input_dtype=input_dtype,
        bias_dtype=bias_dtype,
        num_sms=num_sms,
        num_projs=num_projs,
        has_row_offsets=has_row_offsets,
        compile_fn=compile_and_assert_zero_spills,
    )
    assert kernels
    if target.backend == "hip" and "decode" in kernels:
        amdgcn = kernels["decode"].asm["amdgcn"]
        is_rdna4 = target.arch in ("gfx1200", "gfx1201")
        assert ("v_dot4_i32_i8" in amdgcn) == is_rdna4
        assert "v_mul_u32_u24" in amdgcn
    return kernels


@pytest.mark.parametrize("target", _PRIMARY_ISA_TARGETS)
@pytest.mark.parametrize(
    (
        "rows",
        "out_features",
        "input_features",
        "block_size",
        "input_dtype",
        "bias_dtype",
    ),
    [
        (1, 4096, 4096, 256, torch.bfloat16, None),
        (4, 4096, 2688, 128, torch.bfloat16, torch.bfloat16),
        (8, 4096, 4096, 256, torch.float16, torch.float16),
        (1, 64, 65536, 256, torch.bfloat16, None),
    ],
    ids=["m1-bs256", "m4-bs128", "m8-fp16-bias", "m1-splitk-nobias"],
)
def test_trellis_w8a8_compiles_without_spills_primary_targets(
    target: GPUTarget,
    rows: int,
    out_features: int,
    input_features: int,
    block_size: int,
    input_dtype: torch.dtype,
    bias_dtype: torch.dtype | None,
) -> None:
    _compile_and_assert_zero_spills(
        target,
        rows=rows,
        out_features=out_features,
        input_features=input_features,
        block_size=block_size,
        input_dtype=input_dtype,
        bias_dtype=bias_dtype,
        num_sms=64,
    )


@pytest.mark.parametrize("target", _SECONDARY_ISA_TARGETS)
def test_trellis_w8a8_compiles_without_spills_secondary_targets(target: GPUTarget) -> None:
    _compile_and_assert_zero_spills(
        target,
        rows=8,
        out_features=64,
        input_features=65536,
        block_size=128,
        input_dtype=torch.bfloat16,
        bias_dtype=torch.bfloat16,
        num_sms=64,
    )


def test_trellis_sm89_gemm_compiles_without_spills() -> None:
    kernels = _compile_and_assert_zero_spills(
        cuda_target(89),
        rows=17,
        out_features=64,
        input_features=256,
        block_size=256,
        input_dtype=torch.bfloat16,
        bias_dtype=torch.bfloat16,
        num_sms=58,
    )
    assert "gemm" in kernels


@pytest.mark.parametrize("target", [*_PRIMARY_ISA_TARGETS, *_SECONDARY_ISA_TARGETS])
@pytest.mark.parametrize(
    ("rows", "out_features", "block_size", "num_projs", "bias_dtype"),
    [
        (1, 4096, 128, 4, None),
        (4, 4096, 128, 3, torch.bfloat16),
        (8, 4096, 256, 2, torch.float32),
    ],
    ids=["m1-bs128-p4-nobias", "m4-bs128-p3-bias", "m8-bs256-p2-fp32bias"],
)
def test_trellis_multi_gemv_compiles_without_spills(
    target: GPUTarget,
    rows: int,
    out_features: int,
    block_size: int,
    num_projs: int,
    bias_dtype: torch.dtype | None,
) -> None:
    kernels = _compile_and_assert_zero_spills(
        target,
        rows=rows,
        out_features=out_features,
        input_features=2048,
        block_size=block_size,
        input_dtype=torch.bfloat16,
        bias_dtype=bias_dtype,
        num_sms=64,
        num_projs=num_projs,
    )
    expected_key = "gemv_multi"
    assert expected_key in kernels
    if target.backend == "cuda":
        assert ("griddepcontrol.wait" in kernels[expected_key].asm["ptx"]) is (
            int(target.arch) >= 100
        )


@pytest.mark.parametrize(
    (
        "rows",
        "out_features",
        "input_features",
        "block_size",
        "expected_key",
    ),
    [
        (1, 14336, 4096, 256, "gemv"),
        (1, 512, 4096, 256, "gemv"),
        (1, 1024, 4096, 256, "gemv"),
        (2, 4096, 4096, 256, "gemv"),
        (1, 4096, 4096, 256, "gemv"),
        (4, 4096, 2688, 128, "gemv"),
        (8, 4096, 14336, 256, "gemv"),
        (8, 64, 65536, 256, "gemv"),
        (1, 4096, 4096, 128, "gemv"),
        (4, 1024, 512, 64, "gemv"),
        (17, 64, 256, 128, "gemm"),
        (1, 77, 512, 256, "gemv"),
        (1, 256, 256, 16, "decode"),
        (1, 64, 512, 32, "decode"),
    ],
    ids=[
        "m1-14336x4096-u2",
        "m1-512x4096-no-splitk",
        "m1-1024x4096-w8a8-splitk",
        "m2-4096x4096-u2-splitk",
        "m1-4096x4096-splitk",
        "m4-2688-bs128",
        "m8-4096x14336-splitk",
        "m8-64x65536-splitk",
        "m1-bs128-splitk",
        "m4-bs64",
        "m17-gluon-w8a8",
        "m1-odd-n",
        "m1-bs16-decode",
        "m1-bs32-decode",
    ],
)
def test_trellis_sm120_regimes_compile_without_spills(
    rows: int,
    out_features: int,
    input_features: int,
    block_size: int,
    expected_key: str,
) -> None:
    kernels = _compile_and_assert_zero_spills(
        cuda_target(120),
        rows=rows,
        out_features=out_features,
        input_features=input_features,
        block_size=block_size,
        input_dtype=torch.bfloat16,
        bias_dtype=torch.bfloat16,
        num_sms=170,
    )
    assert expected_key in kernels
    ptx = kernels[expected_key].asm["ptx"]
    assert "dp4a.s32.s32" in ptx
    assert "dp4a.s32.u32" not in ptx


@REQUIRES_LINUX_HIP
@pytest.mark.parametrize(
    (
        "rows",
        "out_features",
        "input_features",
        "block_size",
        "expected_key",
    ),
    [
        (1, 14336, 4096, 256, "gemv"),
        (2, 4096, 4096, 256, "gemv"),
        (4, 4096, 2688, 128, "gemv"),
        (8, 4096, 4096, 256, "gemv"),
        (8, 14336, 4096, 256, "gemv"),
        (8, 4096, 14336, 256, "gemv"),
        (8, 64, 65536, 128, "gemv"),
        (4, 77, 512, 32, "gemv"),
        (16, 77, 128, 32, "decode"),
    ],
    ids=[
        "m1-14336x4096",
        "m2-4096x4096-bn2",
        "m4-2688-bs128",
        "m8-4096x4096-bs256",
        "m8-14336x4096-bs256",
        "m8-4096x14336-bn2",
        "m8-64x65536-bs128-splitk",
        "m4-odd-n-bs32",
        "m16-odd-n-bs32-decode",
    ],
)
def test_trellis_rdna4_regimes_compile_without_spills(
    rows: int,
    out_features: int,
    input_features: int,
    block_size: int,
    expected_key: str,
) -> None:
    kernels = _compile_and_assert_zero_spills(
        hip_target(),
        rows=rows,
        out_features=out_features,
        input_features=input_features,
        block_size=block_size,
        input_dtype=torch.bfloat16,
        bias_dtype=torch.bfloat16,
        num_sms=32,
    )
    assert expected_key in kernels
    amdgcn = kernels[expected_key].asm["amdgcn"]
    assert "v_dot4_i32_i8" in amdgcn
    assert "v_dot4_u32_u8" not in amdgcn
    assert "v_mul_u32_u24" in amdgcn
    lds = re.search(r"\.group_segment_fixed_size:\s*(\d+)", amdgcn)
    assert lds is not None
    assert int(lds.group(1)) == 0


@REQUIRES_LINUX_HIP
@pytest.mark.parametrize("arch", ["gfx1200", "gfx1201"])
@pytest.mark.parametrize(
    ("rows", "block_size", "input_dtype", "bias_dtype"),
    [
        (9, 64, torch.bfloat16, None),
        (16, 128, torch.float16, torch.float16),
        (16, 256, torch.bfloat16, None),
        (24, 64, torch.float32, torch.float32),
        (32, 256, torch.bfloat16, torch.float32),
        (32, 256, torch.float16, torch.float16),
        (48, 256, torch.float16, None),
        (64, 128, torch.bfloat16, torch.bfloat16),
        (128, 256, torch.bfloat16, torch.bfloat16),
        (256, 64, torch.bfloat16, torch.bfloat16),
        (256, 128, torch.float16, None),
        (256, 256, torch.bfloat16, None),
        (384, 256, torch.bfloat16, torch.bfloat16),
        (384, 64, torch.float16, None),
        (512, 128, torch.bfloat16, torch.bfloat16),
        (512, 256, torch.bfloat16, torch.bfloat16),
        (512, 64, torch.float16, None),
    ],
    ids=[
        "m9-bs64-bf16-nobias",
        "m16-bs128-fp16",
        "m16-bs256-bf16-nobias",
        "m24-bs64-fp32",
        "m32-bs256-bf16-fp32bias",
        "m32-bs256-fp16",
        "m48-bs256-fp16-nobias",
        "m64-bs128-bf16",
        "m128-bs256-bf16",
        "m256-bs64-bf16",
        "m256-bs128-fp16-nobias",
        "m256-bs256-bf16-nobias",
        "m384-bs256-bf16",
        "m384-bs64-fp16-nobias",
        "m512-bs128-bf16",
        "m512-bs256-bf16",
        "m512-bs64-fp16-nobias",
    ],
)
def test_trellis_rdna4_gluon_w8a8_compiles_without_spills(
    arch: str,
    rows: int,
    block_size: int,
    input_dtype: torch.dtype,
    bias_dtype: torch.dtype | None,
) -> None:
    kernels = _compile_and_assert_zero_spills(
        hip_target(arch),
        rows=rows,
        out_features=128,
        input_features=block_size * 4,
        block_size=block_size,
        input_dtype=input_dtype,
        bias_dtype=bias_dtype,
        num_sms=32,
    )
    assert "gemm" in kernels
    amdgcn = assert_amdgcn_clean(
        kernels["gemm"], max_sgpr_spills=0, check_lds_only_fences=True, context=f"{arch} gemm"
    )
    assert "v_wmma_i32_16x16x16_iu8" in amdgcn
    assert "v_mul_u32_u24" in amdgcn
    assert "v_dot4_i32_i8" in amdgcn
    assert "v_dot4_u32_u8" not in amdgcn
    assert "v_perm_b32" in amdgcn
    assert "v_alignbit_b32" in amdgcn
    assert "v_rndne_f32" not in amdgcn


@REQUIRES_LINUX_HIP
@pytest.mark.parametrize("arch", ["gfx1200", "gfx1201"])
@pytest.mark.parametrize(
    (
        "rows",
        "out_features",
        "input_features",
        "block_size",
        "input_dtype",
        "bias_dtype",
        "expect_gluon_splitk",
    ),
    [
        (8, 2048, 512, 256, torch.bfloat16, torch.bfloat16, False),
        (8, 4096, 4096, 128, torch.bfloat16, torch.bfloat16, False),
        (16, 2048, 14336, 256, torch.bfloat16, torch.bfloat16, True),
        (16, 2048, 14336, 256, torch.float16, None, True),
        (32, 2048, 14336, 128, torch.bfloat16, torch.bfloat16, True),
        (32, 2048, 14336, 256, torch.float32, torch.float32, True),
        (256, 8192, 4096, 256, torch.bfloat16, torch.bfloat16, False),
        (384, 4096, 4096, 256, torch.bfloat16, torch.bfloat16, False),
        (512, 2048, 4096, 256, torch.bfloat16, torch.bfloat16, False),
        (512, 8192, 4096, 256, torch.bfloat16, torch.bfloat16, False),
    ],
    ids=[
        "m8-shallow-k-bs256-bf16",
        "m8-wide-n-bs128-bf16",
        "m16-splitk-bk256-bf16",
        "m16-splitk-bk256-fp16-nobias",
        "m32-splitk-nw8-bk128-bf16",
        "m32-splitk-bk256-fp32",
        "m256-highcta-bf16",
        "m384-highcta-bf16",
        "m512-smalln-bf16",
        "m512-highcta-bf16",
    ],
)
def test_trellis_rdna4_gluon_w8a8_splitk_and_highcta_compile_without_spills(
    arch: str,
    rows: int,
    out_features: int,
    input_features: int,
    block_size: int,
    input_dtype: torch.dtype,
    bias_dtype: torch.dtype | None,
    expect_gluon_splitk: bool,
) -> None:
    kernels = _compile_and_assert_zero_spills(
        hip_target(arch),
        rows=rows,
        out_features=out_features,
        input_features=input_features,
        block_size=block_size,
        input_dtype=input_dtype,
        bias_dtype=bias_dtype,
        num_sms=32,
    )
    assert "gemm" in kernels
    assert "gemm_reduce" not in kernels
    assert_amdgcn_clean(
        kernels["gemm"],
        max_sgpr_spills=0,
        check_lds_only_fences=True,
        context=f"{arch} gemm",
    )
    gluon_asm = kernels["gemm"].asm["amdgcn"]
    for instr in (
        "v_wmma_i32_16x16x16_iu8",
        "v_mul_u32_u24",
        "v_dot4_i32_i8",
        "v_alignbit_b32",
    ):
        assert instr in gluon_asm
    assert ("global_atomic_add_u32" in gluon_asm) is expect_gluon_splitk
    assert ("global_atomic_swap_b32" in gluon_asm) is expect_gluon_splitk
    assert ("s_wait_storecnt 0x0" in gluon_asm) is expect_gluon_splitk
    assert "v_dot4_u32_u8" not in gluon_asm
    assert "v_rndne_f32" not in gluon_asm


@pytest.mark.parametrize(
    ("target", "rows", "block_size"),
    [
        pytest.param(hip_target(), 4, 256, marks=REQUIRES_LINUX_HIP, id="rdna4-m4"),
        pytest.param(hip_target(), 513, 256, marks=REQUIRES_LINUX_HIP, id="rdna4-m513"),
        pytest.param(hip_target(), 16, 32, marks=REQUIRES_LINUX_HIP, id="rdna4-bs32"),
        pytest.param(cuda_target(120), 8, 256, id="sm120-m8"),
        pytest.param(cuda_target(120), 257, 256, id="sm120-m257"),
        pytest.param(cuda_target(120), 16, 32, id="sm120-bs32"),
        pytest.param(cuda_target(120), 257, 64, id="sm120-m257-bs64"),
        pytest.param(cuda_target(120), 257, 128, id="sm120-m257-bs128"),
    ],
)
def test_trellis_gluon_w8a8_excludes_ineligible_configs(
    target: GPUTarget,
    rows: int,
    block_size: int,
) -> None:
    kernels = compile_trellis_kernels(
        target,
        rows=rows,
        out_features=128,
        input_features=block_size * 4,
        block_size=block_size,
        input_dtype=torch.bfloat16,
        bias_dtype=torch.bfloat16,
        num_sms=170 if target.backend == "cuda" else 64,
    )
    assert "gemm" not in kernels
    assert "gemm_reduce" not in kernels


@pytest.mark.parametrize(
    "spec",
    [
        pytest.param(
            (120, 9, 4096, 4096, 256, torch.bfloat16, None, True),
            id="sm120-m9-bs256-splitk",
        ),
        pytest.param(
            (120, 16, 128, 256, 64, torch.float16, torch.float16, False),
            id="sm120-m16-bs64-unsplit-fp16",
        ),
        pytest.param(
            (120, 32, 4096, 14336, 256, torch.bfloat16, torch.float32, True),
            id="sm120-m32-bs256-splitk-fp32bias",
        ),
        pytest.param(
            (120, 24, 128, 384, 128, torch.float32, torch.float32, False),
            id="sm120-m24-bs128-unsplit-fp32",
        ),
        pytest.param(
            (120, 48, 256, 768, 64, torch.float16, None, False),
            id="sm120-m48-bs64-unsplit-fp16",
        ),
        pytest.param(
            (120, 64, 5120, 14336, 256, torch.bfloat16, torch.bfloat16, True),
            id="sm120-m64-bs256-splitk",
        ),
        pytest.param(
            (120, 96, 4096, 14336, 256, torch.bfloat16, torch.float32, True),
            id="sm120-m96-bs256-splitk",
        ),
        pytest.param(
            (120, 128, 14336, 4096, 128, torch.float16, None, False),
            id="sm120-m128-bs128-unsplit",
        ),
        pytest.param(
            (120, 256, 14336, 4096, 64, torch.bfloat16, None, False),
            id="sm120-m256-bs64-unsplit",
        ),
        pytest.param(
            (120, 256, 14336, 4096, 128, torch.float16, None, False),
            id="sm120-m256-bs128-unsplit",
        ),
        pytest.param(
            (120, 256, 14336, 4096, 256, torch.float16, None, False),
            id="sm120-m256-bs256-unsplit",
        ),
        # SM80/SM86/SM89/SM121 canaries covering Split-K and unsplit codegen.
        pytest.param(
            (80, 64, 5120, 14336, 256, torch.bfloat16, torch.bfloat16, True),
            id="sm80-m64-bs256-splitk-canary",
        ),
        pytest.param(
            (80, 256, 14336, 4096, 256, torch.bfloat16, torch.bfloat16, False),
            id="sm80-m256-bs256-unsplit-canary",
        ),
        pytest.param(
            (86, 64, 5120, 14336, 256, torch.bfloat16, torch.bfloat16, True),
            id="sm86-m64-bs256-splitk-canary",
        ),
        pytest.param(
            (89, 128, 14336, 4096, 128, torch.bfloat16, None, True),
            id="sm89-m128-bs128-splitk-canary",
        ),
        pytest.param(
            (120, 256, 2048, 16384, 256, torch.bfloat16, torch.bfloat16, True),
            id="sm120-m256-bs256-splitk-tall-tile",
        ),
        pytest.param(
            (121, 64, 5120, 14336, 256, torch.bfloat16, torch.bfloat16, True),
            id="sm121-m64-bs256-splitk-canary",
        ),
        pytest.param(
            (121, 128, 14336, 4096, 128, torch.bfloat16, None, False),
            id="sm121-m128-bs128-unsplit-canary",
        ),
    ],
)
def test_trellis_sm12x_gluon_w8a8_compiles_without_spills(
    spec: tuple[int, int, int, int, int, torch.dtype, torch.dtype | None, bool],
) -> None:
    (
        arch,
        rows,
        out_features,
        input_features,
        block_size,
        input_dtype,
        bias_dtype,
        expect_gluon_splitk,
    ) = spec
    kernels = _compile_and_assert_zero_spills(
        cuda_target(arch),
        rows=rows,
        out_features=out_features,
        input_features=input_features,
        block_size=block_size,
        input_dtype=input_dtype,
        bias_dtype=bias_dtype,
        num_sms=170,
    )
    assert "gemm" in kernels
    assert "gemm_reduce" not in kernels
    ptx = kernels["gemm"].asm["ptx"]
    assert ("atom.global.gpu.acq_rel.add" in ptx) is expect_gluon_splitk
    assert ("atom.global.gpu.relaxed.exch" in ptx) is expect_gluon_splitk
    assert "mma.sync.aligned" in ptx
    assert "shfl.sync.idx.b32" in ptx
    assert "dp4a.s32.s32" in ptx
    assert "dp4a.s32.u32" not in ptx
    assert "prmt.b32" in ptx
    assert "cvt.rni.s32.f32" not in ptx
    assert "shf.r.wrap.b32" in ptx
    assert "cp.async" in ptx


@pytest.mark.parametrize(
    "spec",
    [
        pytest.param(
            (120, 1, 512, 256, 64, torch.bfloat16, None, False, 2),
            id="sm120-m1-bs64-warps_k2-nobias",
        ),
        pytest.param(
            (120, 2, 14336, 4096, 64, torch.float16, torch.bfloat16, False, 1),
            id="sm120-m2-bs64-fp16",
        ),
        pytest.param(
            (120, 4, 1024, 16384, 64, torch.bfloat16, torch.float32, False, 4),
            id="sm120-m4-bs64-warps_k4-fp32bias",
        ),
        pytest.param(
            (120, 8, 1024, 4096, 64, torch.float32, torch.float32, False, 2),
            id="sm120-m8-bs64-fp32-warps_k2",
        ),
        pytest.param(
            (120, 1, 14336, 4096, 128, torch.bfloat16, torch.bfloat16, False, 1),
            id="sm120-m1-bs128-unsplit-bf16",
        ),
        pytest.param(
            (120, 3, 1024, 4096, 128, torch.float16, torch.float16, False, 4),
            id="sm120-m3-bs128-warps_k4-fp16",
        ),
        pytest.param(
            (120, 5, 77, 1024, 128, torch.bfloat16, None, False, 4),
            id="sm120-m5-bs128-oddn-warps_k4",
        ),
        pytest.param(
            (120, 1, 14336, 4096, 256, torch.bfloat16, None, False, 1),
            id="sm120-m1-bs256-unsplit-nobias",
        ),
        pytest.param(
            (120, 1, 14336, 4096, 256, torch.bfloat16, torch.bfloat16, False, 1),
            id="sm120-m1-bs256-unsplit-bias",
        ),
        pytest.param(
            (120, 1, 2048, 4096, 256, torch.bfloat16, None, False, 2),
            id="sm120-m1-bs256-warps_k2-outproj",
        ),
        pytest.param(
            (120, 1, 4096, 4096, 256, torch.bfloat16, None, False, 1),
            id="sm120-m1-bs256-warps_n2-medn",
        ),
        pytest.param(
            (120, 1, 14336, 4096, 256, torch.bfloat16, None, False, 1),
            id="sm120-m1-bs256-1w4-shallowk",
        ),
        pytest.param(
            (120, 1, 14336, 8192, 256, torch.bfloat16, None, False, 1),
            id="sm120-m1-bs256-warps_n2-rpw2-wide",
        ),
        pytest.param(
            (120, 4, 14336, 4096, 256, torch.bfloat16, None, False, 1),
            id="sm120-m4-bs256-warps_n2-rpw2-wide",
        ),
        pytest.param(
            (120, 1, 256, 8192, 256, torch.bfloat16, None, False, 8),
            id="sm120-m1-bs256-warps_k8-tinyn",
        ),
        pytest.param(
            (120, 1, 64, 16384, 256, torch.bfloat16, None, False, 16),
            id="sm120-m1-bs256-warps_k16-tinyn",
        ),
        pytest.param(
            (120, 1, 256, 7168, 256, torch.bfloat16, None, False, 4),
            id="sm120-m1-bs256-warps_k4-nonpow2k",
        ),
        pytest.param(
            (120, 1, 64, 65536, 256, torch.bfloat16, None, False, 16),
            id="sm120-m1-bs256-warps_k16-unsplit",
        ),
        pytest.param(
            (120, 2, 64, 65536, 256, torch.bfloat16, None, True, 8),
            id="sm120-m2-bs256-warps_k8-splitk",
        ),
        pytest.param(
            (120, 4, 256, 32768, 256, torch.bfloat16, torch.bfloat16, True, 8),
            id="sm120-m4-bs256-warps_k8-splitk-bias-maxnreg64",
        ),
        pytest.param(
            (120, 8, 256, 16384, 128, torch.bfloat16, torch.bfloat16, True, 4),
            id="sm120-m8-bs128-splitk-bias-maxnreg96",
        ),
        pytest.param(
            (120, 2, 1024, 8192, 256, torch.float16, torch.float16, False, 4),
            id="sm120-m2-bs256-warps_k4-fp16",
        ),
        pytest.param(
            (120, 4, 1024, 8192, 256, torch.float32, torch.float32, False, 4),
            id="sm120-m4-bs256-warps_k4-fp32",
        ),
        pytest.param(
            (120, 8, 1024, 8192, 256, torch.bfloat16, torch.float32, False, 2),
            id="sm120-m8-bs256-warps_k2",
        ),
        pytest.param(
            (120, 8, 77, 512, 256, torch.bfloat16, torch.bfloat16, False, 1),
            id="sm120-m8-bs256-oddn-bf16",
        ),
        # SM80/SM86/SM89/SM121 canaries covering zero-spill warps_k, warps_n=2, and Split-K GEMV.
        pytest.param(
            (80, 1, 256, 8192, 256, torch.bfloat16, torch.bfloat16, False, 8),
            id="sm80-m1-bs256-warps_k8-canary",
        ),
        pytest.param(
            (80, 4, 64, 65536, 256, torch.bfloat16, torch.bfloat16, True, 16),
            id="sm80-m4-bs256-warps_k16-splitk-canary",
        ),
        pytest.param(
            (86, 1, 14336, 4096, 256, torch.bfloat16, torch.bfloat16, False, 1),
            id="sm86-m1-bs256-unsplit-canary",
        ),
        pytest.param(
            (86, 8, 256, 8192, 256, torch.bfloat16, None, False, 4),
            id="sm86-m8-bs256-warps_k4-canary",
        ),
        pytest.param(
            (89, 8, 1024, 4096, 128, torch.bfloat16, torch.bfloat16, False, 2),
            id="sm89-m8-bs128-warps_k2-canary",
        ),
        pytest.param(
            (121, 1, 256, 8192, 256, torch.bfloat16, torch.bfloat16, False, 8),
            id="sm121-m1-bs256-warps_k8-canary",
        ),
        pytest.param(
            (121, 1, 4096, 4096, 256, torch.bfloat16, torch.bfloat16, False, 1),
            id="sm121-m1-bs256-warps_n2-canary",
        ),
        pytest.param(
            (121, 4, 1024, 4096, 128, torch.bfloat16, torch.bfloat16, False, 4),
            id="sm121-m4-bs128-warps_k4-canary",
        ),
        pytest.param(
            (121, 8, 1024, 8192, 256, torch.float16, torch.float32, False, 2),
            id="sm121-m8-bs256-warps_k2-canary",
        ),
    ],
)
def test_trellis_sm12x_w8a8_gemv_compiles_without_spills(
    spec: tuple[int, int, int, int, int, torch.dtype, torch.dtype | None, bool, int],
) -> None:
    (
        arch,
        rows,
        out_features,
        input_features,
        block_size,
        input_dtype,
        bias_dtype,
        expect_splitk_canary,
        expect_warps_k_canary,
    ) = spec
    planned = _plan_nvidia_gemv(
        AcceleratorTarget("cuda", f"sm{arch}"),
        170,
        rows,
        out_features=out_features,
        in_features=input_features,
        block_size=block_size,
        has_bias=bias_dtype is not None,
    )
    assert planned is not None
    if expect_splitk_canary:
        assert planned.split_k > 1
    if expect_warps_k_canary == 1 and out_features >= 12288:
        assert planned.warps_k == 1
    elif expect_warps_k_canary >= 8:
        assert planned.warps_k >= 8

    kernels = _compile_and_assert_zero_spills(
        cuda_target(arch),
        rows=rows,
        out_features=out_features,
        input_features=input_features,
        block_size=block_size,
        input_dtype=input_dtype,
        bias_dtype=bias_dtype,
        num_sms=170,
    )
    assert "gemv" in kernels
    assert "gemv_fp16" not in kernels
    assert "gemv_reduce" not in kernels
    ptx = kernels["gemv"].asm["ptx"]
    is_splitk = planned.split_k > 1
    assert ("atom.global.gpu.acq_rel.add" in ptx) is is_splitk
    assert ("atom.global.gpu.relaxed.exch" in ptx) is is_splitk
    if planned.warps_k == 1 and not is_splitk:
        assert kernels["gemv"].metadata.shared == 0
        assert ".shared" not in ptx
        assert "bar.sync" not in ptx
    else:
        if planned.warps_k > 1 and not is_splitk:
            assert kernels["gemv"].metadata.shared == 4 * planned.warps_k * planned.rows_per_warp
        assert "bar.sync" in ptx
    assert "shfl.sync.idx.b32" in ptx
    assert "dp4a.s32.s32" in ptx
    assert "dp4a.s32.u32" not in ptx
    assert "prmt.b32" in ptx
    assert "cvt.rni.s32.f32" not in ptx
    assert "shf.r.wrap.b32" in ptx
    assert ("griddepcontrol.wait" in ptx) is (arch >= 100)
    if block_size == 256:
        assert "ld.global.cs.v2.u32" in ptx
        assert "ld.global.cs.u32" not in ptx


@REQUIRES_LINUX_HIP
@pytest.mark.parametrize("arch", ["gfx1200", "gfx1201"])
@pytest.mark.parametrize(
    (
        "rows",
        "out_features",
        "input_features",
        "block_size",
        "input_dtype",
        "bias_dtype",
        "expect_splitk",
    ),
    [
        (1, 512, 512, 256, torch.bfloat16, torch.bfloat16, False),
        (2, 129, 256, 16, torch.float16, None, False),
        (3, 256, 512, 64, torch.bfloat16, torch.float32, False),
        (4, 256, 384, 128, torch.float16, torch.float16, False),
        (4, 256, 2688, 128, torch.bfloat16, torch.bfloat16, False),
        (2, 77, 512, 32, torch.float32, None, False),
        (4, 8192, 512, 256, torch.bfloat16, torch.bfloat16, False),
        (8, 512, 1024, 256, torch.bfloat16, torch.bfloat16, False),
        (4, 65, 65536, 256, torch.bfloat16, torch.float32, True),
    ],
    ids=[
        "m1-bs256-bf16",
        "m2-oddn-bs16-fp16-nobias",
        "m3-bs64-bf16-fp32bias",
        "m4-bs128-fp16",
        "m4-2688-bs128-bf16",
        "m2-oddn-bs32-fp32-nobias",
        "m4-n8192-bs256-nw2-bf16",
        "m8-n512-k1024-bs256-nw2-bf16",
        "m4-n65-k65536-splitk",
    ],
)
def test_trellis_rdna4_int8_gemv_compiles_without_spills(
    arch: str,
    rows: int,
    out_features: int,
    input_features: int,
    block_size: int,
    input_dtype: torch.dtype,
    bias_dtype: torch.dtype | None,
    expect_splitk: bool,
) -> None:
    kernels = _compile_and_assert_zero_spills(
        hip_target(arch),
        rows=rows,
        out_features=out_features,
        input_features=input_features,
        block_size=block_size,
        input_dtype=input_dtype,
        bias_dtype=bias_dtype,
        num_sms=32,
    )
    assert "gemv" in kernels
    assert "gemv_reduce" not in kernels
    amdgcn = assert_amdgcn_clean(kernels["gemv"], max_sgpr_spills=0, context=f"{arch} gemv")
    lds = re.search(r"\.group_segment_fixed_size:\s*(\d+)", amdgcn)
    assert lds is not None
    assert int(lds.group(1)) == 0
    assert ("global_atomic_add_u32" in amdgcn) == expect_splitk
    assert ("global_atomic_swap_b32" in amdgcn) == expect_splitk
    assert ("s_wait_storecnt 0x0" in amdgcn) == expect_splitk
    assert "v_dot4_i32_i8" in amdgcn
    assert "v_dot4_u32_u8" not in amdgcn
    assert "ds_bpermute_b32" in amdgcn
    assert "v_mul_u32_u24" in amdgcn
    assert "v_perm_b32" in amdgcn
    assert "v_rndne_f32" not in amdgcn


@pytest.mark.parametrize(
    ("target", "rows", "input_dtype", "block_size"),
    [
        pytest.param(
            hip_target(),
            9,
            torch.bfloat16,
            256,
            marks=REQUIRES_LINUX_HIP,
            id="rdna4-m9",
        ),
        pytest.param(cuda_target(120), 2, torch.bfloat16, 32, id="sm120-bs32"),
        pytest.param(cuda_target(120), 9, torch.bfloat16, 256, id="sm120-m9"),
    ],
)
def test_trellis_gemv_excludes_ineligible_configs(
    target: GPUTarget,
    rows: int,
    input_dtype: torch.dtype,
    block_size: int,
) -> None:
    kernels = compile_trellis_kernels(
        target,
        rows=rows,
        out_features=128,
        input_features=block_size * 4,
        block_size=block_size,
        input_dtype=input_dtype,
        bias_dtype=input_dtype,
        num_sms=170 if target.backend == "cuda" else 64,
    )
    assert "gemv" not in kernels
    assert "gemv_reduce" not in kernels


@REQUIRES_LINUX_HIP
@pytest.mark.parametrize("arch", ["gfx1200", "gfx1201"])
@pytest.mark.parametrize(
    ("rows", "out_features", "in_features", "dtype", "bias_dtype"),
    [
        (1, 2048, 4096, torch.bfloat16, None),
        (2, 2048, 4096, torch.bfloat16, torch.bfloat16),
        (4, 2048, 4096, torch.bfloat16, torch.float32),
        (5, 2048, 4096, torch.bfloat16, None),
        (6, 2048, 4096, torch.bfloat16, torch.bfloat16),
        (8, 2048, 4096, torch.bfloat16, torch.float32),
        (1, 4096, 2048, torch.float16, torch.float16),
        (4, 6144, 2048, torch.float32, torch.float32),
        (6, 6144, 2048, torch.bfloat16, torch.bfloat16),
        (8, 1024, 2048, torch.float16, torch.float16),
        (4, 2048, 1024, torch.bfloat16, None),
        (6, 2048, 1024, torch.bfloat16, torch.bfloat16),
        (8, 2048, 1024, torch.bfloat16, None),
    ],
    ids=[
        "out-proj-m1-bf16",
        "out-proj-m2-bf16-bias",
        "out-proj-m4-bf16-fp32bias",
        "out-proj-m5-bf16",
        "out-proj-m6-bf16-bias",
        "out-proj-m8-bf16-fp32bias",
        "k2048-n4096-m1-fp16",
        "k2048-n6144-m4-fp32",
        "k2048-n6144-m6-bf16",
        "k2048-n1024-m8-fp16",
        "k1024-n2048-m4-bf16",
        "k1024-n2048-m6-bf16",
        "k1024-n2048-m8-bf16",
    ],
)
def test_rdna4_fused_rotquant_gemv_offline_compile_zero_spills(
    arch: str,
    rows: int,
    out_features: int,
    in_features: int,
    dtype: torch.dtype,
    bias_dtype: torch.dtype | None,
) -> None:
    target = hip_target(arch)
    kernels = _compile_and_assert_zero_spills(
        target,
        rows=rows,
        out_features=out_features,
        input_features=in_features,
        block_size=256,
        input_dtype=dtype,
        bias_dtype=bias_dtype,
        num_sms=32 if arch == "gfx1200" else 64,
    )
    assert "gemv_fused" in kernels
    amdgcn = kernels["gemv_fused"].asm["amdgcn"]
    assert "v_dot4_i32_i8" in amdgcn
    assert "ds_bpermute_b32" in amdgcn


def test_rdna4_fused_rotquant_gemv_policy_exclusions() -> None:
    target = hip_target()
    # Huge N (lm_head), M > 8, non-256 block_size, and unsupported K fall back to prepared GEMV.
    for rows, out_f, in_f, bs in (
        (1, 248320, 2048, 256),
        (9, 2048, 4096, 256),
        (1, 2048, 4096, 128),
        (1, 2048, 512, 256),
        (1, 2048, 8192, 256),
    ):
        kernels = _capture_compile_asts(
            target,
            rows=rows,
            out_features=out_f,
            input_features=in_f,
            block_size=bs,
            input_dtype=torch.bfloat16,
            num_sms=64,
        )
        assert "gemv_fused" not in kernels, (rows, out_f, in_f, bs)


@REQUIRES_LINUX_HIP
@pytest.mark.parametrize("arch", ["gfx1200", "gfx1201"])
@pytest.mark.parametrize(
    ("rows", "out_features", "in_features", "dtype", "bias_dtype", "num_projs", "expected_key"),
    [
        (1, 256, 8192, torch.bfloat16, None, 1, "gemv_multiwarp"),
        (4, 256, 8192, torch.bfloat16, torch.float32, 1, "gemv_multiwarp"),
        (6, 256, 8192, torch.bfloat16, torch.bfloat16, 1, "gemv_multiwarp"),
        (8, 256, 8192, torch.bfloat16, torch.float32, 1, "gemv_multiwarp"),
        (1, 256, 4096, torch.float16, torch.float16, 1, "gemv_multiwarp"),
        (1, 256, 3072, torch.bfloat16, None, 1, "gemv_multiwarp"),
        (1, 256, 16384, torch.bfloat16, torch.bfloat16, 1, "gemv_multiwarp"),
        (1, 2048, 4096, torch.bfloat16, None, 1, "gemv_multiwarp"),
        (4, 2048, 4096, torch.bfloat16, torch.float32, 1, "gemv_multiwarp"),
        (5, 2048, 4096, torch.bfloat16, None, 1, "gemv_multiwarp"),
        (6, 2048, 4096, torch.bfloat16, torch.bfloat16, 1, "gemv_multiwarp"),
        (8, 2048, 4096, torch.bfloat16, torch.float32, 1, "gemv_multiwarp"),
        (1, 2048, 1024, torch.float16, torch.float16, 1, "gemv_multiwarp"),
        (1, 2048, 3072, torch.bfloat16, None, 1, "gemv_multiwarp"),
        (1, 4096, 4096, torch.bfloat16, torch.bfloat16, 1, "gemv_multiwarp"),
        (1, 8192, 2048, torch.float32, torch.float32, 1, "gemv_multiwarp"),
        (1, 2048, 8192, torch.bfloat16, None, 1, "gemv_multiwarp"),
        (1, 2048, 6144, torch.bfloat16, torch.bfloat16, 1, "gemv_multiwarp"),
        (1, 2048, 768, torch.bfloat16, None, 1, "gemv_multiwarp"),
        (8, 4096, 3840, torch.float16, torch.float32, 1, "gemv_multiwarp"),
        (4, 517, 6656, torch.bfloat16, torch.bfloat16, 1, "gemv_multiwarp"),
        (4, 39936, 6656, torch.bfloat16, torch.bfloat16, 1, "gemv_multiwarp"),
        (1, 202752, 6656, torch.bfloat16, None, 1, "gemv_multiwarp"),
        (6, 4640, 6656, torch.bfloat16, torch.float32, 1, "gemv_multiwarp"),
        (1, 4096, 13056, torch.bfloat16, None, 1, "gemv_multiwarp"),
        (4, 4096, 14336, torch.bfloat16, torch.bfloat16, 1, "gemv_multiwarp"),
        (1, 6656, 19968, torch.bfloat16, None, 1, "gemv_multiwarp"),
        (4, 6656, 19968, torch.bfloat16, torch.float32, 1, "gemv_multiwarp"),
        (6, 517, 19968, torch.float16, torch.float16, 1, "gemv_multiwarp"),
        (1, 256, 6656, torch.bfloat16, None, 1, "gemv_multiwarp"),
        (4, 256, 19968, torch.bfloat16, torch.float32, 1, "gemv_multiwarp"),
        (8, 256, 19968, torch.bfloat16, None, 1, "gemv_multiwarp"),
        (1, 5120, 2048, torch.bfloat16, None, 3, "gemv_multi_lds"),
        (1, 10240, 2048, torch.bfloat16, torch.bfloat16, 3, "gemv_multi_lds"),
        (1, 9216, 2048, torch.float16, torch.float32, 4, "gemv_multi_lds"),
        (4, 4096, 4096, torch.bfloat16, None, 2, "gemv_multi_lds"),
        (6, 5120, 2048, torch.bfloat16, torch.bfloat16, 3, "gemv_multi_lds"),
        (8, 4096, 4096, torch.bfloat16, None, 2, "gemv_multi_lds"),
        (1, 39936, 6656, torch.bfloat16, torch.bfloat16, 2, "gemv_multi_lds"),
        (4, 39936, 6656, torch.bfloat16, None, 2, "gemv_multi_lds"),
        (1, 13312, 19968, torch.bfloat16, None, 2, "gemv_multi_lds"),
    ],
    ids=[
        "splitk-256x8192-m1-bf16",
        "splitk-256x8192-m4-fp32bias",
        "splitk-256x8192-m6-bf16",
        "splitk-256x8192-m8-fp32bias",
        "splitk-256x4096-m1-fp16bias",
        "splitk-256x3072-bpw3-m1",
        "splitk-256x16384-wk16-m1",
        "lds-r1-2048x4096-m1",
        "lds-r1-2048x4096-m4-fp32bias",
        "lds-r1-2048x4096-m5",
        "lds-r1-2048x4096-m6-bias",
        "lds-r1-2048x4096-m8-fp32bias",
        "lds-r1-2048x1024-nw4-fp16",
        "lds-r1-2048x3072-bpr12-m1",
        "lds-r2-4096x4096-m1-bias",
        "lds-r2-8192x2048-m1-fp32",
        "lds-r2-2048x8192-bpr32-m1",
        "lds-r2-2048x6144-bpr24-m1",
        "lds-bpr3-k768-m1",
        "lds-bpr15-k3840-m8",
        "lds-bpr26-odd-n517-m4",
        "lds-bpr26-n39936-m4",
        "lds-bpr26-n202752-m1",
        "lds-tiled-bpr26-m6",
        "lds-tiled-bpr51-h2-k13056-m1",
        "lds-tiled-bpr56-k14336-m4",
        "lds-tiled-bpr78-k19968-m1",
        "lds-tiled-bpr78-k19968-m4",
        "lds-tiled-bpr78-odd-n517-m6",
        "splitk-gen-bpr26-m1",
        "splitk-gen-bpr78-m4",
        "splitk-gen-bpr78-m8",
        "multi-lds-r1-qsa-qkv-m1",
        "multi-lds-r2-gdn-in-m1",
        "multi-lds-r2-qkvg-fp16-fp32bias",
        "multi-lds-r1-dual-m4",
        "multi-lds-r1-qsa-qkv-m6",
        "multi-lds-r1-dual-m8",
        "multi-lds-n39936-bpr26-m1",
        "multi-lds-n39936-bpr26-m4",
        "multi-lds-tiled-bpr78-m1",
    ],
)
def test_rdna4_multiwarp_prepared_gemv_offline_compile_zero_spills_and_fences(
    arch: str,
    rows: int,
    out_features: int,
    in_features: int,
    dtype: torch.dtype,
    bias_dtype: torch.dtype | None,
    num_projs: int,
    expected_key: str,
) -> None:
    target = hip_target(arch)
    kernels = _compile_and_assert_zero_spills(
        target,
        rows=rows,
        out_features=out_features,
        input_features=in_features,
        block_size=256,
        input_dtype=dtype,
        bias_dtype=bias_dtype,
        num_sms=16 if arch == "gfx1200" else 32,
        num_projs=num_projs,
    )
    assert expected_key in kernels
    amdgcn = kernels[expected_key].asm["amdgcn"]
    assert "v_dot4_i32_i8" in amdgcn
    assert_lds_only_fences(amdgcn, context=f"{arch} {expected_key}")
    # Guard against compiler-inserted redundant LDS barriers (1 for whole-LDS/Split-K, 3 for tiled).
    assert len(re.findall(r"\bs_barrier_signal\b", amdgcn)) <= 3, (
        f"redundant s_barrier_signal in {arch} {expected_key} ({rows}x{out_features}x{in_features})"
    )


def test_rdna4_multiwarp_prepared_gemv_policy_exclusions() -> None:
    target = hip_target()
    for rows, out_f, in_f, bs, num_projs in (
        (9, 2048, 4096, 256, 1),
        (1, 2048, 4096, 128, 1),
        (1, 2048, 256, 256, 1),
        (1, 2048, 512, 256, 1),
        (8, 4640, 6656, 256, 1),
        (8, 6656, 19968, 256, 2),
    ):
        kernels = _capture_compile_asts(
            target,
            rows=rows,
            out_features=out_f,
            input_features=in_f,
            block_size=bs,
            input_dtype=torch.bfloat16,
            num_sms=32,
            num_projs=num_projs,
        )
        assert "gemv_multiwarp" not in kernels, (rows, out_f, in_f, bs, num_projs)
        assert "gemv_multi_lds" not in kernels, (rows, out_f, in_f, bs, num_projs)

    # Large N > 16384, arbitrary bpr >= 3, and deep-K M <= 6 now plan multi-warp LDS cleanly.
    for rows, out_f, in_f, num_projs, expected_key in (
        (1, 248320, 2048, 1, "gemv_multiwarp"),
        (1, 202752, 6656, 1, "gemv_multiwarp"),
        (1, 2048, 768, 1, "gemv_multiwarp"),
        (4, 39936, 6656, 1, "gemv_multiwarp"),
        (1, 6656, 19968, 1, "gemv_multiwarp"),
        (6, 6656, 19968, 1, "gemv_multiwarp"),
        (1, 39936, 6656, 2, "gemv_multi_lds"),
        (4, 13312, 19968, 2, "gemv_multi_lds"),
    ):
        kernels = _capture_compile_asts(
            target,
            rows=rows,
            out_features=out_f,
            input_features=in_f,
            block_size=256,
            input_dtype=torch.bfloat16,
            num_sms=32,
            num_projs=num_projs,
        )
        assert expected_key in kernels, (rows, out_f, in_f, num_projs)

    # Multi-warp N/SM rule tiers scale with WGP count across RDNA4 SKUs.
    for arch, num_wgps, out_f, in_f, expected_name in (
        ("gfx1200", 16, 512, 4096, "trellis_int8_dot4_lds_gemv_amd_kernel"),
        ("gfx1200", 16, 256, 4096, "trellis_int8_dot4_splitk_gemv_amd_kernel"),
        ("gfx1200", 14, 256, 4096, "trellis_int8_dot4_lds_gemv_amd_kernel"),
        ("gfx1201", 32, 512, 4096, "trellis_int8_dot4_splitk_gemv_amd_kernel"),
        ("gfx1201", 32, 2048, 2048, "trellis_int8_dot4_lds_gemv_amd_kernel"),
    ):
        ks = _capture_compile_asts(
            hip_target(arch),
            rows=1,
            out_features=out_f,
            input_features=in_f,
            block_size=256,
            input_dtype=torch.bfloat16,
            num_sms=num_wgps,
        )
        assert ks["gemv_multiwarp"].fn.__name__ == expected_name
    # Verify gfx1201 declarative N/SM boundary shifts with WGP count on M=1 K=2048 (n_per_sm=16).
    for num_wgps, expected_name in (
        (32, "trellis_int8_dot4_splitk_gemv_amd_kernel"),
        (28, "trellis_int8_dot4_lds_gemv_amd_kernel"),
    ):
        ks = _capture_compile_asts(
            hip_target(),
            rows=1,
            out_features=512,
            input_features=2048,
            block_size=256,
            input_dtype=torch.bfloat16,
            num_sms=num_wgps,
        )
        assert ks["gemv_multiwarp"].fn.__name__ == expected_name

    # Tiled LDS shares one compiled specialization across arbitrary K (zero rem_b / bscale_mode).
    tiled_sigs = {
        (
            ks["gemv_multiwarp"].fn.__name__,
            tuple(sorted(ks["gemv_multiwarp"].constants.items())),
        )
        for out_f, in_f in ((6656, 13056), (6656, 16384), (6657, 19968))
        for ks in (
            _capture_compile_asts(
                target,
                rows=1,
                out_features=out_f,
                input_features=in_f,
                block_size=256,
                input_dtype=torch.bfloat16,
                num_sms=32,
            ),
        )
    }
    assert len(tiled_sigs) == 1, tiled_sigs

    # Universal u8-coalesced bscale loading eliminates bscale_ptr_align fallbacks on Split-K & LDS.
    gfx1201 = AcceleratorTarget("hip", "gfx1201")
    for out_f, in_f in ((256, 8192), (2048, 6656)):
        plan = amd_backend.BACKEND.plan_prepared(
            LinearPlanInputs(
                target=gfx1201,
                rows=1,
                out_features=out_f,
                in_features=in_f,
                block_size=256,
                num_sms=32,
                bscale_ptr_align=1,
            )
        )
        assert plan.kernel is not None
        assert plan.kernel.name == "gemv_multiwarp"


@pytest.mark.parametrize("target", _PRIMARY_ISA_TARGETS)
@pytest.mark.parametrize(
    ("rows", "out_features", "input_features", "block_size", "num_projs"),
    [
        (1, 4096, 4096, 256, 1),
        (1, 512, 4096, 256, 1),
        (4, 4096, 2688, 128, 1),
        (1, 64, 65536, 256, 1),
        (4, 6656, 19968, 256, 1),
        (32, 4096, 2048, 256, 1),
        (16, 128, 256, 32, 1),
        (4, 2048, 2048, 256, 3),
    ],
    ids=[
        "m1-bs256-uniform",
        "m1-narrow-bs256-uniform",
        "m4-bs128-uniform",
        "m1-splitk-uniform",
        "m4-tiled-bpr78-uniform",
        "m32-gemm-uniform",
        "m16-bs32-decode-uniform",
        "m4-multi3-uniform",
    ],
)
def test_trellis_uniform_linear_compiles_without_spills(
    target: GPUTarget,
    rows: int,
    out_features: int,
    input_features: int,
    block_size: int,
    num_projs: int,
) -> None:
    """Verify native ``row_offsets=None`` single- and multi-proj kernels compile spill-free."""
    kernels = _compile_and_assert_zero_spills(
        target,
        rows=rows,
        out_features=out_features,
        input_features=input_features,
        block_size=block_size,
        input_dtype=torch.bfloat16,
        bias_dtype=torch.bfloat16,
        num_sms=32 if target.backend == "hip" else 64,
        num_projs=num_projs,
        has_row_offsets=False,
    )
    assert kernels


@pytest.mark.gpu
@pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.version.hip is None),
    reason="requires NVIDIA CUDA GPU",
)
def test_gpu_nvidia_gemv_guards_8gib_word_offset_wrap() -> None:
    """Verify NVIDIA GEMV rejects rows reaching >=8 GiB instead of wrapping int32 word offsets."""
    from piper_kernels.ops._linear.convrot.trellis._nvidia.kernels import (  # noqa: PLC0415
        trellis_dp4a_w8a8_gemv_nvidia_kernel,
    )

    gen = torch.Generator(device="cpu").manual_seed(77101)
    bpr = 16
    bs = torch.randint(0, 256, (1024,), dtype=torch.uint8, generator=gen).cuda()
    b_scale = torch.full((4, bpr), 32, dtype=torch.uint8, device="cuda")
    r_scale = torch.ones(4, dtype=torch.float32, device="cuda")
    x_q = torch.randint(-64, 64, (1, bpr * 256), dtype=torch.int8, generator=gen).cuda()
    x_sc = torch.ones(1, dtype=torch.float32, device="cuda")
    # Row 0 sits at 0..1024 B (valid); rows 2..3 reach 2**33 B and 2**33+1024 B (>= 2**31 words)
    # inside a >8 GiB arena and must be safely masked to 0 rather than wrapping int32 negative.
    roff = torch.tensor(
        [0, 64, (1 << 29) - 64, 1 << 29, (1 << 29) + 64], dtype=torch.int32, device="cuda"
    )
    out = torch.full((1, 4), 123.0, dtype=torch.bfloat16, device="cuda")
    trellis_dp4a_w8a8_gemv_nvidia_kernel[(1,)](
        x_q.view(-1).view(torch.uint32),
        x_sc,
        bs,
        b_scale,
        r_scale,
        roff,
        out,
        out,
        None,
        None,
        1,
        4,
        bpr,
        (1 << 33) + 2048,
        1,
        0,
        block_m=1,
        block_k=128,
        block_size=256,
        rows_per_warp=1,
        num_warps_cfg=4,
        has_bias=False,
        is_splitk=False,
        warps_k=1,
        has_row_offsets=True,
        num_warps=4,
    )
    torch.cuda.synchronize()
    # Row 0 decodes valid data; rows 1 (width > 192), 2 (end == 2**33), and 3 (start == 2**33)
    # must produce exact 0 without out-of-bounds memory faults.
    assert out[0, 1:].tolist() == [0.0, 0.0, 0.0]
