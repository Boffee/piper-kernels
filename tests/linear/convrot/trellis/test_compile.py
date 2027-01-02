"""Offline multi-target Triton/Gluon compile, spill, and policy tests for ConvRot Trellis linear."""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable
from dataclasses import replace
from typing import Any, cast

import pytest
import torch
import triton
from _accelerators import rocm_fences_only_lds
from _compile_resources import (
    REQUIRES_LINUX_HIP,
    SkippedKernel,
    assert_amdgcn_clean,
    assert_lds_only_fences,
    compile_and_assert_zero_spills,
    cuda_target,
    hip_target,
    only_compile_fns,
)
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning import (
    DispatchThreshold,
    TraitTable,
    WarpTileConfig,
    WaveSchedule,
    WaveTile,
)
from piper_kernels.ops._linear.convrot.trellis._amd import backend as amd_backend
from piper_kernels.ops._linear.convrot.trellis._amd import tuning as amd_tuning
from piper_kernels.ops._linear.convrot.trellis._compile import compile_trellis_kernels
from piper_kernels.ops._linear.convrot.trellis._nvidia import backend as nvidia_backend
from piper_kernels.ops._linear.convrot.trellis._nvidia import tuning as nvidia_tuning
from piper_kernels.ops._linear.convrot.trellis.contracts import LinearPlanInputs

from ._helpers import plan_nvidia_gemv

_BF16, _FP16, _FP32 = torch.bfloat16, torch.float16, torch.float32
_LDS_SIZE_RE = re.compile(r"\.group_segment_fixed_size:\s*(\d+)")
_BARRIER_SIGNAL_RE = re.compile(r"\bs_barrier_signal\b")


def _target(arch: int | str) -> GPUTarget:
    return cuda_target(arch) if isinstance(arch, int) else hip_target(arch)


def _target_param(arch: int | str, *values: object, cid: str) -> object:
    target = _target(arch)
    marks = REQUIRES_LINUX_HIP if target.backend == "hip" else ()
    return pytest.param(target, *values, marks=marks, id=f"{target.backend}-{target.arch}-{cid}")


def _id_params(cases: Iterable[tuple[Any, ...]]) -> list[object]:
    return [pytest.param(*case[1:], id=case[0]) for case in cases]


def _ast_const(src: ASTSource, name: str) -> object:
    return src.constants[(src.fn.arg_names.index(name),)]


def _capture_compile_asts(
    target: GPUTarget,
    *,
    rows: int,
    out_features: int,
    input_features: int,
    block_size: int,
    input_dtype: torch.dtype = _BF16,
    bias_dtype: torch.dtype | None = None,
    num_sms: int = 32,
    num_projs: int = 1,
) -> dict[str, ASTSource]:
    """Capture offline Triton/Gluon ASTSources produced by ``compile_trellis_kernels``."""

    def _capture_src(
        src: ASTSource, _target: GPUTarget, _options: dict[str, object]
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


def _compile_zero_spills(  # noqa: PLR0913 - mirrors compile_trellis_kernels
    target: GPUTarget,
    *,
    rows: int,
    out_features: int,
    input_features: int,
    block_size: int,
    input_dtype: torch.dtype = _BF16,
    bias_dtype: torch.dtype | None = None,
    num_sms: int = 64,
    num_projs: int = 1,
    has_row_offsets: bool = True,
    only_fns: Collection[str] | None = None,
) -> dict[str, triton.compiler.CompiledKernel]:
    compile_fn = (
        compile_and_assert_zero_spills
        if only_fns is None
        else only_compile_fns(only_fns, compile_and_assert_zero_spills)
    )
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
        compile_fn=compile_fn,
    )
    assert kernels
    assert any(not isinstance(k, SkippedKernel) for k in kernels.values()), (
        f"only_fns={only_fns!r} matched no kernels in {sorted(kernels)}"
    )
    if (
        target.backend == "hip"
        and "decode" in kernels
        and not isinstance(kernels["decode"], SkippedKernel)
    ):
        amdgcn = kernels["decode"].asm["amdgcn"]
        assert ("v_dot4_i32_i8" in amdgcn) == (target.arch in ("gfx1200", "gfx1201"))
        assert "v_mul_u32_u24" in amdgcn
    return kernels


def _assert_instrs(
    asm: str, *, required: Collection[str] = (), forbidden: Collection[str] = ()
) -> None:
    for instr in required:
        assert instr in asm, f"missing {instr}"
    for instr in forbidden:
        assert instr not in asm, f"unexpected {instr}"


def _assert_zero_lds(amdgcn: str) -> None:
    lds = _LDS_SIZE_RE.search(amdgcn)
    assert lds is not None
    assert int(lds.group(1)) == 0


def test_rdna4_trellis_policy_contract() -> None:
    for arch in ("gfx1200", "gfx1201"):
        target = hip_target(arch)
        for bs in (64, 128, 256):
            for out_f in (128, 1024, 2048, 4096, 14336):
                for in_f in (512, 1024, 2048, 4096):
                    for rows in range(1, 17):
                        ks = _capture_compile_asts(
                            target,
                            rows=rows,
                            out_features=out_f,
                            input_features=in_f,
                            block_size=bs,
                        )
                        assert ("gemv" in ks) ^ ("gemm" in ks), (
                            f"{arch} bs={bs} {out_f}x{in_f} M={rows}: keys={sorted(ks)}"
                        )

    gfx1201 = hip_target()
    tbl = amd_tuning.ARCH_TUNINGS["gfx1201"]
    gemv_lim = tbl.gemv_max_rows.limit
    # All block sizes route through GEMV up to gemv_max_rows and switch to WMMA above it.
    for out_f, in_f, bs in (
        (4096, 4096, 256),
        (14336, 4096, 256),
        (5120, 2048, 256),
        (151936, 2048, 256),
        (4096, 14336, 128),
        (4096, 4096, 64),
    ):
        assert "gemv" in _capture_compile_asts(
            gfx1201, rows=gemv_lim, out_features=out_f, input_features=in_f, block_size=bs
        )
        assert "gemm" in _capture_compile_asts(
            gfx1201, rows=gemv_lim + 1, out_features=out_f, input_features=in_f, block_size=bs
        )

    # Shallow-K wide-N bs=256: fast_bpr2 at M=1, regular wave GEMV at M=4.
    for rows, expect_fast_bpr2 in ((1, True), (4, False)):
        ks = _capture_compile_asts(
            gfx1201, rows=rows, out_features=2048, input_features=512, block_size=256
        )
        assert "gemv" in ks
        assert _ast_const(ks["gemv"], "fast_bpr2") is expect_fast_bpr2

    # Validate AMD V2 tuning invariants reject invalid WMMA/LDS/GEMV tiles or missing traits.
    base_tile = tbl.gemm.tiles[0].config
    bad_gemm_tiles = (
        replace(base_tile, block_m=48),
        replace(base_tile, block_n=48),
        replace(base_tile, block_m=64, block_n=64, warps_m=2, warps_n=8),
        replace(base_tile, block_m=16, block_n=64, warps_m=2, warps_n=2),
        replace(base_tile, block_m=16, block_n=32, warps_m=1, warps_n=4),
        replace(base_tile, block_m=16, block_n=64, warps_m=1, warps_n=8),
        replace(base_tile, block_m=32, block_n=32, warps_m=2, warps_n=4),
        replace(base_tile, block_m=64, block_n=32, warps_m=4, warps_n=4),
        replace(base_tile, num_stages=3),
        replace(
            base_tile, block_m=512, block_n=128, block_k=64, warps_m=8, warps_n=4, num_stages=2
        ),
        replace(
            base_tile, block_m=256, block_n=64, block_k=128, warps_m=4, warps_n=2, num_stages=2
        ),
    )
    bad_gemv_lds_tiles = (
        WarpTileConfig(block_m=8, block_n=64, block_k=256, warps_m=1, warps_n=8),
        WarpTileConfig(block_m=8, block_n=12, block_k=256, warps_m=1, warps_n=8),
        WarpTileConfig(block_m=8, block_n=16, block_k=256, warps_m=1, warps_n=8, num_stages=2),
    )
    bad_wave_cfg = WarpTileConfig(
        block_m=8, block_n=1, block_k=64, warps_m=1, warps_n=1, num_stages=8
    )
    bad_gemv_entries = {**tbl.gemv.entries, (256,): bad_wave_cfg}
    missing_gemv_entries = {k: v for k, v in tbl.gemv.entries.items() if k != (64,)}
    invalid_tables = [
        ("non-empty", replace(tbl, gemm=WaveSchedule(tiles=()))),
        (
            "duplicate WaveSchedule tile shape",
            replace(
                tbl,
                gemm=WaveSchedule(
                    tiles=(tbl.gemm.tiles[0],) * 2,
                    k_ref=tbl.gemm.k_ref,
                    split_fixed=tbl.gemm.split_fixed,
                ),
            ),
        ),
        ("wave_cost", replace(tbl, gemm=WaveSchedule(tiles=(WaveTile(base_tile, wave_cost=0.0),)))),
        (
            "missing",
            replace(tbl, gemv=TraitTable(traits=tbl.gemv.traits, entries=missing_gemv_entries)),
        ),
        (
            "num_stages",
            replace(tbl, gemv=TraitTable(traits=tbl.gemv.traits, entries=bad_gemv_entries)),
        ),
        ("gemm_max_rows", replace(tbl, gemm_max_rows=DispatchThreshold(limit=gemv_lim))),
        *(
            ("invalid|AMD GEMM", replace(tbl, gemm=WaveSchedule(tiles=(WaveTile(bad),))))
            for bad in bad_gemm_tiles
        ),
        *(
            ("invalid|AMD LDS GEMV|block_n|num_stages", replace(tbl, gemv_lds=bad))
            for bad in bad_gemv_lds_tiles
        ),
    ]
    for pattern, bad_tbl in invalid_tables:
        with pytest.raises(ValueError, match=pattern):
            amd_tuning.validate_tuning(bad_tbl, arch="gfx1201")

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
    assert amd_plan is not None
    assert amd_plan.name == "gemv"
    amd_cfg: Any = amd_plan.config
    assert type(amd_cfg).__name__ == "AmdGemvLaunch"
    assert amd_cfg.grid_n == 2080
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
    assert pinned_amd is not None
    assert type(pinned_amd.config).__name__ == "AmdGemvLdsLaunch"


# ---------------------------------------------------------------------------
# Offline multi-target compile and register-spill checks
# ---------------------------------------------------------------------------

_PRIMARY_W8A8_CASES = (
    ("m1-bs256", 1, 4096, 4096, 256, _BF16, None, 64, None),
    ("m4-bs128", 4, 4096, 2688, 128, _BF16, _BF16, 64, None),
    ("m8-fp16-bias", 8, 4096, 4096, 256, _FP16, _FP16, 64, None),
    ("m1-splitk-nobias", 1, 64, 65536, 256, _BF16, None, 64, None),
)


@pytest.mark.parametrize(
    (
        "target",
        "rows",
        "out_features",
        "input_features",
        "block_size",
        "input_dtype",
        "bias_dtype",
        "num_sms",
        "expected_key",
    ),
    [
        *(
            _target_param(arch, *case[1:], cid=case[0])
            for arch in (120, "gfx1201")
            for case in _PRIMARY_W8A8_CASES
        ),
        _target_param(80, *_PRIMARY_W8A8_CASES[0][1:], cid=_PRIMARY_W8A8_CASES[0][0]),
        _target_param(80, *_PRIMARY_W8A8_CASES[2][1:], cid=_PRIMARY_W8A8_CASES[2][0]),
        *(
            _target_param(arch, 8, 64, 65536, 128, _BF16, _BF16, 64, None, cid="secondary")
            for arch in (86, 89, 121, "gfx1200")
        ),
        _target_param(89, 17, 64, 256, 256, _BF16, _BF16, 58, "gemm", cid="sm89-gemm"),
    ],
)
def test_trellis_w8a8_compiles_without_spills(
    target: GPUTarget,
    rows: int,
    out_features: int,
    input_features: int,
    block_size: int,
    input_dtype: torch.dtype,
    bias_dtype: torch.dtype | None,
    num_sms: int,
    expected_key: str | None,
) -> None:
    kernels = _compile_zero_spills(
        target,
        rows=rows,
        out_features=out_features,
        input_features=input_features,
        block_size=block_size,
        input_dtype=input_dtype,
        bias_dtype=bias_dtype,
        num_sms=num_sms,
    )
    if expected_key is not None:
        assert expected_key in kernels


_MULTI_GEMV_CASES = (
    ("m1-bs128-p4-nobias", 1, 4096, 128, 4, None),
    ("m4-bs128-p3-bias", 4, 4096, 128, 3, _BF16),
    ("m8-bs256-p2-fp32bias", 8, 4096, 256, 2, _FP32),
)


@pytest.mark.parametrize(
    ("target", "rows", "out_features", "block_size", "num_projs", "bias_dtype"),
    [
        *(_target_param(120, *case[1:], cid=case[0]) for case in _MULTI_GEMV_CASES),
        *(_target_param("gfx1201", *case[1:], cid=case[0]) for case in _MULTI_GEMV_CASES[:2]),
        _target_param("gfx1201", 6, 4096, 256, 2, _FP32, cid="m6-bs256-p2-fp32bias"),
        _target_param(80, *_MULTI_GEMV_CASES[0][1:], cid=_MULTI_GEMV_CASES[0][0]),
        _target_param(80, *_MULTI_GEMV_CASES[2][1:], cid=_MULTI_GEMV_CASES[2][0]),
        *(
            _target_param(arch, *_MULTI_GEMV_CASES[1][1:], cid=_MULTI_GEMV_CASES[1][0])
            for arch in (86, 89, 121, "gfx1200")
        ),
    ],
)
def test_trellis_multi_gemv_compiles_without_spills(
    target: GPUTarget,
    rows: int,
    out_features: int,
    block_size: int,
    num_projs: int,
    bias_dtype: torch.dtype | None,
) -> None:
    kernels = _compile_zero_spills(
        target,
        rows=rows,
        out_features=out_features,
        input_features=2048,
        block_size=block_size,
        bias_dtype=bias_dtype,
        num_sms=64,
        num_projs=num_projs,
        only_fns={
            "trellis_dp4a_w8a8_multi_gemv_nvidia_kernel",
            "trellis_int8_dot4_multi_gemv_amd_kernel",
        },
    )
    assert "gemv_multi" in kernels
    if target.backend == "cuda":
        assert ("griddepcontrol.wait" in kernels["gemv_multi"].asm["ptx"]) is (
            int(target.arch) >= 100
        )


_MULTI_GEMM_CASES = (
    ("sm120-m9-qkv-sk-var", 120, 9, 5120, 2048, 256, 3, _BF16, _BF16, True, True),
    ("sm120-m16-gdn-unsplit-unif", 120, 16, 8192, 2048, 256, 2, _BF16, None, False, False),
    ("sm120-m32-p4-bs128-sk-fp32b", 120, 32, 2048, 4096, 128, 4, _FP16, _FP32, True, True),
    ("sm120-m32-p4-bs256-sk-mr128", 120, 32, 2048, 4096, 256, 4, _BF16, _FP32, True, True),
    ("sm120-m64-bs64-sk", 120, 64, 1024, 2048, 64, 2, _BF16, _BF16, True, True),
    ("sm120-m128-bs128-sk", 120, 128, 4096, 4096, 128, 2, _BF16, _FP32, True, True),
    ("sm120-m128-bs256-sk-mr128", 120, 128, 4096, 4096, 256, 4, _BF16, _FP32, True, True),
    ("sm120-m256-bs256-unsplit", 120, 256, 16384, 4096, 256, 4, _BF16, _BF16, False, True),
    ("sm80-m16-qkv-sk-canary", 80, 16, 5120, 2048, 256, 3, _BF16, _BF16, True, True),
    ("sm80-m256-p4-unsplit-canary", 80, 256, 16384, 4096, 256, 4, _BF16, _FP32, False, True),
    ("sm86-m32-p2-sk-canary", 86, 32, 2048, 4096, 256, 2, _BF16, None, True, True),
    ("sm89-m64-p3-bs128-canary", 89, 64, 4096, 4096, 128, 3, _FP16, _FP16, True, False),
    ("sm89-m64-p4-bs256-sk-unif-canary", 89, 64, 2048, 4096, 256, 4, _BF16, _FP32, True, False),
    ("sm89-m64-p4-bs64-sk-var-canary", 89, 64, 2048, 4096, 64, 4, _BF16, _FP32, True, True),
    ("sm121-m16-qkv-sk-canary", 121, 16, 5120, 2048, 256, 3, _BF16, _BF16, True, True),
    ("gfx1201-m9-qkv-unsplit-var", "gfx1201", 9, 5120, 2048, 256, 3, _BF16, _BF16, False, True),
    ("gfx1201-m16-p4-bs128-sk-unif", "gfx1201", 16, 2048, 8192, 128, 4, _FP16, _FP32, True, False),
    ("gfx1201-m32-bs64-sk", "gfx1201", 32, 1024, 2048, 64, 2, _BF16, None, True, True),
    ("gfx1201-m256-p2-sk", "gfx1201", 256, 512, 4096, 256, 2, _BF16, _FP32, True, True),
    ("gfx1201-m512-p2-unsplit", "gfx1201", 512, 8192, 4096, 256, 2, _BF16, _BF16, False, True),
    ("gfx1200-m16-p4-sk-canary", "gfx1200", 16, 2048, 8192, 256, 4, _BF16, _BF16, True, True),
)


@pytest.mark.parametrize(
    (
        "target",
        "rows",
        "out_features",
        "input_features",
        "block_size",
        "num_projs",
        "input_dtype",
        "bias_dtype",
        "expect_splitk",
        "has_row_offsets",
    ),
    [_target_param(*case[1:], cid=case[0]) for case in _MULTI_GEMM_CASES],
)
def test_trellis_multi_gemm_compiles_without_spills(
    target: GPUTarget,
    rows: int,
    out_features: int,
    input_features: int,
    block_size: int,
    num_projs: int,
    input_dtype: torch.dtype,
    bias_dtype: torch.dtype | None,
    expect_splitk: bool,
    has_row_offsets: bool,
) -> None:
    """Verify fused NVIDIA and RDNA4 multi-projection Trellis GEMM compiles zero-spill."""
    kernels = _compile_zero_spills(
        target,
        rows=rows,
        out_features=out_features,
        input_features=input_features,
        block_size=block_size,
        input_dtype=input_dtype,
        bias_dtype=bias_dtype,
        num_sms=170 if target.backend == "cuda" else 32,
        num_projs=num_projs,
        has_row_offsets=has_row_offsets,
        only_fns={
            "trellis_w8a8_multi_gemm_nvidia_kernel",
            "trellis_w8a8_multi_gemm_amd_kernel",
        },
    )
    assert "gemm_multi" in kernels
    if target.backend == "cuda":
        ptx = kernels["gemm_multi"].asm["ptx"]
        assert ("atom.global.gpu.acq_rel.add" in ptx) is expect_splitk
        assert ("atom.global.gpu.relaxed.exch" in ptx) is expect_splitk
        _assert_instrs(
            ptx,
            required=("mma.sync.aligned", "shfl.sync.idx.b32", "dp4a.s32.s32", "cp.async"),
            forbidden=("dp4a.s32.u32",),
        )
    else:
        amdgcn = assert_amdgcn_clean(
            kernels["gemm_multi"],
            max_sgpr_spills=0,
            check_lds_only_fences=not expect_splitk,
            context=f"{target.arch} gemm_multi",
        )
        if expect_splitk and rocm_fences_only_lds():
            assert amdgcn.count("global_inv") == 1
        assert ("global_atomic_add_u32" in amdgcn) is expect_splitk
        _assert_instrs(
            amdgcn,
            required=("v_wmma_i32_16x16x16_iu8", "v_dot4_i32_i8"),
            forbidden=("v_dot4_u32_u8",),
        )


@pytest.mark.parametrize(
    ("rows", "out_features", "input_features", "block_size", "expected_key"),
    _id_params(
        (
            ("m1-14336x4096-u2", 1, 14336, 4096, 256, "gemv"),
            ("m1-512x4096-no-splitk", 1, 512, 4096, 256, "gemv"),
            ("m1-1024x4096-w8a8-splitk", 1, 1024, 4096, 256, "gemv"),
            ("m2-4096x4096-u2-splitk", 2, 4096, 4096, 256, "gemv"),
            ("m1-4096x4096-splitk", 1, 4096, 4096, 256, "gemv"),
            ("m4-2688-bs128", 4, 4096, 2688, 128, "gemv"),
            ("m8-4096x14336-splitk", 8, 4096, 14336, 256, "gemv"),
            ("m8-64x65536-splitk", 8, 64, 65536, 256, "gemv"),
            ("m1-bs128-splitk", 1, 4096, 4096, 128, "gemv"),
            ("m4-bs64", 4, 1024, 512, 64, "gemv"),
            ("m17-gluon-w8a8", 17, 64, 256, 128, "gemm"),
            ("m1-odd-n", 1, 77, 512, 256, "gemv"),
            ("m1-bs16-decode", 1, 256, 256, 16, "decode"),
            ("m1-bs32-decode", 1, 64, 512, 32, "decode"),
        )
    ),
)
def test_trellis_sm120_regimes_compile_without_spills(
    rows: int, out_features: int, input_features: int, block_size: int, expected_key: str
) -> None:
    kernels = _compile_zero_spills(
        cuda_target(120),
        rows=rows,
        out_features=out_features,
        input_features=input_features,
        block_size=block_size,
        bias_dtype=_BF16,
        num_sms=170,
    )
    assert expected_key in kernels
    _assert_instrs(
        kernels[expected_key].asm["ptx"], required=("dp4a.s32.s32",), forbidden=("dp4a.s32.u32",)
    )


@REQUIRES_LINUX_HIP
@pytest.mark.parametrize(
    ("rows", "out_features", "input_features", "block_size", "expected_key"),
    _id_params(
        (
            ("m1-14336x4096", 1, 14336, 4096, 256, "gemv"),
            ("m2-4096x4096-bn2", 2, 4096, 4096, 256, "gemv"),
            ("m4-2688-bs128", 4, 4096, 2688, 128, "gemv"),
            ("m6-4096x4096-bs256", 6, 4096, 4096, 256, "gemv"),
            ("m7-4096x4096-bs256", 7, 4096, 4096, 256, "gemv"),
            ("m6-14336x4096-bs256", 6, 14336, 4096, 256, "gemv"),
            ("m6-4096x14336-bn2", 6, 4096, 14336, 256, "gemv"),
            ("m6-64x65536-bs128-splitk", 6, 64, 65536, 128, "gemv"),
            ("m4-odd-n-bs32", 4, 77, 512, 32, "gemv"),
            ("m16-odd-n-bs32-decode", 16, 77, 128, 32, "decode"),
        )
    ),
)
def test_trellis_rdna4_regimes_compile_without_spills(
    rows: int, out_features: int, input_features: int, block_size: int, expected_key: str
) -> None:
    kernels = _compile_zero_spills(
        hip_target(),
        rows=rows,
        out_features=out_features,
        input_features=input_features,
        block_size=block_size,
        bias_dtype=_BF16,
        num_sms=32,
        only_fns={"trellis_int8_dot4_gemv_amd_kernel", "trellis_decode_int8_kernel"},
    )
    assert expected_key in kernels
    amdgcn = kernels[expected_key].asm["amdgcn"]
    _assert_instrs(
        amdgcn, required=("v_dot4_i32_i8", "v_mul_u32_u24"), forbidden=("v_dot4_u32_u8",)
    )
    _assert_zero_lds(amdgcn)


_RDNA4_GLUON_BASE_CASES = (
    ("gfx1201-m8-bs256-bf16-nobias", "gfx1201", 8, 256, _BF16, None),
    ("gfx1201-m8-bs128-bf16", "gfx1201", 8, 128, _BF16, _BF16),
    ("gfx1201-m9-bs64-bf16-nobias", "gfx1201", 9, 64, _BF16, None),
    ("gfx1201-m16-bs128-fp16", "gfx1201", 16, 128, _FP16, _FP16),
    ("gfx1201-m16-bs256-bf16-nobias", "gfx1201", 16, 256, _BF16, None),
    ("gfx1201-m24-bs64-fp32", "gfx1201", 24, 64, _FP32, _FP32),
    ("gfx1201-m32-bs256-bf16-fp32bias", "gfx1201", 32, 256, _BF16, _FP32),
    ("gfx1201-m32-bs256-fp16", "gfx1201", 32, 256, _FP16, _FP16),
    ("gfx1201-m48-bs256-fp16-nobias", "gfx1201", 48, 256, _FP16, None),
    ("gfx1201-m64-bs128-bf16", "gfx1201", 64, 128, _BF16, _BF16),
    ("gfx1201-m128-bs256-bf16", "gfx1201", 128, 256, _BF16, _BF16),
    ("gfx1201-m256-bs64-bf16", "gfx1201", 256, 64, _BF16, _BF16),
    ("gfx1201-m256-bs128-fp16-nobias", "gfx1201", 256, 128, _FP16, None),
    ("gfx1201-m256-bs256-bf16-nobias", "gfx1201", 256, 256, _BF16, None),
    ("gfx1201-m384-bs256-bf16", "gfx1201", 384, 256, _BF16, _BF16),
    ("gfx1201-m384-bs64-fp16-nobias", "gfx1201", 384, 64, _FP16, None),
    ("gfx1201-m512-bs128-bf16", "gfx1201", 512, 128, _BF16, _BF16),
    ("gfx1201-m512-bs256-bf16", "gfx1201", 512, 256, _BF16, _BF16),
    ("gfx1201-m512-bs64-fp16-nobias", "gfx1201", 512, 64, _FP16, None),
    ("gfx1201-m768-bs256-bf16", "gfx1201", 768, 256, _BF16, _BF16),
    ("gfx1201-m1024-bs256-bf16", "gfx1201", 1024, 256, _BF16, _BF16),
    ("gfx1200-m64-bs128-canary", "gfx1200", 64, 128, _BF16, _BF16),
)

_RDNA4_GLUON_SPLITK_HIGHCTA_CASES = (
    ("gfx1201-m8-k4096-splitk-bs256-bf16", "gfx1201", 8, 1024, 4096, 256, _BF16, _BF16, True),
    ("gfx1201-m8-shallow-k-bs256-bf16", "gfx1201", 8, 2048, 512, 256, _BF16, _BF16, False),
    ("gfx1201-m9-shallow-k-bs256-bf16", "gfx1201", 9, 2048, 512, 256, _BF16, _BF16, False),
    ("gfx1201-m9-k4096-splitk-bs128-bf16", "gfx1201", 9, 1024, 4096, 128, _BF16, _BF16, True),
    ("gfx1201-m9-wide-n-bs128-bf16", "gfx1201", 9, 16384, 4096, 128, _BF16, _BF16, False),
    ("gfx1201-m16-splitk-bk256-bf16", "gfx1201", 16, 2048, 14336, 256, _BF16, _BF16, True),
    ("gfx1201-m16-splitk-bk256-fp16-nobias", "gfx1201", 16, 2048, 14336, 256, _FP16, None, True),
    ("gfx1201-m32-splitk-bk128-bf16", "gfx1201", 32, 2048, 14336, 128, _BF16, _BF16, True),
    ("gfx1201-m32-splitk-bk256-fp32", "gfx1201", 32, 2048, 14336, 256, _FP32, _FP32, True),
    ("gfx1201-m48-narrow-splitk-bs256-bf16", "gfx1201", 48, 256, 4096, 256, _BF16, _BF16, True),
    ("gfx1201-m64-outproj-bs256-bf16", "gfx1201", 64, 2048, 4096, 256, _BF16, _BF16, False),
    ("gfx1201-m128-outproj-bs256-bf16", "gfx1201", 128, 2048, 4096, 256, _BF16, _BF16, False),
    ("gfx1201-m256-narrow-bs256-bf16", "gfx1201", 256, 512, 4096, 256, _BF16, _BF16, True),
    ("gfx1201-m256-highcta-bf16", "gfx1201", 256, 8192, 4096, 256, _BF16, _BF16, False),
    ("gfx1201-m384-highcta-bf16", "gfx1201", 384, 4096, 4096, 256, _BF16, _BF16, False),
    ("gfx1201-m512-smalln-bf16", "gfx1201", 512, 2048, 4096, 256, _BF16, _BF16, False),
    ("gfx1201-m512-highcta-bf16", "gfx1201", 512, 8192, 4096, 256, _BF16, _BF16, False),
    ("gfx1201-m768-highcta-bf16", "gfx1201", 768, 4096, 4096, 256, _BF16, _BF16, False),
    ("gfx1201-m1024-highcta-bf16", "gfx1201", 1024, 4096, 4096, 256, _BF16, _BF16, False),
    ("gfx1200-m16-splitk-canary", "gfx1200", 16, 2048, 14336, 256, _BF16, _BF16, True),
)


@REQUIRES_LINUX_HIP
@pytest.mark.parametrize(
    (
        "arch",
        "rows",
        "out_features",
        "input_features",
        "block_size",
        "input_dtype",
        "bias_dtype",
        "expect_splitk",
    ),
    [
        *(
            pytest.param(arch, rows, 128, bs * 4, bs, in_dt, b_dt, None, id=cid)
            for cid, arch, rows, bs, in_dt, b_dt in _RDNA4_GLUON_BASE_CASES
        ),
        *_id_params(_RDNA4_GLUON_SPLITK_HIGHCTA_CASES),
    ],
)
def test_trellis_rdna4_gluon_w8a8_compiles_without_spills(
    arch: str,
    rows: int,
    out_features: int,
    input_features: int,
    block_size: int,
    input_dtype: torch.dtype,
    bias_dtype: torch.dtype | None,
    expect_splitk: bool | None,
) -> None:
    kernels = _compile_zero_spills(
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
    is_splitk = (
        ("global_atomic_add_u32" in kernels["gemm"].asm["amdgcn"])
        if expect_splitk is None
        else expect_splitk
    )
    if arch == "gfx1200" and expect_splitk is None:
        assert not is_splitk
    amdgcn = assert_amdgcn_clean(
        kernels["gemm"],
        max_sgpr_spills=0,
        check_lds_only_fences=not is_splitk,
        context=f"{arch} gemm",
    )
    if is_splitk and rocm_fences_only_lds():
        # LDS barriers stay LDS-only; only arrive_last_cta's GPU-scope acq_rel atomic emits 1.
        assert amdgcn.count("global_inv") == 1
    required = [
        "v_wmma_i32_16x16x16_iu8",
        "v_mul_u32_u24",
        "v_dot4_i32_i8",
        "v_alignbit_b32",
    ]
    if expect_splitk is None:
        required.append("v_perm_b32")
    else:
        assert "gemm_reduce" not in kernels
        for instr in ("global_atomic_add_u32", "global_atomic_swap_b32", "s_wait_storecnt 0x0"):
            assert (instr in amdgcn) is expect_splitk
    _assert_instrs(amdgcn, required=required, forbidden=("v_dot4_u32_u8", "v_rndne_f32"))


@pytest.mark.parametrize(
    ("target", "rows", "block_size", "excluded_key"),
    [
        _target_param("gfx1201", 4, 256, "gemm", cid="gemm-m4"),
        _target_param(
            "gfx1201",
            (amd_tuning.ARCH_TUNINGS["gfx1201"].gemm_max_rows.limit or 1280) + 1,
            256,
            "gemm",
            cid="gemm-over-max",
        ),
        _target_param("gfx1201", 16, 32, "gemm", cid="gemm-bs32"),
        _target_param(120, 8, 256, "gemm", cid="gemm-m8"),
        _target_param(120, 769, 256, "gemm", cid="gemm-over-max"),
        _target_param(120, 16, 32, "gemm", cid="gemm-bs32"),
        _target_param(120, 769, 64, "gemm", cid="gemm-over-max-bs64"),
        _target_param(120, 769, 128, "gemm", cid="gemm-over-max-bs128"),
        _target_param("gfx1201", 8, 256, "gemv", cid="gemv-m8"),
        _target_param(120, 2, 32, "gemv", cid="gemv-bs32"),
        _target_param(120, 9, 256, "gemv", cid="gemv-m9"),
    ],
)
def test_trellis_excludes_ineligible_configs(
    target: GPUTarget, rows: int, block_size: int, excluded_key: str
) -> None:
    kernels = _capture_compile_asts(
        target,
        rows=rows,
        out_features=128,
        input_features=block_size * 4,
        block_size=block_size,
        bias_dtype=_BF16,
        num_sms=170 if target.backend == "cuda" else 64,
    )
    assert excluded_key not in kernels
    assert f"{excluded_key}_reduce" not in kernels


_SM12X_GLUON_CASES = (
    ("sm120-m9-bs256-splitk", 120, 9, 4096, 4096, 256, _BF16, None, True),
    ("sm120-m16-bs64-splitk-fp16", 120, 16, 128, 2048, 64, _FP16, _FP16, True),
    ("sm120-m32-bs256-narrow-splitk", 120, 32, 256, 4096, 256, _BF16, _BF16, True),
    ("sm120-m32-bs256-splitk-fp32bias", 120, 32, 4096, 14336, 256, _BF16, _FP32, True),
    ("sm120-m24-bs128-splitk-fp32", 120, 24, 128, 1024, 128, _FP32, _FP32, True),
    ("sm120-m24-bs128-unsplit-fp32", 120, 24, 128, 128, 128, _FP32, _FP32, False),
    ("sm120-m48-bs64-splitk-fp16", 120, 48, 256, 2048, 64, _FP16, None, True),
    ("sm120-m64-bs256-splitk", 120, 64, 5120, 14336, 256, _BF16, _BF16, True),
    ("sm120-m96-bs256-splitk", 120, 96, 4096, 14336, 256, _BF16, _FP32, True),
    ("sm120-m128-bs128-splitk", 120, 128, 14336, 4096, 128, _FP16, None, True),
    ("sm120-m128-bs128-unsplit", 120, 128, 16384, 4096, 128, _FP16, None, False),
    ("sm120-m256-bs64-unsplit", 120, 256, 16384, 4096, 64, _BF16, None, False),
    ("sm120-m256-bs128-unsplit", 120, 256, 16384, 4096, 128, _FP16, None, False),
    ("sm120-m256-bs256-unsplit", 120, 256, 16384, 4096, 256, _FP16, None, False),
    ("sm80-m64-bs256-splitk-canary", 80, 64, 5120, 14336, 256, _BF16, _BF16, True),
    ("sm80-m256-bs256-unsplit-canary", 80, 256, 16384, 4096, 256, _BF16, _BF16, False),
    ("sm86-m64-bs256-splitk-canary", 86, 64, 5120, 14336, 256, _BF16, _BF16, True),
    ("sm89-m128-bs128-splitk-canary", 89, 128, 4096, 4096, 128, _BF16, None, True),
    ("sm120-m256-bs256-splitk-tall-tile", 120, 256, 2048, 16384, 256, _BF16, _BF16, True),
    ("sm121-m64-bs256-splitk-canary", 121, 64, 5120, 14336, 256, _BF16, _BF16, True),
)


@pytest.mark.parametrize(
    "spec", [pytest.param(case[1:], id=case[0]) for case in _SM12X_GLUON_CASES]
)
def test_trellis_sm12x_gluon_w8a8_compiles_without_spills(
    spec: tuple[int, int, int, int, int, torch.dtype, torch.dtype | None, bool],
) -> None:
    arch, rows, out_f, in_f, bs, in_dt, b_dt, expect_splitk = spec
    kernels = _compile_zero_spills(
        cuda_target(arch),
        rows=rows,
        out_features=out_f,
        input_features=in_f,
        block_size=bs,
        input_dtype=in_dt,
        bias_dtype=b_dt,
        num_sms=170,
    )
    assert "gemm" in kernels
    assert "gemm_reduce" not in kernels
    ptx = kernels["gemm"].asm["ptx"]
    assert ("atom.global.gpu.acq_rel.add" in ptx) is expect_splitk
    assert ("atom.global.gpu.relaxed.exch" in ptx) is expect_splitk
    _assert_instrs(
        ptx,
        required=(
            "mma.sync.aligned",
            "shfl.sync.idx.b32",
            "dp4a.s32.s32",
            "prmt.b32",
            "shf.r.wrap.b32",
            "cp.async",
        ),
        forbidden=("dp4a.s32.u32", "cvt.rni.s32.f32"),
    )


_SM12X_GEMV_CASES = (
    ("sm120-m1-bs64-warps_k2-nobias", 120, 1, 512, 256, 64, _BF16, None, False, 2),
    ("sm120-m2-bs64-fp16", 120, 2, 14336, 4096, 64, _FP16, _BF16, False, 1),
    ("sm120-m4-bs64-warps_k4-fp32bias", 120, 4, 1024, 16384, 64, _BF16, _FP32, False, 4),
    ("sm120-m8-bs64-fp32-warps_k2", 120, 8, 1024, 4096, 64, _FP32, _FP32, False, 2),
    ("sm120-m1-bs128-unsplit-bf16", 120, 1, 14336, 4096, 128, _BF16, _BF16, False, 1),
    ("sm120-m3-bs128-warps_k4-fp16", 120, 3, 1024, 4096, 128, _FP16, _FP16, False, 4),
    ("sm120-m5-bs128-oddn-warps_k4", 120, 5, 77, 1024, 128, _BF16, None, False, 4),
    ("sm120-m1-bs256-unsplit-nobias", 120, 1, 14336, 4096, 256, _BF16, None, False, 1),
    ("sm120-m1-bs256-unsplit-bias", 120, 1, 14336, 4096, 256, _BF16, _BF16, False, 1),
    ("sm120-m1-bs256-warps_k2-outproj", 120, 1, 2048, 4096, 256, _BF16, None, False, 2),
    ("sm120-m1-bs256-warps_n2-medn", 120, 1, 4096, 4096, 256, _BF16, None, False, 1),
    ("sm120-m1-bs256-warps_n2-rpw2-wide", 120, 1, 14336, 8192, 256, _BF16, None, False, 1),
    ("sm120-m4-bs256-warps_n2-rpw2-wide", 120, 4, 14336, 4096, 256, _BF16, None, False, 1),
    ("sm120-m1-bs256-warps_k8-tinyn", 120, 1, 256, 8192, 256, _BF16, None, False, 8),
    ("sm120-m1-bs256-warps_k16-tinyn", 120, 1, 64, 16384, 256, _BF16, None, False, 16),
    ("sm120-m1-bs256-warps_k4-nonpow2k", 120, 1, 256, 7168, 256, _BF16, None, False, 4),
    ("sm120-m1-bs256-warps_k16-unsplit", 120, 1, 64, 65536, 256, _BF16, None, False, 16),
    ("sm120-m2-bs256-warps_k8-splitk", 120, 2, 64, 65536, 256, _BF16, None, True, 8),
    (
        "sm120-m4-bs256-warps_k16-splitk-bias",
        120,
        4,
        64,
        32768,
        256,
        _BF16,
        _BF16,
        True,
        16,
    ),
    ("sm120-m8-bs128-splitk-bias", 120, 8, 64, 16384, 128, _BF16, _BF16, True, 16),
    ("sm120-m2-bs256-warps_k4-fp16", 120, 2, 1024, 8192, 256, _FP16, _FP16, False, 4),
    ("sm120-m4-bs256-warps_k4-fp32", 120, 4, 1024, 8192, 256, _FP32, _FP32, False, 4),
    ("sm120-m8-bs256-warps_k2", 120, 8, 1024, 8192, 256, _BF16, _FP32, False, 2),
    ("sm120-m8-bs256-oddn-bf16", 120, 8, 77, 512, 256, _BF16, _BF16, False, 1),
    ("sm80-m1-bs256-warps_k8-canary", 80, 1, 256, 8192, 256, _BF16, _BF16, False, 8),
    ("sm80-m4-bs256-warps_k16-splitk-canary", 80, 4, 64, 65536, 256, _BF16, _BF16, True, 16),
    ("sm86-m8-bs256-warps_k4-canary", 86, 8, 256, 8192, 256, _BF16, None, False, 4),
    ("sm89-m8-bs128-warps_k2-canary", 89, 8, 1024, 4096, 128, _BF16, _BF16, False, 2),
    ("sm121-m1-bs256-warps_k8-canary", 121, 1, 256, 8192, 256, _BF16, _BF16, False, 8),
)


@pytest.mark.parametrize("spec", [pytest.param(case[1:], id=case[0]) for case in _SM12X_GEMV_CASES])
def test_trellis_sm12x_w8a8_gemv_compiles_without_spills(
    spec: tuple[int, int, int, int, int, torch.dtype, torch.dtype | None, bool, int],
) -> None:
    arch, rows, out_f, in_f, bs, in_dt, b_dt, expect_sk, expect_wk = spec
    planned = plan_nvidia_gemv(
        AcceleratorTarget("cuda", f"sm{arch}"),
        170,
        rows,
        out_features=out_f,
        in_features=in_f,
        block_size=bs,
        has_bias=b_dt is not None,
    )
    assert planned is not None
    if expect_sk:
        assert planned.split_k > 1
    if expect_wk == 1 and out_f >= 12288:
        assert planned.warps_k == 1
    elif expect_wk >= 8:
        assert planned.warps_k >= 8

    kernels = _compile_zero_spills(
        cuda_target(arch),
        rows=rows,
        out_features=out_f,
        input_features=in_f,
        block_size=bs,
        input_dtype=in_dt,
        bias_dtype=b_dt,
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
        _assert_instrs(ptx, forbidden=(".shared", "bar.sync"))
    else:
        if planned.warps_k > 1 and not is_splitk:
            assert kernels["gemv"].metadata.shared == 4 * planned.warps_k * planned.rows_per_warp
        assert "bar.sync" in ptx
    _assert_instrs(
        ptx,
        required=("shfl.sync.idx.b32", "dp4a.s32.s32", "prmt.b32", "shf.r.wrap.b32"),
        forbidden=("dp4a.s32.u32", "cvt.rni.s32.f32"),
    )
    assert ("griddepcontrol.wait" in ptx) is (arch >= 100)
    if bs == 256:
        _assert_instrs(ptx, required=("ld.global.cs.v2.u32",), forbidden=("ld.global.cs.u32",))


def test_nvidia_gemv_warp_broadcast_shares_x_loads_without_spills() -> None:
    """Verify rows_per_warp > 1 broadcasts warp-shared x loads instead of duplicating per row."""
    accel = AcceleratorTarget("cuda", "sm120")
    arch = nvidia_tuning.resolve_arch_tuning(accel)
    assert arch is not None
    gpu_target = cuda_target(120)
    inp = LinearPlanInputs(
        target=accel,
        num_sms=170,
        rows=8,
        out_features=14336,
        in_features=4096,
        block_size=64,
        has_bias=False,
    )

    def _compile_rpw(rpw: int, maxnreg: int | None) -> triton.compiler.CompiledKernel:
        entries = dict(arch.gemv.entries)
        entries[(64,)] = WarpTileConfig(
            block_m=8,
            block_n=rpw,
            block_k=128,
            warps_m=1,
            warps_n=1,
            maxnreg=maxnreg,
        )
        be = nvidia_backend.make_backend(
            replace(arch, gemv=TraitTable(traits=arch.gemv.traits, entries=entries))
        )
        cands = {c.name: c for c in be.plan_compile_candidates(inp)}
        return cands["gemv"].compile(gpu_target, _BF16, None, compile_and_assert_zero_spills)

    rpw1 = _compile_rpw(1, None)
    rpw4 = _compile_rpw(4, 96)
    assert rpw4.metadata.shared == 0
    # Weight bitstreams use ld.global.cs; non-cs loads cover scales + x. With warp-broadcast x,
    # rpw=4 adds only 3 extra row/block-scale loads per row instead of 4x duplicating 8 rows of x.
    non_cs_rpw1 = sum(
        1 for ln in rpw1.asm["ptx"].splitlines() if "ld.global" in ln and "ld.global.cs" not in ln
    )
    non_cs_rpw4 = sum(
        1 for ln in rpw4.asm["ptx"].splitlines() if "ld.global" in ln and "ld.global.cs" not in ln
    )
    assert non_cs_rpw4 < 2 * non_cs_rpw1, (non_cs_rpw1, non_cs_rpw4)


@REQUIRES_LINUX_HIP
@pytest.mark.parametrize(
    (
        "arch",
        "rows",
        "out_features",
        "input_features",
        "block_size",
        "input_dtype",
        "bias_dtype",
        "expect_splitk",
    ),
    _id_params(
        (
            ("m1-bs256-bf16", "gfx1201", 1, 512, 512, 256, _BF16, _BF16, False),
            ("m2-oddn-bs16-fp16-nobias", "gfx1201", 2, 129, 256, 16, _FP16, None, False),
            ("m3-bs64-bf16-fp32bias", "gfx1201", 3, 256, 512, 64, _BF16, _FP32, False),
            ("m4-bs128-fp16", "gfx1201", 4, 256, 384, 128, _FP16, _FP16, False),
            ("m4-2688-bs128-bf16", "gfx1201", 4, 256, 2688, 128, _BF16, _BF16, False),
            ("m2-oddn-bs32-fp32-nobias", "gfx1201", 2, 77, 512, 32, _FP32, None, False),
            ("m4-n8192-bs256-nw2-bf16", "gfx1201", 4, 8192, 512, 256, _BF16, _BF16, False),
            ("m6-n512-k1024-bs256-nw2-bf16", "gfx1201", 6, 512, 1024, 256, _BF16, _BF16, False),
            ("m4-n65-k65536-splitk", "gfx1201", 4, 65, 65536, 256, _BF16, _FP32, True),
            ("gfx1200-splitk-canary", "gfx1200", 4, 65, 65536, 256, _BF16, _FP32, True),
        )
    ),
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
    kernels = _compile_zero_spills(
        hip_target(arch),
        rows=rows,
        out_features=out_features,
        input_features=input_features,
        block_size=block_size,
        input_dtype=input_dtype,
        bias_dtype=bias_dtype,
        num_sms=32,
        only_fns={"trellis_int8_dot4_gemv_amd_kernel"},
    )
    assert "gemv" in kernels
    assert "gemv_reduce" not in kernels
    amdgcn = assert_amdgcn_clean(kernels["gemv"], max_sgpr_spills=0, context=f"{arch} gemv")
    _assert_zero_lds(amdgcn)
    for instr in ("global_atomic_add_u32", "global_atomic_swap_b32", "s_wait_storecnt 0x0"):
        assert (instr in amdgcn) == expect_splitk
    _assert_instrs(
        amdgcn,
        required=("v_dot4_i32_i8", "ds_bpermute_b32", "v_mul_u32_u24", "v_perm_b32"),
        forbidden=("v_dot4_u32_u8", "v_rndne_f32"),
    )


_AMD_K_SPLITK = "trellis_int8_dot4_splitk_gemv_amd_kernel"
_AMD_K_LDS = "trellis_int8_dot4_lds_gemv_amd_kernel"
_AMD_K_MULTI_LDS = "trellis_int8_dot4_multi_lds_gemv_amd_kernel"

_RDNA4_MULTIWARP_CASES: tuple[
    tuple[str, int, int, int, torch.dtype, torch.dtype | None, int, str, str, bool | None], ...
] = (
    (
        "splitk-256x8192-m1-bf16",
        1,
        256,
        8192,
        _BF16,
        None,
        1,
        "gemv_multiwarp",
        _AMD_K_SPLITK,
        None,
    ),
    (
        "splitk-256x8192-m4-fp32bias",
        4,
        256,
        8192,
        _BF16,
        _FP32,
        1,
        "gemv_multiwarp",
        _AMD_K_SPLITK,
        None,
    ),
    (
        "splitk-256x8192-m6-bf16",
        6,
        256,
        8192,
        _BF16,
        _BF16,
        1,
        "gemv_multiwarp",
        _AMD_K_SPLITK,
        None,
    ),
    (
        "splitk-256x8192-m6-fp32bias",
        6,
        256,
        8192,
        _BF16,
        _FP32,
        1,
        "gemv_multiwarp",
        _AMD_K_SPLITK,
        None,
    ),
    (
        "splitk-256x4096-m1-fp16bias",
        1,
        256,
        4096,
        _FP16,
        _FP16,
        1,
        "gemv_multiwarp",
        _AMD_K_SPLITK,
        None,
    ),
    (
        "splitk-256x3072-bpw3-m1",
        1,
        256,
        3072,
        _BF16,
        None,
        1,
        "gemv_multiwarp",
        _AMD_K_SPLITK,
        None,
    ),
    (
        "splitk-256x16384-wk16-m1",
        1,
        256,
        16384,
        _BF16,
        _BF16,
        1,
        "gemv_multiwarp",
        _AMD_K_SPLITK,
        None,
    ),
    (
        "splitk-64x14336-wk16-gen-m1",
        1,
        64,
        14336,
        _BF16,
        None,
        1,
        "gemv_multiwarp",
        _AMD_K_SPLITK,
        None,
    ),
    (
        "splitk-64x14336-wk16-gen-m6-fp32bias",
        6,
        64,
        14336,
        _BF16,
        _FP32,
        1,
        "gemv_multiwarp",
        _AMD_K_SPLITK,
        None,
    ),
    (
        "splitk-128x6656-wk8-gen-m1",
        1,
        128,
        6656,
        _BF16,
        _BF16,
        1,
        "gemv_multiwarp",
        _AMD_K_SPLITK,
        None,
    ),
    ("lds-r1-768x4096-m1", 1, 768, 4096, _BF16, None, 1, "gemv_multiwarp", _AMD_K_LDS, False),
    (
        "lds-r1-768x4096-m4-fp32bias",
        4,
        768,
        4096,
        _BF16,
        _FP32,
        1,
        "gemv_multiwarp",
        _AMD_K_LDS,
        False,
    ),
    ("lds-r1-768x4096-m5", 5, 768, 4096, _BF16, None, 1, "gemv_multiwarp", _AMD_K_LDS, False),
    ("lds-r1-768x4096-m6-bias", 6, 768, 4096, _BF16, _BF16, 1, "gemv_multiwarp", _AMD_K_LDS, False),
    (
        "lds-r1-768x4096-m6-fp32bias",
        6,
        768,
        4096,
        _BF16,
        _FP32,
        1,
        "gemv_multiwarp",
        _AMD_K_LDS,
        False,
    ),
    (
        "lds-r1-768x1024-nw4-fp16",
        1,
        768,
        1024,
        _FP16,
        _FP16,
        1,
        "gemv_multiwarp",
        _AMD_K_LDS,
        False,
    ),
    (
        "lds-r1-768x3072-bpr12-m1",
        1,
        768,
        3072,
        _BF16,
        None,
        1,
        "gemv_multiwarp",
        _AMD_K_LDS,
        False,
    ),
    (
        "lds-r2-4096x4096-m1-bias",
        1,
        4096,
        4096,
        _BF16,
        _BF16,
        1,
        "gemv_multiwarp",
        _AMD_K_LDS,
        True,
    ),
    (
        "lds-r2-8192x2048-m1-fp32",
        1,
        8192,
        2048,
        _FP32,
        _FP32,
        1,
        "gemv_multiwarp",
        _AMD_K_LDS,
        True,
    ),
    (
        "lds-r2-2048x8192-bpr32-m1",
        1,
        2048,
        8192,
        _BF16,
        None,
        1,
        "gemv_multiwarp",
        _AMD_K_LDS,
        True,
    ),
    (
        "lds-r2-2048x6144-bpr24-m1",
        1,
        2048,
        6144,
        _BF16,
        _BF16,
        1,
        "gemv_multiwarp",
        _AMD_K_LDS,
        True,
    ),
    ("lds-bpr3-k768-m1", 1, 2048, 768, _BF16, None, 1, "gemv_multiwarp", _AMD_K_LDS, True),
    ("lds-bpr15-k3840-m6", 6, 4096, 3840, _FP16, _FP32, 1, "gemv_multiwarp", _AMD_K_LDS, True),
    (
        "lds-bpr26-odd-n765-m4",
        4,
        765,
        6656,
        _BF16,
        _BF16,
        1,
        "gemv_multiwarp",
        _AMD_K_LDS,
        False,
    ),
    ("lds-bpr26-n39936-m4", 4, 39936, 6656, _BF16, _BF16, 1, "gemv_multiwarp", _AMD_K_LDS, True),
    ("lds-bpr26-n202752-m1", 1, 202752, 6656, _BF16, None, 1, "gemv_multiwarp", _AMD_K_LDS, True),
    (
        "lds-tiled-bpr51-h2-k13056-m1",
        1,
        4096,
        13056,
        _BF16,
        None,
        1,
        "gemv_multiwarp",
        _AMD_K_LDS,
        False,
    ),
    (
        "lds-tiled-bpr56-k14336-m4",
        4,
        4096,
        14336,
        _BF16,
        _BF16,
        1,
        "gemv_multiwarp",
        _AMD_K_LDS,
        False,
    ),
    (
        "lds-tiled-bpr78-k19968-m1",
        1,
        6656,
        19968,
        _BF16,
        None,
        1,
        "gemv_multiwarp",
        _AMD_K_LDS,
        False,
    ),
    (
        "lds-tiled-bpr78-k19968-m4",
        4,
        6656,
        19968,
        _BF16,
        _FP32,
        1,
        "gemv_multiwarp",
        _AMD_K_LDS,
        False,
    ),
    (
        "lds-tiled-bpr78-odd-n765-m4",
        4,
        765,
        19968,
        _FP16,
        _FP16,
        1,
        "gemv_multiwarp",
        _AMD_K_LDS,
        False,
    ),
    ("splitk-gen-bpr26-m1", 1, 256, 6656, _BF16, None, 1, "gemv_multiwarp", _AMD_K_SPLITK, None),
    ("splitk-gen-bpr78-m4", 4, 256, 19968, _BF16, _FP32, 1, "gemv_multiwarp", _AMD_K_SPLITK, None),
    ("splitk-gen-bpr78-m6", 6, 256, 19968, _BF16, None, 1, "gemv_multiwarp", _AMD_K_SPLITK, None),
    (
        "multi-lds-r1-qsa-qkv-m1",
        1,
        768,
        2048,
        _BF16,
        None,
        3,
        "gemv_multi_lds",
        _AMD_K_MULTI_LDS,
        False,
    ),
    (
        "multi-lds-r2-gdn-in-m1",
        1,
        10240,
        2048,
        _BF16,
        _BF16,
        3,
        "gemv_multi_lds",
        _AMD_K_MULTI_LDS,
        True,
    ),
    (
        "multi-lds-r2-qkvg-fp16-fp32bias",
        1,
        9216,
        2048,
        _FP16,
        _FP32,
        4,
        "gemv_multi_lds",
        _AMD_K_MULTI_LDS,
        True,
    ),
    (
        "multi-lds-r1-dual-m4",
        4,
        768,
        4096,
        _BF16,
        None,
        2,
        "gemv_multi_lds",
        _AMD_K_MULTI_LDS,
        False,
    ),
    (
        "multi-lds-r2-qsa-qkv-m6",
        6,
        5120,
        2048,
        _BF16,
        _BF16,
        3,
        "gemv_multi_lds",
        _AMD_K_MULTI_LDS,
        True,
    ),
    (
        "multi-lds-r2-dual-m8",
        8,
        4096,
        4096,
        _BF16,
        None,
        2,
        "gemv_multi_lds",
        _AMD_K_MULTI_LDS,
        True,
    ),
    (
        "multi-lds-n39936-bpr26-m1",
        1,
        39936,
        6656,
        _BF16,
        _BF16,
        2,
        "gemv_multi_lds",
        _AMD_K_MULTI_LDS,
        True,
    ),
    (
        "multi-lds-n39936-bpr26-m4",
        4,
        39936,
        6656,
        _BF16,
        None,
        2,
        "gemv_multi_lds",
        _AMD_K_MULTI_LDS,
        True,
    ),
    (
        "multi-lds-tiled-bpr78-m1",
        1,
        13312,
        19968,
        _BF16,
        None,
        2,
        "gemv_multi_lds",
        _AMD_K_MULTI_LDS,
        False,
    ),
)


@REQUIRES_LINUX_HIP
@pytest.mark.parametrize(
    (
        "arch",
        "rows",
        "out_features",
        "in_features",
        "dtype",
        "bias_dtype",
        "num_projs",
        "expected_key",
        "expected_fn",
        "expected_multi_row",
    ),
    [
        *(
            pytest.param("gfx1201", *case[1:], id=f"gfx1201-{case[0]}")
            for case in _RDNA4_MULTIWARP_CASES
        ),
        pytest.param(
            "gfx1200",
            1,
            128,
            8192,
            _BF16,
            None,
            1,
            "gemv_multiwarp",
            _AMD_K_SPLITK,
            None,
            id="gfx1200-splitk-canary",
        ),
        pytest.param(
            "gfx1200",
            4,
            2048,
            4096,
            _BF16,
            _FP32,
            1,
            "gemv_multiwarp",
            _AMD_K_LDS,
            True,
            id="gfx1200-lds-canary",
        ),
        pytest.param(
            "gfx1200",
            1,
            5120,
            2048,
            _BF16,
            None,
            3,
            "gemv_multi_lds",
            _AMD_K_MULTI_LDS,
            True,
            id="gfx1200-multi-lds-canary",
        ),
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
    expected_fn: str,
    expected_multi_row: bool | None,
) -> None:
    sms = 16 if arch == "gfx1200" else 32
    asts = _capture_compile_asts(
        hip_target(arch),
        rows=rows,
        out_features=out_features,
        input_features=in_features,
        block_size=256,
        input_dtype=dtype,
        bias_dtype=bias_dtype,
        num_sms=sms,
        num_projs=num_projs,
    )
    assert expected_key in asts
    assert asts[expected_key].fn.__name__ == expected_fn
    if expected_multi_row is not None:
        assert _ast_const(asts[expected_key], "multi_row") is expected_multi_row
    kernels = _compile_zero_spills(
        hip_target(arch),
        rows=rows,
        out_features=out_features,
        input_features=in_features,
        block_size=256,
        input_dtype=dtype,
        bias_dtype=bias_dtype,
        num_sms=sms,
        num_projs=num_projs,
        only_fns={_AMD_K_SPLITK, _AMD_K_LDS, _AMD_K_MULTI_LDS},
    )
    assert expected_key in kernels
    amdgcn = kernels[expected_key].asm["amdgcn"]
    assert "v_dot4_i32_i8" in amdgcn
    assert_lds_only_fences(amdgcn, context=f"{arch} {expected_key}")
    # Guard against compiler-inserted redundant LDS barriers (1 for whole-LDS/Split-K, 3 for tiled).
    assert len(_BARRIER_SIGNAL_RE.findall(amdgcn)) <= 3, (
        f"redundant s_barrier_signal in {arch} {expected_key} ({rows}x{out_features}x{in_features})"
    )


def test_rdna4_gemv_policy_exclusions_and_sku_tiers() -> None:
    target = hip_target()
    # Multi-warp exclusions.
    for rows, out_f, in_f, bs, num_projs in (
        (9, 2048, 4096, 256, 1),
        (1, 2048, 4096, 128, 1),
        (1, 2048, 256, 256, 1),
        (1, 2048, 512, 256, 1),
        (6, 6656, 19968, 256, 1),
        (8, 4640, 6656, 256, 1),
        (8, 6656, 19968, 256, 2),
    ):
        ks = _capture_compile_asts(
            target,
            rows=rows,
            out_features=out_f,
            input_features=in_f,
            block_size=bs,
            num_projs=num_projs,
        )
        assert "gemv_multiwarp" not in ks, (rows, out_f, in_f, bs, num_projs)
        assert "gemv_multi_lds" not in ks, (rows, out_f, in_f, bs, num_projs)

    # Large N > 16384, arbitrary bpr >= 3, and deep-K M <= 4 plan multi-warp LDS cleanly.
    for rows, out_f, in_f, num_projs, expected_key in (
        (1, 248320, 2048, 1, "gemv_multiwarp"),
        (1, 202752, 6656, 1, "gemv_multiwarp"),
        (1, 2048, 768, 1, "gemv_multiwarp"),
        (4, 39936, 6656, 1, "gemv_multiwarp"),
        (1, 6656, 19968, 1, "gemv_multiwarp"),
        (1, 39936, 6656, 2, "gemv_multi_lds"),
        (4, 13312, 19968, 2, "gemv_multi_lds"),
    ):
        ks = _capture_compile_asts(
            target,
            rows=rows,
            out_features=out_f,
            input_features=in_f,
            block_size=256,
            num_projs=num_projs,
        )
        assert expected_key in ks, (rows, out_f, in_f, num_projs)

    # Multi-warp N/SM crossover scales with WGP count across RDNA4 SKUs.
    for arch, num_wgps, out_f, in_f, expected_name in (
        ("gfx1200", 16, 256, 4096, _AMD_K_LDS),
        ("gfx1200", 16, 176, 4096, _AMD_K_SPLITK),
        ("gfx1200", 14, 176, 4096, _AMD_K_LDS),
        ("gfx1201", 32, 512, 4096, _AMD_K_LDS),
        ("gfx1201", 32, 256, 4096, _AMD_K_SPLITK),
        ("gfx1201", 32, 2048, 2048, _AMD_K_LDS),
        ("gfx1201", 32, 352, 2048, _AMD_K_SPLITK),
        ("gfx1201", 28, 352, 2048, _AMD_K_LDS),
    ):
        ks = _capture_compile_asts(
            hip_target(arch),
            rows=1,
            out_features=out_f,
            input_features=in_f,
            block_size=256,
            num_sms=num_wgps,
        )
        assert ks["gemv_multiwarp"].fn.__name__ == expected_name

    # Split-K scales intra-CTA warps_k analytically with out_features / WGPs.
    for out_f, in_f, expected_wk in ((64, 14336, 16), (128, 6656, 8), (256, 6656, 4)):
        ks = _capture_compile_asts(
            target, rows=1, out_features=out_f, input_features=in_f, block_size=256, num_sms=32
        )
        assert ks["gemv_multiwarp"].fn.__name__ == _AMD_K_SPLITK
        assert _ast_const(ks["gemv_multiwarp"], "warps_k") == expected_wk

    # Tiled LDS shares one compiled specialization across arbitrary K (zero rem_b / bscale_mode).
    tiled_sigs = {
        (ks["gemv_multiwarp"].fn.__name__, tuple(sorted(ks["gemv_multiwarp"].constants.items())))
        for out_f, in_f in ((6656, 13056), (6656, 16384), (6657, 19968))
        for ks in (
            _capture_compile_asts(
                target, rows=1, out_features=out_f, input_features=in_f, block_size=256
            ),
        )
    }
    assert len(tiled_sigs) == 1, tiled_sigs


_UNIFORM_LINEAR_CASES = (
    ("m1-bs256-uniform", 1, 4096, 4096, 256, 1),
    ("m1-narrow-bs256-uniform", 1, 512, 4096, 256, 1),
    ("m4-bs128-uniform", 4, 4096, 2688, 128, 1),
    ("m1-splitk-uniform", 1, 64, 65536, 256, 1),
    ("m4-tiled-bpr78-uniform", 4, 6656, 19968, 256, 1),
    ("m32-gemm-uniform", 32, 4096, 2048, 256, 1),
    ("m32-gemm-splitk-uniform", 32, 1024, 4096, 256, 1),
    ("m256-bs128-gemm-unsplit-uniform", 256, 8192, 4096, 128, 1),
    ("m16-bs32-decode-uniform", 16, 128, 256, 32, 1),
    ("m4-multi3-uniform", 4, 2048, 2048, 256, 3),
)


@pytest.mark.parametrize(
    ("target", "rows", "out_features", "input_features", "block_size", "num_projs"),
    [
        *(
            _target_param(arch, *case[1:], cid=case[0])
            for arch in (120, "gfx1201")
            for case in _UNIFORM_LINEAR_CASES
        ),
        *(
            _target_param(80, *_UNIFORM_LINEAR_CASES[idx][1:], cid=_UNIFORM_LINEAR_CASES[idx][0])
            for idx in (0, 5, 6, 7, 9)
        ),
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
    assert _compile_zero_spills(
        target,
        rows=rows,
        out_features=out_features,
        input_features=input_features,
        block_size=block_size,
        bias_dtype=_BF16,
        num_sms=32 if target.backend == "hip" else 64,
        num_projs=num_projs,
        has_row_offsets=False,
    )


@pytest.mark.gpu
@pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.version.hip is None), reason="requires NVIDIA CUDA GPU"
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
    r_scale = torch.ones(4, dtype=_FP32, device="cuda")
    x_q = torch.randint(-64, 64, (1, bpr * 256), dtype=torch.int8, generator=gen).cuda()
    x_sc = torch.ones(1, dtype=_FP32, device="cuda")
    # Row 0 sits at 0..1024 B (valid); rows 2..3 reach 2**33 B and 2**33+1024 B (>= 2**31 words)
    # inside a >8 GiB arena and must be safely masked to 0 rather than wrapping int32 negative.
    roff = torch.tensor(
        [0, 64, (1 << 29) - 64, 1 << 29, (1 << 29) + 64], dtype=torch.int32, device="cuda"
    )
    out = torch.full((1, 4), 123.0, dtype=_BF16, device="cuda")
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
    assert out[0, 1:].tolist() == [0.0, 0.0, 0.0]
