"""Kernel-level and offline compile tests for quantized and unquantized MoE."""

from __future__ import annotations

import re
import sys
from collections.abc import Callable, Collection, Sequence
from dataclasses import replace
from functools import partial
from typing import Any, Literal

import pytest
import torch
import triton
from _accelerators import convrot_int8_w8a8_available, forbid_triton_driver, rocm_fences_only_lds
from _compile_matrix import arch_covering_params
from _compile_resources import (
    REQUIRES_LINUX_HIP,
    SkippedKernel,
    assert_amdgcn_clean,
    assert_lds_only_fences,
    cuda_target,
    hip_target,
    only_compile_fns,
)
from _nvidia_resources import capture_cuda_spill_stores, register_count
from triton.backends.compiler import GPUTarget

from piper_kernels._triton.compiler import default_triton_compile
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning import DispatchThreshold, WarpTileConfig, WaveSchedule, WaveTile
from piper_kernels.ops import Activation
from piper_kernels.ops._moe import contracts as moe_contracts
from piper_kernels.ops._moe._amd import backend as amd_backend
from piper_kernels.ops._moe._amd import tuning as amd_tuning
from piper_kernels.ops._moe._compile import compile_moe_kernels
from piper_kernels.ops._moe._nvidia import backend as nv_backend
from piper_kernels.ops._moe.contracts import max_bucket_tiles, select_bucket_num_warps
from piper_kernels.ops._moe.kernels import moe_bucket_tokens_kernel

MoEFormat = Literal["convrot_int8", "convrot_trellis"]
AllMoEFormat = Literal["unquantized", "convrot_int8", "convrot_trellis"]

_TRELLIS_MOE_GPU_AVAILABLE = convrot_int8_w8a8_available()
_SM120_SHARED_MEMORY_LIMIT = 99 * 1024
_BF16, _FP16, _FP32 = torch.bfloat16, torch.float16, torch.float32
_VGPR_COUNT_RE = re.compile(r"\.vgpr_count:\s*(\d+)")

# Primary representative ISAs: sm120 gets full coverage, sm80/sm89 partition matrices via
# arch_covering_params, and alias ISAs (sm86, sm121, gfx1200) are checked by smoke canaries.
_SM80, _SM86, _SM89, _SM120, _SM121 = (cuda_target(a) for a in (80, 86, 89, 120, 121))
_GFX1200, _GFX1201 = hip_target("gfx1200"), hip_target("gfx1201")
_NVIDIA_PRIMARY, _NVIDIA_SPLIT = _SM120, (_SM80, _SM89)

_K_BUCKET = "moe_bucket_tokens_kernel"
_K_REDUCE = "moe_m1_weighted_reduce_kernel"
_K_ACT_QUANT = "moe_int8_activate_quant_kernel"
_K_INT8_GROUPED = "moe_int8_grouped_gemm_kernel"
_K_INT8_GEMV = "moe_int8_gemv_kernel"
_K_INT8_DOWN_FUSED = "moe_int8_down_fused_kernel"
_K_NV_GEMM = "moe_trellis_w8a8_gemm_nvidia_kernel"
_K_NV_GEMV = "moe_trellis_dp4a_w8a8_gemv_nvidia_kernel"
_K_NV_UP_SWIGLU = "moe_trellis_dp4a_w8a8_up_swiglu_nvidia_kernel"
_K_NV_DOWN_FUSED = "moe_trellis_dp4a_w8a8_down_fused_nvidia_kernel"
_K_AMD_GEMM = "moe_trellis_w8a8_gemm_amd_kernel"
_K_AMD_DOT4_GEMV = "moe_trellis_int8_dot4_gemv_amd_kernel"
_K_AMD_DOWN_FUSED = "moe_trellis_int8_dot4_down_fused_amd_kernel"
_K_AMD_DOWN_COOP = "moe_trellis_int8_dot4_down_fused_coop_amd_kernel"
_K_AMD_UP_LDS = "moe_trellis_int8_dot4_up_lds_amd_kernel"
_K_AMD_BATCHED = "moe_trellis_int8_batched_amd_kernel"

_GEMV_TRELLIS_FNS = frozenset(
    {
        _K_NV_GEMV,
        _K_NV_UP_SWIGLU,
        _K_NV_DOWN_FUSED,
        _K_AMD_DOT4_GEMV,
        _K_AMD_DOWN_FUSED,
        _K_AMD_DOWN_COOP,
        _K_AMD_UP_LDS,
        _K_AMD_BATCHED,
    }
)
_ACTIVATE_KERNEL_FNS = frozenset(
    {
        "moe_activate_kernel",
        _K_ACT_QUANT,
        "moe_int8_quantize_split_kernel",
        _K_NV_UP_SWIGLU,
        _K_AMD_UP_LDS,
    }
)
_TRELLIS_KERNEL_FNS = _GEMV_TRELLIS_FNS | frozenset(
    {"trellis_decode_slots_int8_kernel", _K_NV_GEMM, _K_AMD_GEMM}
)
_SLOT_MAP_KERNEL_FNS = _GEMV_TRELLIS_FNS | frozenset(
    {
        _K_BUCKET,
        "moe_prefill_bucket_count_kernel",
        _K_ACT_QUANT,
        _K_REDUCE,
        _K_INT8_GEMV,
        _K_INT8_DOWN_FUSED,
    }
)
_INT8_LARGE_KW: dict[str, Any] = {
    "hidden_size": 5120,
    "intermediate_size": 2304,
    "group_size": 256,
}
_AMD_TRELLIS_GEMV_KEYS = frozenset(
    {
        "trellis_int8_gemv_up",
        "trellis_int8_gemv_up_swiglu",
        "trellis_int8_gemv_down",
        "trellis_int8_gemv_down_fused",
    }
)
_NVIDIA_TRELLIS_GEMV_KEYS = frozenset(
    {
        "trellis_w8a8_gemv_up",
        "trellis_w8a8_gemv_up_swiglu",
        "trellis_w8a8_gemv_down",
        "trellis_w8a8_gemv_down_fused",
    }
)
_TRELLIS_GLUON_KEYS = frozenset({"trellis_gluon_w8a8_up", "trellis_gluon_w8a8_down"})
_SCRATCH_KEYS = frozenset({"trellis_decode", "int8_grouped_up", "int8_grouped_down"})
_RDNA4_TRELLIS_GEMV_EXPECTED_SHARED: dict[str, tuple[int, ...]] = {
    _K_AMD_DOWN_COOP: (128,),
    _K_AMD_UP_LDS: (1024, 2048, 4096),
    _K_AMD_BATCHED: (0, 4, 512, 1024, 2048, 4096, 8192, 16384),
}
_TRELLIS_COMPILE_LAYOUT_SPECS = ((256, 512, 512), (32, 256, 256))
_TRELLIS_COMPILE_REGIME_SPECS = (
    ("m1", 1, 2, 1, False),
    ("batched", 4, 2, 2, True),
    ("prefill", 256, 6, 1, True),
)
_TRELLIS_LAYOUT_REGIMES = [
    (lay, reg) for lay in _TRELLIS_COMPILE_LAYOUT_SPECS for reg in _TRELLIS_COMPILE_REGIME_SPECS
]


def _target_id(target: GPUTarget) -> str:
    return f"sm{target.arch}" if target.backend == "cuda" else str(target.arch)


def _amd_params(
    cases: Sequence[tuple[Any, ...]],
    *,
    id_fn: Callable[[tuple[Any, ...]], str],
    target: GPUTarget = _GFX1201,
) -> list[Any]:
    return [pytest.param(target, *c, marks=REQUIRES_LINUX_HIP, id=id_fn(c)) for c in cases]


def _nv_amd_params(
    nv_cases: Sequence[tuple[Any, ...]],
    amd_cases: Sequence[tuple[Any, ...]] | None = None,
    *,
    split: Sequence[GPUTarget] = _NVIDIA_SPLIT,
    canaries: Sequence[tuple[GPUTarget, tuple[Any, ...]]] = (),
    id_fn: Callable[[GPUTarget, tuple[Any, ...]], str],
) -> list[Any]:
    return [
        *arch_covering_params(
            nv_cases, primary=_NVIDIA_PRIMARY, split=split, canaries=canaries, id_fn=id_fn
        ),
        *_amd_params(
            nv_cases if amd_cases is None else amd_cases, id_fn=lambda c: id_fn(_GFX1201, c)
        ),
    ]


def _assert_keys(
    compiled: dict[str, triton.compiler.CompiledKernel],
    present: Collection[str] = (),
    absent: Collection[str] = (),
) -> None:
    assert set(present).issubset(compiled)
    assert set(absent).isdisjoint(compiled)


def _compile_nvidia_and_assert_clean(
    target: GPUTarget,
    *,
    mma: bool = False,
    fns: Collection[str] | None = None,
    shape: tuple[int, int] | None = None,
    **kwargs: Any,
) -> dict[str, triton.compiler.CompiledKernel]:
    if shape is not None:
        kwargs["hidden_size"], kwargs["intermediate_size"] = shape
    spills_by_hash, compiler = capture_cuda_spill_stores()
    active_compiler = compiler if fns is None else only_compile_fns(fns, compiler)
    compiled = compile_moe_kernels(target, compiler=active_compiler, **kwargs)
    assert compiled
    split_k = kwargs.get("split_k", 1)
    compiled_real = 0
    for name, kernel in compiled.items():
        if isinstance(kernel, SkippedKernel):
            continue
        compiled_real += 1
        assert kernel.asm.get("cubin")
        ptx = kernel.asm.get("ptx", "")
        assert ptx
        assert spills_by_hash[kernel.hash] == 0
        assert kernel.metadata.shared <= _SM120_SHARED_MEMORY_LIMIT
        if mma and name.startswith("int8_grouped"):
            assert "mma.sync" in ptx or "wgmma.mma_async" in ptx
        if name in ("int8_gemv_up", "int8_gemv_down", "int8_gemv_down_fused"):
            if name == "int8_gemv_up" and split_k > 1:
                assert kernel.metadata.shared == 4
                assert "atom.global.gpu.acq_rel.add.u32" in ptx
                assert "atom.global.gpu.relaxed.exch.b32" in ptx
            else:
                assert kernel.metadata.shared == 0
            assert "dp4a.s32.s32" in ptx
    assert compiled_real > 0, f"fns={fns!r} matched no kernels in {sorted(compiled)}"
    return compiled


def _assert_clean_amd_compile(
    compiled: triton.compiler.CompiledKernel,
    arch: str,
    *,
    check_vgpr_spills: bool = True,
    max_sgpr_spills: int | None = None,
    check_lds_fences: bool = False,
) -> str:
    return assert_amdgcn_clean(
        compiled,
        max_vgpr_spills=0 if check_vgpr_spills else None,
        max_sgpr_spills=max_sgpr_spills,
        max_private_scratch_bytes=0 if check_vgpr_spills else None,
        check_global_scratch=True,
        check_lds_only_fences=check_lds_fences and arch == "gfx1201",
        context=arch,
    )


def _compile_moe_and_assert_clean(
    target: GPUTarget,
    *,
    mma: bool = False,
    max_sgpr_spills: int | None = None,
    fns: Collection[str] | None = None,
    shape: tuple[int, int] | None = None,
    **kwargs: Any,
) -> dict[str, triton.compiler.CompiledKernel]:
    if shape is not None:
        kwargs["hidden_size"], kwargs["intermediate_size"] = shape
    if target.backend == "cuda":
        return _compile_nvidia_and_assert_clean(target, mma=mma, fns=fns, **kwargs)
    base_compiler = kwargs.pop("compiler", None)
    active = base_compiler if fns is None else only_compile_fns(fns, base_compiler)
    compiled = (
        compile_moe_kernels(target, **kwargs)
        if active is None
        else compile_moe_kernels(target, compiler=active, **kwargs)
    )
    assert compiled
    compiled_real = 0
    for name, kernel in compiled.items():
        if isinstance(kernel, SkippedKernel):
            continue
        compiled_real += 1
        _assert_clean_amd_compile(
            kernel,
            str(target.arch),
            check_vgpr_spills=not name.startswith("int8_grouped"),
            max_sgpr_spills=max_sgpr_spills if name.startswith("trellis_") else None,
        )
    assert compiled_real > 0, f"fns={fns!r} matched no kernels in {sorted(compiled)}"
    return compiled


def _trellis(
    target: GPUTarget,
    rows: int = 1,
    top_k: int = 1,
    *,
    slots: int = 64,
    shape: tuple[int, int] = (256, 256),
    bs: int = 256,
    dtype: torch.dtype = _BF16,
    fns: Collection[str] | None = None,
    mma: bool = False,
    clean: bool = True,
    **kwargs: Any,
) -> dict[str, triton.compiler.CompiledKernel]:
    kw: dict[str, Any] = {
        "weight_format": "convrot_trellis",
        "logical_dtype": dtype,
        "rows": rows,
        "top_k": top_k,
        "num_slots": slots,
        "hidden_size": shape[0],
        "intermediate_size": shape[1],
        "block_size": bs,
        **kwargs,
    }
    if target.backend == "cuda" and clean:
        return _compile_nvidia_and_assert_clean(target, mma=mma, fns=fns, **kw)
    if fns is not None:
        kw["compiler"] = only_compile_fns(fns)
    return compile_moe_kernels(target, **kw)


def _assert_amd_int8_compiled(
    compiled: dict[str, triton.compiler.CompiledKernel],
    arch: str,
    *,
    split_k: int = 1,
    check_grouped_lds_fences: bool = False,
    check_splitk_atomics: bool = False,
) -> None:
    for name, kernel in compiled.items():
        if isinstance(kernel, SkippedKernel):
            continue
        _assert_clean_amd_compile(
            kernel,
            arch,
            check_lds_fences=check_grouped_lds_fences and name.startswith("int8_grouped"),
        )
        amdgcn = kernel.asm["amdgcn"]
        if name.startswith("int8_grouped"):
            assert "v_wmma_i32" in amdgcn
        elif name in ("int8_gemv_up", "int8_gemv_down", "int8_gemv_down_fused"):
            is_split_up = name == "int8_gemv_up" and split_k > 1
            assert kernel.metadata.shared == (4 if is_split_up else 0)
            if check_splitk_atomics and is_split_up:
                assert "global_atomic_add_u32" in amdgcn
                assert "global_atomic_swap_b32" in amdgcn
                assert "s_wait_storecnt 0x0" in amdgcn
            assert "v_dot4_i32_i8" in amdgcn
            assert "load_b128" in amdgcn


def _assert_amd_vgpr_cap(amdgcn: str, max_vgprs: int, context: str) -> None:
    match = _VGPR_COUNT_RE.search(amdgcn)
    assert match is not None
    assert int(match.group(1)) <= max_vgprs, f"{context} vgpr={match.group(1)} > {max_vgprs}"


def _assert_nvidia_reg_cap(kernel: triton.compiler.CompiledKernel, max_regs: int, ctx: str) -> None:
    regs = register_count(kernel)
    if regs is not None:
        assert regs <= max_regs, f"{ctx}: {regs}r > {max_regs}r"


def _assert_nvidia_pdl(
    kernel: triton.compiler.CompiledKernel,
    *,
    expected: bool,
    wait: bool = False,
    launch: bool = False,
) -> None:
    ptx = kernel.asm["ptx"]
    if wait:
        assert ("griddepcontrol.wait" in ptx) is expected
    if launch:
        assert ("griddepcontrol.launch_dependents" in ptx) is expected


def _assert_sm12x_trellis_ptx(
    kernel: triton.compiler.CompiledKernel,
    *,
    kind: Literal["gemv", "down_fused", "gluon"],
    fused_splitk: bool = False,
) -> None:
    ptx = kernel.asm["ptx"]
    if kind == "gemv":
        if fused_splitk:
            assert kernel.metadata.shared == (0 if kernel.metadata.num_warps == 1 else 4)
            assert "atom.global.gpu.acq_rel.add.u32" in ptx
            assert "atom.global.gpu.relaxed.exch.b32" in ptx
        else:
            assert kernel.metadata.shared == 0
            assert ".shared" not in ptx
            assert "bar.sync" not in ptx
    elif kind == "down_fused":
        assert kernel.metadata.shared <= 64
        assert "mul.rn.f32" in ptx
    else:
        assert 0 < kernel.metadata.shared <= _SM120_SHARED_MEMORY_LIMIT
        assert "mma.sync.aligned" in ptx
        assert "cp.async" in ptx
    for instr in ("shfl.sync.idx.b32", "dp4a.s32.s32", "prmt.b32", "shf.r.wrap.b32"):
        assert instr in ptx
    assert "dp4a.s32.u32" not in ptx
    assert "cvt.rni.s32.f32" not in ptx


def _assert_sm12x_trellis_compiled_keys(
    compiled: dict[str, triton.compiler.CompiledKernel],
    *,
    regime: str,
    block_size: int,
    split_k: int,
    top_k: int = 2,
) -> None:
    if regime == "prefill":
        _assert_keys(compiled, _SCRATCH_KEYS, _NVIDIA_TRELLIS_GEMV_KEYS)
        if block_size in (64, 128, 256):
            _assert_keys(compiled, _TRELLIS_GLUON_KEYS)
            for name in _TRELLIS_GLUON_KEYS:
                _assert_sm12x_trellis_ptx(compiled[name], kind="gluon")
        else:
            _assert_keys(compiled, absent=_TRELLIS_GLUON_KEYS)
    elif block_size in (64, 128, 256):
        fused_up = regime == "m1" and split_k == 1
        up_key = "trellis_w8a8_gemv_up_swiglu" if fused_up else "trellis_w8a8_gemv_up"
        other_up = "trellis_w8a8_gemv_up" if fused_up else "trellis_w8a8_gemv_up_swiglu"
        fused_dn = regime == "m1" and top_k >= 2 and split_k == 1
        dn_key = "trellis_w8a8_gemv_down_fused" if fused_dn else "trellis_w8a8_gemv_down"
        other_dn = "trellis_w8a8_gemv_down" if fused_dn else "trellis_w8a8_gemv_down_fused"
        _assert_keys(
            compiled,
            {up_key, dn_key, "int8_activate_quant", "weighted_reduce"},
            {other_up, other_dn, "int8_reduce", *_TRELLIS_GLUON_KEYS},
        )
        assert ("bucket" in compiled) is (regime == "batched")
        _assert_sm12x_trellis_ptx(compiled[up_key], kind="gemv", fused_splitk=split_k > 1)
        _assert_sm12x_trellis_ptx(compiled[dn_key], kind="down_fused" if fused_dn else "gemv")
    else:
        _assert_keys(compiled, _SCRATCH_KEYS, _NVIDIA_TRELLIS_GEMV_KEYS | _TRELLIS_GLUON_KEYS)


def _assert_amd_clean_all(
    compiled: dict[str, triton.compiler.CompiledKernel],
    arch: str,
    *,
    lds_grouped: bool = False,
) -> None:
    for name, kernel in compiled.items():
        if not isinstance(kernel, SkippedKernel):
            _assert_clean_amd_compile(
                kernel, arch, check_lds_fences=lds_grouped and name.startswith("int8_grouped")
            )


def _assert_amd_trellis_compiled_kernels(
    compiled: dict[str, triton.compiler.CompiledKernel],
    arch: str,
    *,
    max_sgpr_spills: int | None = None,
    vgpr_caps: dict[str, int] | None = None,
    expected_shared: dict[str, int] | None = None,
    split_k: int = 1,
) -> None:
    compiled_real = 0
    for name, kernel in compiled.items():
        if isinstance(kernel, SkippedKernel):
            continue
        compiled_real += 1
        k_shared = kernel.metadata.shared
        is_gemv_lds = name.startswith("trellis_int8_gemv") and k_shared > 0
        # Split-K up_proj uses arrive_last_cta (device-scope acq_rel atomic + mandatory global_inv).
        has_splitk_atomic = name == "trellis_int8_gemv_up" and split_k > 1
        is_gluon = name.startswith("trellis_gluon_w8a8")
        amdgcn = assert_amdgcn_clean(
            kernel,
            max_vgpr_spills=0,
            max_sgpr_spills=0 if (is_gluon or max_sgpr_spills == 0) else max_sgpr_spills,
            max_private_scratch_bytes=0,
            check_global_scratch=True,
            check_lds_only_fences=(name.startswith("int8_grouped") and arch == "gfx1201")
            or is_gluon
            or (is_gemv_lds and not has_splitk_atomic),
            context=f"{arch} {name}",
        )
        if is_gemv_lds and has_splitk_atomic and rocm_fences_only_lds():
            n_atomics = amdgcn.count("global_atomic_add_u32")
            assert n_atomics > 0, f"missing arrive_last_cta atomic ({arch} {name})"
            assert amdgcn.count("global_inv") == n_atomics, (
                f"unexpected non-atomic global_inv ({arch} {name})"
            )
        if expected_shared is not None and name in expected_shared:
            assert k_shared == expected_shared[name]
        if vgpr_caps is not None and name in vgpr_caps:
            _assert_amd_vgpr_cap(amdgcn, vgpr_caps[name], f"{arch} {name}")
        if name.startswith("int8_grouped"):
            assert "v_wmma_i32" in amdgcn
        elif is_gluon:
            for instr in (
                "v_wmma_i32",
                "v_dot4_i32_i8",
                "v_perm_b32",
                "v_mul_u32_u24",
                "v_alignbit_b32",
            ):
                assert instr in amdgcn
            assert "v_dot4_u32_u8" not in amdgcn
            assert "v_rndne_f32" not in amdgcn
        elif name.startswith("trellis_int8_gemv"):
            assert k_shared in _RDNA4_TRELLIS_GEMV_EXPECTED_SHARED.get(kernel.metadata.name, (0,))
            for instr in ("v_dot4_i32_i8", "ds_bpermute_b32", "v_perm_b32", "v_mul_u32_u24"):
                assert instr in amdgcn
            assert "v_dot4_u32_u8" not in amdgcn
            assert "v_rndne_f32" not in amdgcn
        elif name == "trellis_decode":
            assert "v_dot4_i32_i8" in amdgcn
            assert "v_mul_u32_u24" in amdgcn
    assert compiled_real > 0, f"no compiled kernels checked in {sorted(compiled)}"


def _assert_rdna4_up_lds_compiled(
    compiled: dict[str, triton.compiler.CompiledKernel],
    key: str,
    *,
    max_vgprs: int,
    exp_lds: int | None = None,
) -> None:
    other = (
        "trellis_int8_gemv_up"
        if key == "trellis_int8_gemv_up_swiglu"
        else "trellis_int8_gemv_up_swiglu"
    )
    _assert_keys(compiled, {key}, {other})
    assert compiled[key].metadata.name == _K_AMD_UP_LDS
    _assert_amd_trellis_compiled_kernels(
        compiled,
        "gfx1201",
        max_sgpr_spills=0,
        vgpr_caps={key: max_vgprs},
        expected_shared=None if exp_lds is None else {key: exp_lds},
    )


def _plan_trellis_moe(
    backend: Any,
    target: AcceleratorTarget,
    *,
    rows: int,
    top_k: int,
    num_slots: int,
    shape: tuple[int, int],
    block_size: int = 256,
    activation_fn: Literal["swiglu", "gelu_tanh", "relu2"] = "swiglu",
    up_qdata_align8: bool = True,
) -> moe_contracts.TrellisMoEPlan:
    hidden, inter = shape
    return backend.plan_trellis_moe(
        moe_contracts.TrellisMoEPlanInputs(
            target=target,
            rows=rows,
            top_k=top_k,
            num_slots=num_slots,
            active_slots_hint=0,
            logical_dtype_supported=True,
            logical_elem_bytes=2,
            hidden_size=hidden,
            intermediate_size=inter,
            gate_up_out=(2 if activation_fn == "swiglu" else 1) * inter,
            up_block_size=block_size,
            down_block_size=block_size,
            activation_fn=activation_fn,
            up_qdata_align8=up_qdata_align8,
        )
    )


def _plan_amd_decode(
    target: AcceleratorTarget, **kwargs: Any
) -> tuple[moe_contracts.TrellisDecodePlan, Any, Any]:
    plan = _plan_trellis_moe(amd_backend.BACKEND, target, **kwargs)
    assert plan.kind == "w8a8_decode"
    assert plan.decode_plan is not None
    dp = plan.decode_plan
    assert isinstance(dp.launch_up, partial)
    assert isinstance(dp.launch_down, partial)
    return dp, dp.launch_up.keywords["spec"], dp.launch_down.keywords["spec"]


def _plan_trellis_gluon_prefill_case(
    target: GPUTarget,
    rows: int,
    bs: int,
    *,
    backend: moe_contracts.MoEBackend | None = None,
) -> moe_contracts.TrellisGluonPrefillPlan | None:
    """Resolve the Trellis Gluon prefill plan for a canonical 8-slot, top_k=2 test shape."""
    accel = AcceleratorTarget.from_compiler_target(target)
    resolved_be = (
        (nv_backend.BACKEND if accel.is_nvidia_cuda else amd_backend.BACKEND)
        if backend is None
        else backend
    )
    plan = _plan_trellis_moe(
        resolved_be, accel, rows=rows, top_k=2, num_slots=8, shape=(256, 256), block_size=bs
    )
    assert plan.kind == "prefill"
    return resolved_be.plan_trellis_gluon_prefill(
        moe_contracts.TrellisGluonPrefillInputs(
            target=accel,
            chunk_rows=plan.chunk_rows,
            top_k=2,
            num_slots=8,
            active_slots_hint=0,
            fallback_block_m=16,
            hidden_size=256,
            intermediate_size=256,
            gate_up_out=512,
            up_block_size=bs,
            down_block_size=bs,
        )
    )


def _assert_trellis_gluon_prefill_excluded(
    target: GPUTarget,
    cases: tuple[tuple[int, int], ...],
    *,
    backend: moe_contracts.MoEBackend | None = None,
) -> None:
    """Assert policy routes excluded (rows, block_size) shapes to decoded scratch grouped GEMM."""
    for rows, bs in cases:
        gluon = _plan_trellis_gluon_prefill_case(target, rows, bs, backend=backend)
        assert gluon is None or (gluon.up_plan is None and gluon.down_plan is None)


def _assert_avoids_rdna4_wave_cliff(
    grid_n: int, min_grid_n: int, wave_counts: tuple[int, ...], ctx: str
) -> None:
    assert grid_n >= min_grid_n
    for waves in wave_counts:
        rem = waves % 2048
        assert not (waves >= 2033 and (rem == 0 or rem >= 2033)), (
            f"wave cliff hit for {ctx}: grid_n={grid_n}, waves={waves}"
        )


@pytest.mark.gpu
@pytest.mark.skipif(not _TRELLIS_MOE_GPU_AVAILABLE, reason="requires MoE GPU target")
def test_gpu_moe_bucket_tokens_inline_neg_one_init_prepoisoned() -> None:
    """Verify inline -1 initialization in ``moe_bucket_tokens_kernel`` overwrites stale tiles."""
    torch.manual_seed(1470)
    cases = (
        (1, 8, "all_miss"),
        (7, 4, "mixed"),
        (32, 256, "mixed"),
        (33, 5, "overflow"),
        (256, 16, "mixed"),
        (32, 1, "single_slot"),
    )
    for block_m in (2, 4, 8, 16):
        for num_pairs, num_slots, mode in cases:
            if mode == "all_miss":
                topk = torch.full((num_pairs,), -1, device="cuda", dtype=torch.int64)
            elif mode == "single_slot":
                topk = torch.zeros((num_pairs,), device="cuda", dtype=torch.int64)
            else:
                topk = torch.randint(
                    -2, num_slots + 2, (num_pairs,), device="cuda", dtype=torch.int64
                )
            max_tiles = max_bucket_tiles(num_pairs, num_slots, block_m)
            block_p = triton.next_power_of_2(max(16, num_pairs))
            # Pre-poison outputs to prove inline -1 initialization leaves zero stale entries.
            tile_slots = torch.full((max_tiles,), 777_777, device="cuda", dtype=torch.int32)
            tile_pair_ids = torch.full(
                (max_tiles, block_m), 999_999, device="cuda", dtype=torch.int32
            )
            moe_bucket_tokens_kernel[(1,)](
                topk,
                None,
                tile_slots,
                tile_pair_ids,
                num_slots,
                num_slots,
                num_pairs,
                max_tiles,
                block_p=block_p,
                block_m=block_m,
                has_slot_map=False,
                num_warps=select_bucket_num_warps(block_p),
            )
            by_slot: dict[int, list[int]] = {}
            for pair_idx, s in enumerate(topk.tolist()):
                if 0 <= s < num_slots:
                    by_slot.setdefault(s, []).append(pair_idx)
            tiles = [
                (s, pairs[i : i + block_m] + [-1] * (block_m - len(pairs[i : i + block_m])))
                for s, pairs in sorted(by_slot.items())
                for i in range(0, len(pairs), block_m)
            ]
            pad = max_tiles - len(tiles)
            assert tile_slots.tolist() == [s for s, _ in tiles] + [-1] * pad
            assert tile_pair_ids.tolist() == [p for _, p in tiles] + [[-1] * block_m] * pad


@pytest.mark.parametrize(
    ("target", "split_k", "accumulate"),
    _nv_amd_params(
        [(1, False), (2, True)], id_fn=lambda t, c: f"{_target_id(t)}-sk{c[0]}-acc{int(c[1])}"
    ),
)
def test_offline_int8_m1_compile_zero_spills(
    target: GPUTarget, split_k: int, accumulate: bool
) -> None:
    kw: dict[str, Any] = {**_INT8_LARGE_KW, "split_k": split_k, "accumulate": accumulate}
    down_key = "int8_gemv_down_fused" if split_k == 1 else "int8_gemv_down"
    if target.backend == "cuda":
        compiled = _compile_nvidia_and_assert_clean(target, mma=True, **kw)
        assert ".v4.b32" in compiled["int8_gemv_up"].asm["ptx"]
        assert ".v4.b32" in compiled[down_key].asm["ptx"]
    else:
        compiled = compile_moe_kernels(target, **kw)
        assert compiled
        _assert_amd_int8_compiled(
            compiled, str(target.arch), split_k=split_k, check_splitk_atomics=True
        )
    _assert_keys(
        compiled,
        {"int8_gemv_up", down_key, "int8_activate_quant", "weighted_reduce"},
        {"int8_reduce"},
    )


def test_offline_compile_validation_routing_and_small_block_scratch() -> None:
    for bad_target in (
        cuda_target(75),
        GPUTarget("hip", "gfx942", 64),
        hip_target("gfx1100"),
        hip_target("gfx1151"),
    ):
        for bad_fmt in ("unquantized", "convrot_int8", "convrot_trellis"):
            for bad_rows in (1, 8, 256):
                with pytest.raises(ValueError, match="SM80"):
                    compile_moe_kernels(
                        bad_target,
                        rows=bad_rows,
                        top_k=6,
                        weight_format=bad_fmt,
                        logical_dtype=_FP16,
                        group_size=0 if bad_fmt == "unquantized" else 64,
                    )
    for target, err, kw in (
        (_SM80, "divisible", {"hidden_size": 80, "intermediate_size": 64}),
        (_SM120, "must be positive", {"rows": 0}),
        (_SM80, "block_size", {"weight_format": "convrot_trellis", "block_size": 24}),
        (_SM80, "divisible", {"weight_format": "convrot_trellis", "hidden_size": 320}),
    ):
        with pytest.raises(ValueError, match=err):
            compile_moe_kernels(target, **kw)

    for prefill_rows, prefill_top_k, prefill_slots in ((17, 6, 8), (16, 65, 64)):
        _assert_keys(
            _compile_nvidia_and_assert_clean(
                _SM120, rows=prefill_rows, top_k=prefill_top_k, num_slots=prefill_slots
            ),
            {"int8_grouped_up", "bucket_count"},
        )
    _assert_keys(
        _compile_nvidia_and_assert_clean(_SM120, rows=17, top_k=6),
        {"int8_gemv_up", "int8_gemv_down", "bucket"},
    )
    assert "int8_grouped_up" in _compile_nvidia_and_assert_clean(_SM120, rows=20000, top_k=6)

    chunk_kw: dict[str, Any] = {
        "top_k": 6,
        "num_slots": 512,
        "hidden_size": 8192,
        "intermediate_size": 4096,
        "compiler": only_compile_fns({_K_INT8_GROUPED, "moe_prefill_bucket_scatter_kernel"}),
    }
    wide_c, small_c = (
        compile_moe_kernels(_SM120, rows=4096, **chunk_kw),
        compile_moe_kernels(_SM120, rows=2426, **chunk_kw),
    )
    assert wide_c["int8_grouped_up"].hash == small_c["int8_grouped_up"].hash
    assert wide_c["bucket_scatter"].hash == small_c["bucket_scatter"].hash

    if sys.platform == "linux":
        amd_kw: dict[str, Any] = {
            "rows": 260,
            "top_k": 4,
            "hidden_size": 4096,
            "intermediate_size": 512,
            "group_size": 256,
            "compiler": only_compile_fns({_K_INT8_GROUPED}),
        }
        assert (
            compile_moe_kernels(_GFX1201, num_slots=2, **amd_kw)["int8_grouped_up"].hash
            != compile_moe_kernels(_GFX1201, num_slots=128, **amd_kw)["int8_grouped_up"].hash
        )

    for target, rows, top_k in ((_SM80, 1, 2), (_SM120, 256, 6)):
        _assert_keys(
            _trellis(target, rows, top_k, shape=(512, 512), bs=32, mma=True), _SCRATCH_KEYS
        )


@pytest.mark.parametrize(
    ("target", "rows", "split_k", "accumulate"),
    _nv_amd_params(
        [(4, 1, False), (8, 2, True)],
        [(4, 1, False), (8, 2, True), (32, 2, True)],
        id_fn=lambda t, c: f"{_target_id(t)}-m{c[0]}-sk{c[1]}",
    ),
)
def test_offline_int8_small_batch_compile_zero_spills(
    target: GPUTarget, rows: int, split_k: int, accumulate: bool
) -> None:
    kw: dict[str, Any] = {
        **_INT8_LARGE_KW,
        "rows": rows,
        "top_k": 6,
        "split_k": split_k,
        "accumulate": accumulate,
    }
    if target.backend == "cuda":
        compiled = _compile_nvidia_and_assert_clean(target, mma=True, **kw)
        down_key = "int8_gemv_down_fused" if (rows <= 4 and split_k == 1) else "int8_gemv_down"
        expected = {"int8_gemv_up", down_key, "int8_activate_quant"} | (
            set() if rows <= 4 else {"bucket"}
        )
        _assert_keys(compiled, expected)
        assert ".v4.b32" in compiled["int8_gemv_up"].asm["ptx"]
        assert ".v4.b32" in compiled[down_key].asm["ptx"]
        return

    arch = str(target.arch)
    compiled = compile_moe_kernels(target, **kw)
    if rows <= 16:
        down_key = "int8_gemv_down_fused" if (rows <= 4 and split_k == 1) else "int8_gemv_down"
        expected = {"int8_gemv_up", down_key} | ({"bucket"} if rows > 4 else set())
        _assert_keys(compiled, expected)
    else:
        _assert_keys(
            compiled,
            {
                "int8_grouped_up",
                "int8_grouped_down",
                "bucket_count",
                "bucket_scan",
                "bucket_scatter",
            },
        )
    _assert_amd_int8_compiled(compiled, arch, split_k=split_k, check_grouped_lds_fences=True)
    if arch == "gfx1201" and rows == 32 and split_k == 2:
        narrow = compile_moe_kernels(
            target,
            rows=32,
            top_k=6,
            hidden_size=5120,
            intermediate_size=1024,
            group_size=256,
            split_k=2,
        )
        _assert_amd_clean_all(narrow, arch, lds_grouped=True)


@REQUIRES_LINUX_HIP
@pytest.mark.parametrize(
    ("rows", "top_k", "num_slots", "expect_bucket", "expect_fused_down"),
    [
        pytest.param(2, 8, 256, False, True, id="sparse-m2-qwen4"),
        pytest.param(4, 8, 256, False, True, id="sparse-m4-qwen4"),
        pytest.param(8, 8, 256, True, False, id="sparse-m8-qwen4"),
        pytest.param(2, 2, 8, False, True, id="mixtral-m2-unbatched-fused-down"),
        pytest.param(2, 8, 8, True, False, id="dense-m2-batched"),
    ],
)
def test_offline_rdna4_int8_sparse_decode_policy(
    rows: int, top_k: int, num_slots: int, expect_bucket: bool, expect_fused_down: bool
) -> None:
    compiled = compile_moe_kernels(
        _GFX1201,
        rows=rows,
        top_k=top_k,
        num_slots=num_slots,
        hidden_size=2048,
        intermediate_size=512,
        group_size=256,
        compiler=only_compile_fns({_K_INT8_GEMV, _K_INT8_DOWN_FUSED}),
    )
    assert "int8_gemv_up" in compiled
    assert ("bucket" in compiled) is expect_bucket
    assert ("int8_gemv_down_fused" in compiled) is expect_fused_down
    assert ("int8_gemv_down" in compiled) is (not expect_fused_down)
    for name in ("int8_gemv_up", "int8_gemv_down", "int8_gemv_down_fused"):
        if name in compiled:
            k = compiled[name]
            _assert_clean_amd_compile(k, "gfx1201")
            assert k.metadata.shared == 0
            assert "v_dot4_i32_i8" in k.asm["amdgcn"]


@pytest.mark.parametrize(
    ("target", "rows", "accumulate", "dtype"),
    _nv_amd_params(
        [
            (128, False, _BF16),
            (256, False, _BF16),
            (512, True, _BF16),
            (512, False, _FP16),
            (512, False, _FP32),
        ],
        [(128, False, _BF16), (1024, False, _BF16), (2048, True, _BF16)],
        id_fn=lambda t, c: f"{_target_id(t)}-m{c[0]}-{str(c[2]).removeprefix('torch.')}",
    ),
)
def test_offline_int8_prefill_compile_zero_spills(
    target: GPUTarget, rows: int, accumulate: bool, dtype: torch.dtype
) -> None:
    kw: dict[str, Any] = {
        **_INT8_LARGE_KW,
        "logical_dtype": dtype,
        "rows": rows,
        "top_k": 6,
        "accumulate": accumulate,
    }
    if target.backend == "cuda":
        compiled = _compile_nvidia_and_assert_clean(target, mma=True, **kw)
        _assert_keys(
            compiled,
            {
                "bucket_count",
                "bucket_scan",
                "bucket_scatter",
                "weighted_reduce",
                "int8_grouped_up",
                "int8_grouped_down",
            },
            {"gather"},
        )
        return

    arch = str(target.arch)
    compiled = compile_moe_kernels(target, **kw)
    _assert_keys(compiled, {"int8_grouped_up", "int8_grouped_down"}, {"gather"})
    _assert_amd_int8_compiled(compiled, arch, check_grouped_lds_fences=True)
    if arch == "gfx1201":
        unaligned = compile_moe_kernels(
            target, rows=rows, top_k=6, hidden_size=144, intermediate_size=112, group_size=16
        )
        assert "gather" not in unaligned
        _assert_amd_clean_all(unaligned, arch, lds_grouped=True)


@pytest.mark.parametrize(
    ("target", "layout_spec", "regime_spec"),
    _nv_amd_params(
        _TRELLIS_LAYOUT_REGIMES, id_fn=lambda t, c: f"{_target_id(t)}-bs{c[0][0]}-{c[1][0]}"
    ),
)
def test_offline_trellis_compile_matrix_zero_spills(
    target: GPUTarget,
    layout_spec: tuple[int, int, int],
    regime_spec: tuple[str, int, int, int, bool],
) -> None:
    block_size, hidden_size, inter_size = layout_spec
    regime, rows, top_k, split_k, accumulate = regime_spec
    compiled = _trellis(
        target,
        rows,
        top_k,
        shape=(hidden_size, inter_size),
        bs=block_size,
        split_k=split_k,
        accumulate=accumulate,
        mma=True,
    )
    if target.backend == "cuda":
        _assert_sm12x_trellis_compiled_keys(
            compiled, regime=regime, block_size=block_size, split_k=split_k, top_k=top_k
        )
        return

    arch = str(target.arch)
    is_rdna4 = arch in ("gfx1200", "gfx1201")
    down_key = (
        "trellis_int8_gemv_down_fused"
        if (regime == "m1" and split_k == 1)
        else "trellis_int8_gemv_down"
    )
    if is_rdna4 and regime != "prefill" and block_size in (16, 32, 64, 128, 256):
        _assert_keys(
            compiled,
            {"trellis_int8_gemv_up", down_key, "int8_activate_quant", "weighted_reduce"},
            {"int8_reduce", *_TRELLIS_GLUON_KEYS},
        )
        assert ("bucket" in compiled) == (regime == "batched")
        if split_k > 1:
            up_asm = compiled["trellis_int8_gemv_up"].asm["amdgcn"]
            assert "global_atomic_add_u32" in up_asm
            assert "global_atomic_swap_b32" in up_asm
            assert "s_wait_storecnt 0x0" in up_asm
    else:
        expect_gluon = is_rdna4 and block_size in (64, 128, 256)
        _assert_keys(
            compiled,
            _SCRATCH_KEYS | (_TRELLIS_GLUON_KEYS if expect_gluon else set()),
            _AMD_TRELLIS_GEMV_KEYS | (set() if expect_gluon else _TRELLIS_GLUON_KEYS),
        )
    _assert_amd_trellis_compiled_kernels(compiled, arch, split_k=split_k)


@REQUIRES_LINUX_HIP
@pytest.mark.parametrize("block_size", [64, 128, 256])
def test_offline_rdna4_trellis_moe_gluon_tiers_zero_spills(block_size: int) -> None:
    """Verify RDNA4 Gluon W8A8 compiles zero-spill across all 3 adaptive M-tiers and block sizes."""
    for rows in (32, 384, 1600) if block_size in (64, 256) else (32, 1600):
        compiled = _trellis(_GFX1201, rows, 2, slots=8, bs=block_size, fns={_K_AMD_GEMM})
        _assert_keys(compiled, _TRELLIS_GLUON_KEYS, {"gather", *_AMD_TRELLIS_GEMV_KEYS})
        assert 0 < compiled["trellis_gluon_w8a8_up"].metadata.shared <= 64 * 1024
        assert 0 < compiled["trellis_gluon_w8a8_down"].metadata.shared <= 64 * 1024
        _assert_amd_trellis_compiled_kernels(compiled, "gfx1201")


@REQUIRES_LINUX_HIP
def test_offline_rdna4_trellis_gluon_sublevel_and_warp_invariants() -> None:
    """Verify compile-time WMMA warp guards reject redundant N-warps and accept valid sub-levels."""
    gfx1201_arch = amd_tuning.ARCH_TUNINGS["gfx1201"]
    accel = AcceleratorTarget.from_compiler_target(_GFX1201)

    def _compile_raw_spec(
        spec: amd_backend.AmdTrellisGluonLaunch,
    ) -> triton.compiler.CompiledKernel:
        return amd_backend.compile_trellis_gluon(_GFX1201, _BF16, default_triton_compile, spec=spec)

    def _compile_cfg(cfg: WarpTileConfig, bs: int) -> triton.compiler.CompiledKernel:
        be = amd_backend.make_backend(
            replace(gfx1201_arch, trellis_gemm=WaveSchedule(tiles=(WaveTile(cfg),)))
        )
        inp = moe_contracts.MoECompileInputs(
            target=accel,
            rows=64,
            top_k=2,
            num_slots=8,
            active_slots_hint=0,
            logical_elem_bytes=2,
            hidden_size=256,
            intermediate_size=256,
            gate_up_out=512,
            block_size=bs,
            activation=Activation.swiglu(),
            has_slot_map=False,
            split_k=1,
            accumulate=False,
        )
        cands = be.plan_trellis_gluon_compile(inp, chunk_rows=64)
        assert cands
        return cands[0].compile(_GFX1201, _BF16, default_triton_compile)

    # Direct redundant N-warp, under-tiled M, or under-wide N (block_n < 4*num_warps) must fail.
    for bad_spec in (
        amd_backend.AmdTrellisGluonLaunch(16, 32, 1, 4, block_k=64, num_stages=1, block_size=64),
        amd_backend.AmdTrellisGluonLaunch(16, 64, 1, 8, block_k=128, num_stages=1, block_size=256),
        amd_backend.AmdTrellisGluonLaunch(16, 64, 2, 4, block_k=128, num_stages=1, block_size=256),
        amd_backend.AmdTrellisGluonLaunch(256, 16, 16, 16, block_k=64, num_stages=1, block_size=64),
        amd_backend.AmdTrellisGluonLaunch(128, 32, 8, 16, block_k=64, num_stages=1, block_size=64),
    ):
        with pytest.raises(triton.compiler.errors.CompilationError):
            _compile_raw_spec(bad_spec)

    # Fallback m16 + previously broken sub-level shapes + 16-warp bn=128 (sub_wm=2) + 4-level
    # 256x64/256x128 must pass all static_asserts, fit 64 KiB LDS, and emit zero-spill AMDGCN.
    for good_cfg, bs in (
        (WarpTileConfig(16, 64, 128, 1, 4, num_stages=2), 256),
        (WarpTileConfig(16, 64, 128, 1, 4, num_stages=2), 64),
        (WarpTileConfig(32, 64, 128, 2, 4, num_stages=2), 256),
        (WarpTileConfig(32, 32, 128, 2, 2, num_stages=1), 64),
        (WarpTileConfig(64, 32, 128, 4, 2, num_stages=2), 256),
        (WarpTileConfig(128, 32, 128, 4, 2, num_stages=2), 64),
        (WarpTileConfig(128, 128, 128, 4, 4, num_stages=1), 256),
        (WarpTileConfig(256, 64, 128, 4, 2, num_stages=1), 256),
        (WarpTileConfig(256, 128, 128, 4, 4, num_stages=1), 64),
    ):
        ck = _compile_cfg(good_cfg, bs)
        assert 0 < ck.metadata.shared <= 64 * 1024
        _assert_amd_trellis_compiled_kernels({"trellis_gluon_w8a8_up": ck}, "gfx1201")


@REQUIRES_LINUX_HIP
def test_offline_rdna4_trellis_moe_fast_paths_dense_batched_and_exclusions() -> None:
    for bs, hidden, inter in _TRELLIS_COMPILE_LAYOUT_SPECS:
        compiled_db = _trellis(
            _GFX1201, 16, 8, slots=64, shape=(hidden, inter), bs=bs, accumulate=True
        )
        _assert_keys(
            compiled_db,
            {
                "trellis_int8_gemv_up",
                "trellis_int8_gemv_down",
                "int8_activate_quant",
                "weighted_reduce",
                "bucket",
            },
        )
        _assert_amd_trellis_compiled_kernels(compiled_db, "gfx1201")

    for rows, top_k, bs, gs, dtype in (
        (1, 1, 64, 64, _FP16),
        (2, 4, 256, 64, _BF16),
        (4, 2, 16, 16, _FP16),
        (1, 2, 64, 64, _FP32),
        (4, 2, 32, 16, _BF16),
        (4, 4, 256, 64, _BF16),
    ):
        compiled = _trellis(_GFX1201, rows, top_k, slots=8, bs=bs, dtype=dtype, group_size=gs)
        down_key = "trellis_int8_gemv_down_fused" if rows == 1 else "trellis_int8_gemv_down"
        _assert_keys(
            compiled, {"trellis_int8_gemv_up", down_key, "int8_activate_quant", "weighted_reduce"}
        )
        assert ("bucket" in compiled) == (rows > 1)
        _assert_amd_trellis_compiled_kernels(compiled, "gfx1201")

    _assert_trellis_gluon_prefill_excluded(_GFX1201, ((32, 32),))
    capped_amd_be = amd_backend.make_backend(
        replace(amd_tuning.ARCH_TUNINGS["gfx1201"], trellis_gemm_max_avg_m=DispatchThreshold(64))
    )
    at_cap_gluon = _plan_trellis_gluon_prefill_case(_GFX1201, 64 * 4, 64, backend=capped_amd_be)
    assert at_cap_gluon is not None
    assert at_cap_gluon.up_plan is not None
    assert at_cap_gluon.down_plan is not None
    _assert_trellis_gluon_prefill_excluded(
        _GFX1201, ((65 * 4, 64), (65 * 4, 256)), backend=capped_amd_be
    )
    compiled_ex = _trellis(_GFX1201, 32, 2, slots=8, bs=32, group_size=16, fns=set())
    _assert_keys(compiled_ex, _SCRATCH_KEYS, _AMD_TRELLIS_GEMV_KEYS | _TRELLIS_GLUON_KEYS)


@pytest.mark.parametrize(
    "case",
    [
        (80, 1, 4, 256, 512, 2, _BF16),
        (89, 1, 4, 128, 256, 1, _FP16),
        (120, 1, 1, 256, 512, 1, _BF16),
        (120, 1, 4, 64, 256, 2, _BF16),
        (120, 2, 4, 256, 512, 1, _BF16),
        (120, 4, 4, 128, 256, 1, _FP16),
        (120, 1, 4, 128, 256, 2, _FP32),
        (120, 8, 4, 128, 256, 1, _BF16),
        (120, 1, 4, 256, 512, 1, _BF16),
    ],
)
def test_offline_nvidia_sm12x_trellis_w8a8_decode_fast_paths(
    case: tuple[int, int, int, int, int, int, torch.dtype],
) -> None:
    arch, rows, top_k, bs, dim, split_k, dtype = case
    compiled = _trellis(
        cuda_target(arch),
        rows,
        top_k,
        slots=max(16, rows * top_k),
        shape=(dim, dim),
        bs=bs,
        dtype=dtype,
        split_k=split_k,
        fns={_K_NV_GEMV, _K_NV_UP_SWIGLU, _K_NV_DOWN_FUSED},
    )
    _assert_sm12x_trellis_compiled_keys(
        compiled,
        regime="m1" if rows == 1 else "batched",
        block_size=bs,
        split_k=split_k,
        top_k=top_k,
    )
    _assert_keys(compiled, absent=_AMD_TRELLIS_GEMV_KEYS | _TRELLIS_GLUON_KEYS)


@pytest.mark.parametrize(
    ("arch", "rows", "bs", "dim", "dtype", "has_row_offsets"),
    [
        (80, 32, 64, 256, _BF16, True),
        (80, 1024, 128, 1024, _BF16, False),
        (89, 128, 256, 2048, _BF16, True),
        (89, 512, 256, 512, _BF16, True),
        (89, 1024, 256, 1024, _BF16, True),
        (89, 1024, 64, 1024, _BF16, False),
        (120, 16, 256, 512, _BF16, True),
        (120, 32, 64, 256, _BF16, True),
        (120, 128, 128, 256, _FP16, True),
        (120, 128, 256, 512, _BF16, True),
        (120, 256, 128, 256, _FP32, True),
        (120, 256, 256, 512, _BF16, True),
        (120, 512, 256, 512, _BF16, True),
        (120, 1024, 64, 1024, _BF16, False),
        (120, 1024, 128, 1024, _BF16, False),
        (120, 1024, 256, 1024, _BF16, True),
    ],
)
def test_offline_nvidia_sm12x_trellis_w8a8_prefill_fast_paths(
    arch: int, rows: int, bs: int, dim: int, dtype: torch.dtype, has_row_offsets: bool
) -> None:
    gt = cuda_target(arch)
    if rows == 1024:
        plan = nv_backend.BACKEND.plan_trellis_gluon_prefill(
            moe_contracts.TrellisGluonPrefillInputs(
                AcceleratorTarget.from_compiler_target(gt),
                rows,
                2,
                8,
                0,
                16,
                dim,
                dim,
                2 * dim,
                bs,
                bs,
            )
        )
        assert plan is not None
        assert plan.up_plan is not None
        assert plan.down_plan is not None
        assert (plan.up_plan.block_m, plan.up_plan.block_n) == (128, 64)
        assert (plan.down_plan.block_m, plan.down_plan.block_n) == (128, 64)
    compiled = _trellis(
        gt,
        rows,
        2,
        slots=8,
        shape=(dim, dim),
        bs=bs,
        dtype=dtype,
        has_row_offsets=has_row_offsets,
        fns={_K_NV_GEMM},
    )
    _assert_keys(
        compiled,
        _TRELLIS_GLUON_KEYS,
        {"gather", *_NVIDIA_TRELLIS_GEMV_KEYS, *_AMD_TRELLIS_GEMV_KEYS},
    )
    for name in _TRELLIS_GLUON_KEYS:
        _assert_sm12x_trellis_ptx(compiled[name], kind="gluon")


@pytest.mark.parametrize("subcase", ["exclusions", "gelu_tanh", "unaligned_nk", "block_p_1024"])
def test_offline_nvidia_sm12x_trellis_exclusions_and_edge_shapes(subcase: str) -> None:
    """Verify SM12x exclusions, gelu_tanh, unaligned NK, and block_p=1024 compile cleanly."""
    if subcase == "exclusions":
        sm120_arch = nv_backend.BACKEND._resolve_arch(AcceleratorTarget("cuda", "sm120"))
        assert sm120_arch is not None
        nv_gemm_lim = sm120_arch.trellis_gemm_max_avg_m.limit
        over_cases = (
            ()
            if nv_gemm_lim is None
            else (((nv_gemm_lim + 8) * 4, 64), ((nv_gemm_lim + 8) * 4, 256))
        )
        _assert_trellis_gluon_prefill_excluded(_SM120, (*over_cases, (4, 32), (32, 32), (1, 16)))
        compiled_ex = _trellis(_SM120, 32, 2, slots=8, bs=32, group_size=16, fns=set(), clean=False)
        _assert_keys(
            compiled_ex,
            _SCRATCH_KEYS,
            _AMD_TRELLIS_GEMV_KEYS | _NVIDIA_TRELLIS_GEMV_KEYS | _TRELLIS_GLUON_KEYS,
        )
    elif subcase == "gelu_tanh":
        for target, fmt, rows, split_k in (
            (_SM120, "convrot_trellis", 1, 2),
            (_SM120, "convrot_int8", 1, 2),
            (_SM120, "convrot_int8", 256, 1),
            (_SM120, "convrot_trellis", 256, 1),
            (_SM80, "convrot_trellis", 1, 2),
            (_SM80, "convrot_int8", 256, 1),
        ):
            _compile_nvidia_and_assert_clean(
                target,
                fns=_ACTIVATE_KERNEL_FNS,
                weight_format=fmt,
                rows=rows,
                top_k=4,
                shape=(512, 512),
                activation_fn="gelu_tanh",
                split_k=split_k,
            )
    elif subcase == "unaligned_nk":
        for target, rows, split_k in (
            (_SM120, 1, 2),
            (_SM120, 4, 1),
            (_SM120, 256, 1),
            (_SM80, 1, 2),
            (_SM80, 256, 1),
        ):
            _compile_nvidia_and_assert_clean(
                target,
                mma=True,
                rows=rows,
                top_k=4,
                shape=(144, 112),
                group_size=16,
                split_k=split_k,
            )
    else:
        for target, fmt in (
            (_SM120, "convrot_trellis"),
            (_SM120, "convrot_int8"),
            (_SM80, "convrot_int8"),
        ):
            compiled = _compile_nvidia_and_assert_clean(
                target, mma=True, weight_format=fmt, rows=16, top_k=64
            )
            assert "bucket" in compiled or "bucket_count" in compiled


_NULL_PTR_CASES = [
    ("convrot_int8", 1, 2),
    ("convrot_trellis", 1, 2),
    ("convrot_int8", 4, 1),
    ("convrot_trellis", 256, 1),
]


@pytest.mark.parametrize(
    ("target", "weight_format", "rows", "split_k"),
    _nv_amd_params(
        _NULL_PTR_CASES,
        split=(),
        canaries=[(_SM80, ("convrot_int8", 1, 2)), (_SM80, ("convrot_trellis", 256, 1))],
        id_fn=lambda t, c: f"{_target_id(t)}-{c[0]}-m{c[1]}",
    ),
)
def test_offline_optional_null_pointers_compile_zero_spills(
    target: GPUTarget, weight_format: MoEFormat, rows: int, split_k: int
) -> None:
    _compile_moe_and_assert_clean(
        target,
        fns=_SLOT_MAP_KERNEL_FNS,
        weight_format=weight_format,
        rows=rows,
        top_k=4,
        shape=(512, 512),
        has_slot_map=False,
        split_k=split_k,
    )


def test_swiglu_parameterized_compile_hashes_and_offline_targets() -> None:
    for gb, ub in ((1.0, None), (None, 1.0), (1.0, 1.0)):
        with pytest.raises(ValueError, match="does not accept"):
            compile_moe_kernels(_SM120, activation_fn="gelu_tanh", gate_bound=gb, up_bound=ub)

    act_compiler = only_compile_fns(_ACTIVATE_KERNEL_FNS)
    for fmt, rows, key, check_affine in (
        ("unquantized", 1, "activate", False),
        ("convrot_trellis", 1, "trellis_w8a8_gemv_up_swiglu", False),
        ("convrot_trellis", 2, "int8_activate_quant", False),
        ("unquantized", 64, "activate", True),
        ("convrot_int8", 1, "int8_activate_quant", True),
        ("convrot_int8", 64, "int8_activate_quant", True),
        ("convrot_trellis", 64, "int8_activate_quant", True),
    ):
        base: dict[str, Any] = {
            "weight_format": fmt,
            "rows": rows,
            "top_k": 2,
            "compiler": act_compiler,
        }
        c_plain = compile_moe_kernels(_SM120, **base)
        c_clamp1 = compile_moe_kernels(_SM120, gate_bound=7.0, up_bound=7.0, **base)
        c_clamp2 = compile_moe_kernels(
            _SM120,
            gate_bound=7.0 if check_affine else 11.0,
            up_bound=None if check_affine else 13.0,
            **base,
        )
        assert not isinstance(c_clamp1[key], SkippedKernel)
        assert c_clamp1[key].hash == c_clamp2[key].hash
        assert c_clamp1[key].hash != c_plain[key].hash
        if check_affine:
            c_aff1 = compile_moe_kernels(
                _SM120, gate_bound=7.0, up_bound=7.0, gate_alpha=1.702, up_bias=1.0, **base
            )
            c_aff2 = compile_moe_kernels(
                _SM120, gate_bound=8.0, up_bound=5.0, gate_alpha=1.5, up_bias=0.5, **base
            )
            assert not isinstance(c_aff1[key], SkippedKernel)
            assert c_aff1[key].hash == c_aff2[key].hash
            assert len({c_plain[key].hash, c_clamp1[key].hash, c_aff1[key].hash}) == 3

    gpt_oss_kw: dict[str, Any] = {
        "gate_bound": 7.0,
        "up_bound": 7.0,
        "gate_alpha": 1.702,
        "up_bias": 1.0,
    }
    cases: tuple[tuple[GPUTarget, MoEFormat, int, int, int, int, bool], ...] = (
        (_SM120, "convrot_trellis", 64, 1, 6, 1280, False),
        (_SM120, "convrot_int8", 256, 1, 2, 130_816, True),
        (_SM80, "convrot_int8", 64, 1, 6, 1280, False),
        (_SM80, "convrot_trellis", 64, 64, 6, 1280, False),
        *(
            (
                (_GFX1201, "convrot_int8", 64, 1, 6, 1280, False),
                (_GFX1201, "convrot_int8", 64, 64, 6, 1280, False),
                (_GFX1201, "convrot_trellis", 64, 1, 6, 1280, False),
            )
            if sys.platform == "linux"
            else ()
        ),
    )
    for target, fmt, gs, rows, top_k, inter, up_first in cases:
        _compile_moe_and_assert_clean(
            target,
            fns=_ACTIVATE_KERNEL_FNS,
            weight_format=fmt,
            rows=rows,
            top_k=top_k,
            intermediate_size=inter,
            group_size=gs,
            up_first=up_first,
            **gpt_oss_kw,
        )


_SWIGLU_FULL_FORMATS: dict[bool, tuple[tuple[MoEFormat, int], ...]] = {
    True: (("convrot_int8", 1), ("convrot_int8", 64), ("convrot_trellis", 1)),
    False: (
        ("convrot_int8", 1),
        ("convrot_int8", 8),
        ("convrot_int8", 64),
        ("convrot_trellis", 1),
        ("convrot_trellis", 64),
    ),
}
_SWIGLU_FULL_WIDE: dict[
    bool, tuple[tuple[int, int, Literal["swiglu", "gelu_tanh"], float | None, int], ...]
] = {
    True: ((130_816, 256, "swiglu", 7.0, 64), (131_056, 16, "swiglu", 7.0, 1)),
    False: (
        (130_816, 256, "swiglu", None, 1),
        (130_816, 256, "swiglu", 7.0, 64),
        (131_056, 16, "swiglu", 7.0, 1),
        (131_056, 16, "gelu_tanh", None, 1),
        (131_056, 16, "gelu_tanh", None, 64),
    ),
}


@pytest.mark.parametrize(
    ("target", "up_first"),
    [
        pytest.param(_SM80, False, id="sm80-gate-first"),
        pytest.param(_SM89, True, id="sm89-up-first"),
        pytest.param(_SM120, False, id="sm120-gate-first"),
        pytest.param(_SM120, True, id="sm120-up-first"),
        pytest.param(_GFX1201, False, marks=REQUIRES_LINUX_HIP, id="gfx1201-gate-first"),
        pytest.param(_GFX1201, True, marks=REQUIRES_LINUX_HIP, id="gfx1201-up-first"),
    ],
)
def test_offline_swiglu_clamped_and_wide_int8_compile(target: GPUTarget, up_first: bool) -> None:
    if target.arch in (120, "gfx1201"):
        format_cases, wide_cases = _SWIGLU_FULL_FORMATS[up_first], _SWIGLU_FULL_WIDE[up_first]
    elif target.arch == 80:
        format_cases, wide_cases = (("convrot_int8", 1),), ((131_056, 16, "swiglu", 7.0, 1),)
    else:
        format_cases, wide_cases = (("convrot_trellis", 1),), ((130_816, 256, "swiglu", 7.0, 64),)

    for weight_format, rows in format_cases:
        _compile_moe_and_assert_clean(
            target,
            fns=_ACTIVATE_KERNEL_FNS,
            weight_format=weight_format,
            rows=rows,
            top_k=4,
            up_first=up_first,
            gate_bound=7.0,
            up_bound=7.0,
        )
    for inter_size, gs, act, bound, rows in wide_cases:
        compiled = _compile_moe_and_assert_clean(
            target,
            fns=_ACTIVATE_KERNEL_FNS,
            rows=rows,
            top_k=2,
            intermediate_size=inter_size,
            group_size=gs,
            activation_fn=act,
            up_first=up_first if act == "swiglu" else False,
            gate_bound=bound,
            up_bound=bound,
        )
        assert "int8_activate_quant" in compiled
        assert ("int8_activate_quant_split" in compiled) == (rows == 1)

    if target.backend == "hip" and not up_first:
        _assert_keys(
            _compile_moe_and_assert_clean(
                target,
                fns=_ACTIVATE_KERNEL_FNS,
                weight_format="convrot_trellis",
                top_k=2,
                intermediate_size=14_336,
            ),
            {"int8_activate_quant", "int8_activate_quant_split"},
        )


_UNQUANTIZED_MOE_SHAPES = ((1, 256, 256), (32, 256, 256), (256, 256, 256), (256, 77, 35))
_UNQUANTIZED_PAIR_SHAPES = ((1, 256, 256), (256, 77, 35))


@pytest.mark.parametrize(
    ("target", "dtype", "shapes"),
    [
        pytest.param(_SM120, _BF16, _UNQUANTIZED_MOE_SHAPES, id="sm120-bf16"),
        pytest.param(_SM120, _FP16, _UNQUANTIZED_PAIR_SHAPES, id="sm120-fp16"),
        pytest.param(_SM120, _FP32, _UNQUANTIZED_PAIR_SHAPES, id="sm120-fp32"),
        pytest.param(_SM80, _BF16, ((256, 77, 35),), id="sm80-bf16"),
        pytest.param(_SM80, _FP32, ((1, 256, 256),), id="sm80-fp32"),
        pytest.param(_SM89, _FP16, ((32, 256, 256),), id="sm89-fp16"),
        *_amd_params(
            [
                (_BF16, _UNQUANTIZED_MOE_SHAPES),
                (_FP16, _UNQUANTIZED_PAIR_SHAPES),
                (_FP32, _UNQUANTIZED_PAIR_SHAPES),
            ],
            id_fn=lambda c: f"gfx1201-{str(c[0]).removeprefix('torch.')}",
        ),
    ],
)
def test_offline_unquantized_moe_compile_zero_spills(
    target: GPUTarget, dtype: torch.dtype, shapes: tuple[tuple[int, int, int], ...]
) -> None:
    with forbid_triton_driver():
        for rows, hidden, inter in shapes:
            _compile_moe_and_assert_clean(
                target,
                weight_format="unquantized",
                logical_dtype=dtype,
                rows=rows,
                top_k=4,
                num_slots=16,
                shape=(hidden, inter),
            )


def test_weighted_reduce_vec_k_schedule_and_offline_zero_spills() -> None:
    for top_k, vec_k in {0: 0, 1: 2, 2: 2, 3: 4, 4: 4, 5: 8, 8: 8, 9: 16, 16: 16, 17: 0}.items():
        assert moe_contracts.select_weighted_reduce_vec_k(top_k) == vec_k
    for top_k in (1, 8, 16, 17):
        for split_k in (1, 2):
            assert "weighted_reduce" in _trellis(
                _SM120, 1, top_k, slots=32, fns={_K_REDUCE}, split_k=split_k, accumulate=True
            )


@pytest.mark.parametrize(
    ("arch", "block_size", "rows"),
    arch_covering_params(
        [(64, 2), (64, 4), (128, 4), (128, 2), (256, 2), (256, 4)],
        primary=120,
        split=(80, 89),
        id_fn=lambda a, c: f"sm{a}-bs{c[0]}-m{c[1]}",
    ),
)
def test_nvidia_batched_sparse_variable_trellis_schedule_and_offline_zero_spills(
    arch: int, block_size: int, rows: int
) -> None:
    expect_pdl = arch >= 100
    compiled = _trellis(cuda_target(arch), rows, 4, slots=32, shape=(512, 512), bs=block_size)
    _assert_keys(
        compiled,
        {
            "bucket",
            "trellis_w8a8_gemv_up",
            "int8_activate_quant",
            "trellis_w8a8_gemv_down",
            "weighted_reduce",
        },
        {"trellis_w8a8_gemv_up_swiglu", "trellis_w8a8_gemv_down_fused"},
    )
    for key in ("trellis_w8a8_gemv_up", "trellis_w8a8_gemv_down"):
        _assert_sm12x_trellis_ptx(compiled[key], kind="gemv")
        _assert_nvidia_pdl(compiled[key], expected=expect_pdl, wait=True, launch=True)
    _assert_nvidia_pdl(compiled["bucket"], expected=expect_pdl, launch=True)
    _assert_nvidia_pdl(compiled["int8_activate_quant"], expected=expect_pdl, wait=True)
    _assert_nvidia_pdl(compiled["weighted_reduce"], expected=expect_pdl, wait=True)


@pytest.mark.parametrize("arch", [80, 89, 120])
def test_nvidia_bs256_bm4_down_split_load_occupancy_and_splitk_v2(arch: int) -> None:
    """Verify bs=256 dynamic bm=4 down_proj uses u32.cs (<=128r) and short-K bpr<=2 uses v2.u32."""

    def _assert_v2_only(ptx: str) -> None:
        assert "ld.global.cs.v2.u32" in ptx
        assert "ld.global.cs.u32" not in ptx

    gt = cuda_target(arch)
    for rows in (2, 4) if arch == 120 else (4,):
        compiled = _trellis(gt, rows, 4, slots=32, shape=(1024, 1024), fns={_K_NV_GEMV})
        _assert_v2_only(compiled["trellis_w8a8_gemv_up"].asm["ptx"])
        dn_k = compiled["trellis_w8a8_gemv_down"]
        assert "ld.global.cs.v2.u32" in dn_k.asm["ptx"]
        assert ("ld.global.cs.u32" in dn_k.asm["ptx"]) is (rows == 4)
        if rows == 4:
            _assert_nvidia_reg_cap(dn_k, 128, f"SM{arch} m4_dn_4r reg cliff")

    short_k_map: dict[int, tuple[tuple[int, int, int, int], ...]] = {
        120: (
            (256, 1, 48, 2),
            (256, 1, 48, 4),
            (256, 2, 64, 2),
            (256, 2, 64, 4),
            (128, 1, 48, 4),
            (128, 2, 48, 4),
        ),
        80: ((256, 1, 48, 4), (128, 2, 48, 2)),
        89: ((256, 2, 64, 4),),
    }
    for bs, bpr, max_regs, rows in short_k_map[arch]:
        dn_k = _trellis(
            gt, rows, 4, slots=32, shape=(max(512, bs * bpr), bs * bpr), bs=bs, fns={_K_NV_GEMV}
        )["trellis_w8a8_gemv_down"]
        assert dn_k.metadata.shared == 0
        if bs == 256:
            _assert_v2_only(dn_k.asm["ptx"])
        _assert_nvidia_reg_cap(dn_k, max_regs, f"SM{arch} bs={bs} bpr={bpr} rows={rows} reg cap")

    if arch in (80, 120):
        sk_dn = _trellis(gt, 4, 4, slots=32, shape=(1024, 1024), fns={_K_NV_GEMV}, split_k=2)[
            "trellis_w8a8_gemv_down"
        ]
        _assert_v2_only(sk_dn.asm["ptx"])
        _assert_nvidia_reg_cap(sk_dn, 128, f"SM{arch} m4_dn_4r splitk reg cliff")


@pytest.mark.parametrize(
    ("arch", "bs", "cases"),
    [
        (120, 64, ((2, False, False), (6, True, True), (9, True, True))),
        (120, 128, ((2, False, False), (6, True, True), (9, True, True))),
        (120, 256, ((2, False, False), (6, False, False), (6, True, True), (9, True, True))),
        (80, 64, ((2, False, False),)),
        (80, 128, ((6, True, True),)),
        (80, 256, ((9, False, False),)),
        (89, 64, ((6, True, True),)),
        (89, 128, ((9, False, False),)),
        (89, 256, ((2, False, False),)),
    ],
    ids=lambda x: f"sm{x}" if isinstance(x, int) else None,
)
def test_nvidia_m1_fused_down_tail_coop_schedule_and_offline_zero_spills(
    arch: int, bs: int, cases: tuple[tuple[int, bool, bool], ...]
) -> None:
    """Verify M=1 fused-down cooperative-tail zero-spill offline builds on primary NVIDIA ISAs."""
    gt = cuda_target(arch)
    for tail_top_k, has_sm, acc in cases:
        compiled = _trellis(
            gt,
            1,
            tail_top_k,
            slots=16,
            shape=(512, 512),
            bs=bs,
            fns={_K_NV_DOWN_FUSED},
            has_slot_map=has_sm,
            accumulate=acc,
        )
        _assert_sm12x_trellis_ptx(compiled["trellis_w8a8_gemv_down_fused"], kind="down_fused")


@pytest.mark.parametrize("arch", [80, 89, 120])
def test_nvidia_trellis_midbatch_avgm_dispatch_and_offline_zero_spills(arch: int) -> None:
    gt = cuda_target(arch)
    accel = AcceleratorTarget.from_compiler_target(gt)
    arch_cfg = nv_backend.resolve_arch_tuning(accel)
    assert arch_cfg is not None
    max_m = arch_cfg.trellis_gemv_max_avg_m.limit
    if arch == 120:
        for rows, top_k, slots, bs, exp_batched in (
            (1, 8, 256, 256, False),
            (16, 8, 4, 256, False),
            (16, 64, 1, 256, False),
            (16, 8, 4, 32, False),
            (2, 513, 1024, 256, False),
            (200, 8, 2048, 256, False),
            *((32 * max_m, 8, 256, bs, True) for bs in (64, 128, 256)),
            *((32 * max_m + 1, 8, 256, bs, False) for bs in (64, 128, 256)),
            (33, 4, 256, 256, True),
        ):
            plan = _plan_trellis_moe(
                nv_backend.BACKEND,
                accel,
                rows=rows,
                top_k=top_k,
                num_slots=slots,
                shape=(512, 512),
                block_size=bs,
            )
            is_batched = (
                plan.kind == "w8a8_decode"
                and plan.decode_plan is not None
                and plan.decode_plan.batched
            )
            assert is_batched is exp_batched

    for rows, num_slots in {
        120: ((24, 256), (16 * max_m, 128), (32, 256)),
        80: ((24, 256),),
        89: ((16 * max_m, 128),),
    }[arch]:
        compiled = _trellis(
            gt, rows, 8, slots=num_slots, shape=(512, 512), fns={_K_NV_GEMV, _K_BUCKET}
        )
        _assert_keys(
            compiled,
            {"trellis_w8a8_gemv_up", "trellis_w8a8_gemv_down", "bucket"},
            _TRELLIS_GLUON_KEYS,
        )
    for rows, hint in {
        120: ((16 * (max_m + 1), 0), (16, 16)),
        80: ((16 * (max_m + 1), 0),),
        89: (),
    }[arch]:
        compiled_pf = _trellis(
            gt, rows, 8, slots=128, shape=(512, 512), fns={_K_NV_GEMM}, active_slots_hint=hint
        )
        _assert_keys(
            compiled_pf, _TRELLIS_GLUON_KEYS, {"trellis_w8a8_gemv_up", "trellis_w8a8_gemv_down"}
        )


_NV_INT8_DECODE_CASES = (
    (1, 8, 128, 1, False, 4096, 1536),
    (1, 8, 128, 1, True, 2048, 768),
    (1, 8, 128, 2, False, 4096, 768),
    (4, 8, 128, 1, False, 4096, 1536),
    (64, 8, 128, 1, False, 4096, 1536),
    (128, 8, 256, 1, True, 4096, 1536),
)


@pytest.mark.parametrize(
    ("target", "decode_cases", "narrow_cases", "exclusion_cases"),
    [
        pytest.param(
            _SM120,
            _NV_INT8_DECODE_CASES,
            ((512, 512, 64, ".v4.b32"), (256, 256, 64, ".v2.b32"), (144, 112, 16, None)),
            ((8, 2, 1), (32, 2, 4), (128, 8, 128), (256, 8, 64), (1024, 8, 64)),
            id="sm120",
        ),
        pytest.param(
            _SM80,
            (_NV_INT8_DECODE_CASES[0], _NV_INT8_DECODE_CASES[2], _NV_INT8_DECODE_CASES[3]),
            ((256, 256, 64, ".v2.b32"),),
            ((8, 2, 1),),
            id="sm80",
        ),
        pytest.param(
            _SM89, (_NV_INT8_DECODE_CASES[1], _NV_INT8_DECODE_CASES[4]), (), (), id="sm89"
        ),
    ],
)
def test_offline_nvidia_int8_dp4a_gemv_matrix_and_exclusions(
    target: GPUTarget,
    decode_cases: tuple[tuple[int, int, int, int, bool, int, int], ...],
    narrow_cases: tuple[tuple[int, int, int, str | None], ...],
    exclusion_cases: tuple[tuple[int, int, int], ...],
) -> None:
    """Verify SM80-SM121 ConvRot INT8 dp4a GEMV compiles spill-free with 128-bit loads."""
    for rows, top_k, num_slots, split_k, acc, hidden, inter in decode_cases:
        compiled = _compile_nvidia_and_assert_clean(
            target,
            fns={_K_INT8_GEMV, _K_INT8_DOWN_FUSED, _K_BUCKET},
            rows=rows,
            top_k=top_k,
            num_slots=num_slots,
            shape=(hidden, inter),
            split_k=split_k,
            accumulate=acc,
        )
        is_unbatched = rows == 1 or (rows * (rows - 1) * top_k * top_k < 8 * num_slots)
        expect_fused = split_k == 1 and is_unbatched
        down_key = "int8_gemv_down_fused" if expect_fused else "int8_gemv_down"
        other_down = "int8_gemv_down" if expect_fused else "int8_gemv_down_fused"
        _assert_keys(
            compiled,
            {"int8_gemv_up", down_key, "int8_activate_quant", "weighted_reduce"},
            {other_down},
        )
        assert ".v4.b32" in compiled["int8_gemv_up"].asm["ptx"]
        assert ".v4.b32" in compiled[down_key].asm["ptx"]
        assert ("bucket" in compiled) is (not is_unbatched)

    for hidden, inter, gs, expect_vec in narrow_cases:
        narrow = _compile_nvidia_and_assert_clean(
            target,
            fns={_K_INT8_GEMV, _K_INT8_DOWN_FUSED},
            logical_dtype=_FP16,
            top_k=4,
            num_slots=16,
            shape=(hidden, inter),
            group_size=gs,
        )
        _assert_keys(narrow, {"int8_gemv_up", "int8_gemv_down_fused"})
        if expect_vec is not None:
            assert expect_vec in narrow["int8_gemv_up"].asm["ptx"]
            assert expect_vec in narrow["int8_gemv_down_fused"].asm["ptx"]

    tier_hashes: list[str] = []
    for rows, top_k, num_slots in exclusion_cases:
        excluded = _compile_nvidia_and_assert_clean(
            target,
            mma=True,
            fns={_K_INT8_GROUPED},
            rows=rows,
            top_k=top_k,
            num_slots=num_slots,
            shape=(512, 512),
        )
        assert not any(k.startswith("int8_gemv") for k in excluded)
        _assert_keys(excluded, {"int8_grouped_up", "int8_grouped_down"})
        if rows in (8, 256, 1024):
            tier_hashes.append(excluded["int8_grouped_up"].hash)
    if target.arch == 120:
        assert len(set(tier_hashes)) == 3


_UP_SWIGLU_FULL_VARIANTS = (
    (2, _BF16, False, False, False),
    (3, _FP16, True, True, True),
    (1, _FP32, True, False, False),
)


@pytest.mark.parametrize(
    ("arch", "bs", "variant_cases"),
    [
        (120, 64, _UP_SWIGLU_FULL_VARIANTS),
        (120, 128, _UP_SWIGLU_FULL_VARIANTS),
        (120, 256, _UP_SWIGLU_FULL_VARIANTS),
        (80, 64, (_UP_SWIGLU_FULL_VARIANTS[0],)),
        (80, 128, (_UP_SWIGLU_FULL_VARIANTS[1],)),
        (80, 256, (_UP_SWIGLU_FULL_VARIANTS[0],)),
        (89, 64, (_UP_SWIGLU_FULL_VARIANTS[1],)),
        (89, 128, (_UP_SWIGLU_FULL_VARIANTS[0],)),
        (89, 256, (_UP_SWIGLU_FULL_VARIANTS[1],)),
    ],
    ids=lambda x: f"sm{x}" if isinstance(x, int) else None,
)
def test_nvidia_m1_fused_up_swiglu_schedule_and_offline_zero_spills(
    arch: int, bs: int, variant_cases: tuple[tuple[int, torch.dtype, bool, bool, bool], ...]
) -> None:
    """Verify M=1 fused SwiGLU up_proj 0-spill / 0-SMEM builds on primary NVIDIA ISAs."""
    gt, expect_pdl = cuda_target(arch), arch >= 100
    for hidden_mult, dtype, has_sm, up_first, clamped in variant_cases:
        compiled = _trellis(
            gt,
            1,
            9,
            slots=16,
            shape=(hidden_mult * bs, bs),
            bs=bs,
            dtype=dtype,
            fns={_K_NV_UP_SWIGLU, _K_ACT_QUANT, _K_NV_DOWN_FUSED},
            up_first=up_first,
            has_slot_map=has_sm,
            gate_bound=7.0 if clamped else None,
            up_bound=7.0 if clamped else None,
            gate_alpha=1.25 if clamped else None,
            up_bias=0.5 if clamped else None,
        )
        _assert_keys(compiled, {"trellis_w8a8_gemv_up_swiglu"}, {"trellis_w8a8_gemv_up"})
        up_k = compiled["trellis_w8a8_gemv_up_swiglu"]
        _assert_sm12x_trellis_ptx(up_k, kind="gemv")
        _assert_nvidia_pdl(up_k, expected=expect_pdl, wait=True, launch=True)
        _assert_nvidia_pdl(
            compiled["int8_activate_quant"], expected=expect_pdl, wait=True, launch=True
        )
        _assert_nvidia_pdl(compiled["trellis_w8a8_gemv_down_fused"], expected=expect_pdl, wait=True)

    if bs == 256:
        if arch == 120:
            _assert_keys(
                _trellis(
                    gt,
                    1,
                    4,
                    slots=16,
                    shape=(512, 256),
                    activation_fn="gelu_tanh",
                    fns=set(),
                    clean=False,
                ),
                {"trellis_w8a8_gemv_up"},
                {"trellis_w8a8_gemv_up_swiglu"},
            )
        if arch in (80, 120):
            ck = _trellis(
                gt,
                1,
                70_000,
                slots=16,
                shape=(2048, 512),
                fns={_K_NV_UP_SWIGLU},
                up_first=True,
                gate_bound=6.0,
                up_bound=6.0,
                gate_alpha=1.5,
                up_bias=0.25,
            )["trellis_w8a8_gemv_up_swiglu"]
            _assert_sm12x_trellis_ptx(ck, kind="gemv")


def test_offline_rdna4_trellis_policy_and_wave_cliff_dodger() -> None:
    """Verify pure-Python RDNA4 Trellis decode/batched/coop/rpw policies and wave-cliff dodgers."""
    targets = tuple(AcceleratorTarget.from_compiler_target(t) for t in (_GFX1200, _GFX1201))
    gfx1201_t = targets[1]

    # 1. Cooperative down_fused eligibility boundaries.
    coop_false = ((2, 256, 512), (3, 256, 512), (9, 128, 256), (9, 64, 256), (9, 256, 1024))
    coop_true = (
        (4, 256, 256),
        (5, 256, 512),
        (6, 256, 768),
        (7, 256, 512),
        (8, 256, 512),
        (9, 256, 512),
        (10, 256, 256),
    )
    for expect_coop, group in ((False, coop_false), (True, coop_true)):
        for top_k, bs, inter_b in group:
            dp, _, _ = _plan_amd_decode(
                gfx1201_t, rows=1, top_k=top_k, num_slots=16, shape=(2048, inter_b), block_size=bs
            )
            assert dp.use_fused_down is True
            assert isinstance(dp.launch_fused_down, partial)
            assert dp.launch_fused_down.keywords["spec"].use_coop is expect_coop

    # 2. Fused up_proj+SwiGLU, 1-input m1_up_lds rpw, & batched multi-warp policy on gfx1200/1201.
    up_cases: tuple[
        tuple[int, int, int, int, Literal["swiglu", "gelu_tanh", "relu2"], bool, str], ...
    ] = (
        *((1, 16, 256, h, "swiglu", True, "1w") for h in (768, 1024, 1536, 2048, 3072, 4096)),
        *((1, 16, 256, h, "relu2", False, "m1_up_lds") for h in (768, 1536, 4096)),
        (1, 16, 256, 2048, "gelu_tanh", False, "m1_up_lds"),
        *((1, 16, 256, h, act, False, "1w") for h in (512, 5120) for act in ("relu2", "swiglu")),
        *((1, 16, 128, 2048, act, False, "1w") for act in ("swiglu", "relu2")),
        (2, 16, 256, 2048, "swiglu", False, "batched_lds"),
        (4, 12, 256, 2048, "swiglu", False, "batched_lds"),
    )
    lds_short = (
        ((2,), 2048, 256),
        ((3, 5), 2048, 512),
        ((8,), 1024, 768),
        ((4, 8), 4096, 512),
        ((4, 8), 1280, 512),
        ((4,), 1536, 512),
        ((8,), 2560, 512),
    )
    batched_cases = (
        *((rs, h, i, 256, "batched_lds", "batched_short") for rs, h, i in lds_short),
        ((4, 8), 3072, 1024, 256, "batched_lds", "batched_lds"),
        ((4, 8), 5120, 512, 256, "batched_general", "batched_short"),
        ((4,), 512, 256, 128, "batched_general", "batched_general"),
        ((2,), 512, 256, 64, "batched_general", "batched_general"),
        ((4, 8), 256, 128, 32, "1w", "1w"),
    )
    for target in targets:
        for rows, slots, bs, hidden, act_fn, exp_fused, exp_up in up_cases:
            dp, up_s, _ = _plan_amd_decode(
                target,
                rows=rows,
                top_k=6,
                num_slots=slots,
                shape=(hidden, 256),
                block_size=bs,
                activation_fn=act_fn,
            )
            assert (dp.use_fused_up_swiglu, up_s.kind) == (exp_fused, exp_up)
        mid_top_k = 4 if target.architecture == "gfx1200" else 10
        for inter, top_k, align8, exp_kind, exp_bn in (
            (256, 2, True, "m1_up_lds", 4),
            (256, mid_top_k, True, "m1_up_lds", 8),
            (512, 10, True, "m1_up_lds", 16),
            (512, 10, False, "1w", 1),
        ):
            _, up_s, _ = _plan_amd_decode(
                target,
                rows=1,
                top_k=top_k,
                num_slots=16,
                shape=(768, inter),
                activation_fn="relu2",
                up_qdata_align8=align8,
            )
            assert (up_s.kind, up_s.block_n) == (exp_kind, exp_bn)
        for rows_seq, hidden, inter, bs, exp_up, exp_dn in batched_cases:
            for rows in rows_seq:
                exp_bm = triton.next_power_of_2(rows)
                dp, up_s, dn_s = _plan_amd_decode(
                    target, rows=rows, top_k=9, num_slots=64, shape=(hidden, inter), block_size=bs
                )
                assert (
                    dp.batched,
                    dp.use_fused_up_swiglu,
                    dp.use_fused_down,
                    dp.bucket_block_m,
                ) == (True, False, False, exp_bm)
                assert (up_s.block_m, dn_s.block_m, up_s.kind, dn_s.kind) == (
                    exp_bm,
                    exp_bm,
                    exp_up,
                    exp_dn,
                )
                for spec in (up_s, dn_s):
                    if spec.kind == "batched_general":
                        assert (spec.num_warps, spec.block_n) == (4, 4)

    # 3. 1-D (up_swiglu/m1_up_lds) and 2-D (batched) wave-cliff dodgers avoid [2033..2048] mod 2048.
    for inter_size, num_pairs in ((512, 6), (512, 8), (512, 9), (512, 10), (256, 8), (2048, 1)):
        dp, _, _ = _plan_amd_decode(
            gfx1201_t,
            rows=1,
            top_k=num_pairs,
            num_slots=16,
            shape=(2048, inter_size),
            block_size=256,
            activation_fn="swiglu",
        )
        assert isinstance(dp.launch_fused_up, partial)
        gn = dp.launch_fused_up.keywords["spec"].grid_n
        _assert_avoids_rdna4_wave_cliff(
            gn,
            triton.cdiv(inter_size, 4),
            (gn * 4 * num_pairs, gn * 4),
            f"swiglu I={inter_size} P={num_pairs}",
        )
    for inter_size, num_pairs, exp_cta_n in (
        (256, 2, 4),
        (256, 8, 8),
        (512, 6, 8),
        (2048, 1, 8),
        (512, 8, 16),
        (512, 9, 16),
        (512, 10, 16),
        (2048, 2, 16),
    ):
        _, up_s, _ = _plan_amd_decode(
            gfx1201_t,
            rows=1,
            top_k=num_pairs,
            num_slots=16,
            shape=(2048, inter_size),
            block_size=256,
            activation_fn="relu2",
        )
        assert (up_s.kind, up_s.block_n) == ("m1_up_lds", exp_cta_n)
        gn = up_s.grid_n
        _assert_avoids_rdna4_wave_cliff(
            gn,
            triton.cdiv(inter_size, exp_cta_n),
            (gn * 4 * num_pairs, gn * 4),
            f"m1_up_lds cta_n={exp_cta_n} I={inter_size} P={num_pairs}",
        )
    for rows, top_k, slots, shape, is_down, out_f, bn, tiles, nw in (
        (2, 9, 18, (2048, 512), False, 1024, 8, 18, 8),
        (3, 9, 27, (2048, 512), False, 1024, 8, 27, 8),
        (2, 9, 18, (2048, 256), False, 512, 8, 18, 8),
        (8, 9, 72, (2048, 256), False, 512, 8, 72, 8),
        (2, 9, 18, (2048, 512), True, 2048, 16, 18, 4),
        (4, 9, 36, (2048, 512), True, 2048, 16, 36, 4),
        (8, 9, 72, (2048, 512), True, 2048, 16, 72, 4),
    ):
        _, up_s, dn_s = _plan_amd_decode(
            gfx1201_t, rows=rows, top_k=top_k, num_slots=slots, shape=shape, block_size=256
        )
        spec = dn_s if is_down else up_s
        assert (spec.block_n, spec.num_warps) == (bn, nw)
        gn = spec.grid_n
        _assert_avoids_rdna4_wave_cliff(
            gn,
            triton.cdiv(out_f, bn),
            (gn * tiles * nw, gn * nw),
            f"out={out_f} bn={bn} tiles={tiles}",
        )


@REQUIRES_LINUX_HIP
@pytest.mark.parametrize(("inter_size", "max_vgprs"), [(256, 64), (512, 64), (768, 84)])
def test_offline_rdna4_trellis_down_fused_coop_dispatch_and_zero_spills(
    inter_size: int, max_vgprs: int
) -> None:
    """Verify RDNA4 cooperative down_fused compile dispatch, 0 spills, and VGPR budgets."""
    if inter_size == 256:
        for tk, inter_c in ((3, 512), (9, 1024)):
            down_k = _trellis(
                _GFX1201,
                1,
                tk,
                slots=16,
                shape=(2048, inter_c),
                fns={_K_AMD_DOWN_FUSED, _K_AMD_DOWN_COOP},
            )["trellis_int8_gemv_down_fused"]
            assert down_k.metadata.name == _K_AMD_DOWN_FUSED
            _assert_amd_trellis_compiled_kernels(
                {"trellis_int8_gemv_down_fused": down_k}, "gfx1201"
            )

    variants = (
        ((False, False, _BF16), (True, True, _BF16), (False, False, _FP16), (True, True, _FP32))
        if inter_size == 512
        else ((False, False, _BF16), (True, True, _FP32))
    )
    for has_sm, acc, dtype in variants:
        compiled = _trellis(
            _GFX1201,
            1,
            9,
            slots=16,
            shape=(2048, inter_size),
            dtype=dtype,
            fns={_K_AMD_DOWN_COOP},
            has_slot_map=has_sm,
            accumulate=acc,
        )
        assert compiled["trellis_int8_gemv_down_fused"].metadata.name == _K_AMD_DOWN_COOP
        _assert_amd_trellis_compiled_kernels(
            compiled, "gfx1201", vgpr_caps={"trellis_int8_gemv_down_fused": max_vgprs}
        )


@REQUIRES_LINUX_HIP
def test_offline_rdna4_trellis_m1_up_lds_swiglu_1input_and_wave32_act_quant() -> None:
    """Verify RDNA4 M=1 up_lds (SwiGLU + 1-input), wave32 activate_quant, and exclusions."""
    # 1. Fused SwiGLU up_proj across bpr=3..16, dtypes, clamped/affine, top_k=70k, & wave32 act_q.
    for hidden, inter, max_vgprs, dtype, has_sm, up_first, clamped, top_k in (
        (768, 512, 64, _BF16, True, False, False, 10),
        (1024, 256, 64, _BF16, False, False, False, 9),
        (1536, 512, 64, _BF16, True, True, False, 8),
        (2048, 512, 64, _BF16, True, False, False, 9),
        (2048, 512, 64, _FP16, True, True, True, 70_000),
        (3072, 512, 84, _FP32, False, True, False, 8),
        (4096, 512, 84, _BF16, True, False, True, 6),
    ):
        compiled = _trellis(
            _GFX1201,
            1,
            top_k,
            slots=16,
            shape=(hidden, inter),
            dtype=dtype,
            fns={_K_AMD_UP_LDS, _K_ACT_QUANT},
            up_first=up_first,
            has_slot_map=has_sm,
            gate_bound=6.0 if clamped else None,
            up_bound=7.0 if clamped else None,
            gate_alpha=1.25 if clamped else None,
            up_bias=0.5 if clamped else None,
        )
        _assert_rdna4_up_lds_compiled(compiled, "trellis_int8_gemv_up_swiglu", max_vgprs=max_vgprs)
        act_k = compiled["int8_activate_quant"]
        assert "ds_bpermute_b32" in act_k.asm["amdgcn"]
        assert act_k.metadata.shared <= 64
        assert_lds_only_fences(act_k.asm["amdgcn"], context="gfx1201 int8_activate_quant")

    # 2. Exclusions: 1-input uses 4-warp up_lds; split_k>1 stays on 1w dot4_gemv.
    for act_fn, split_k, exp_up_name in (
        ("gelu_tanh", 1, _K_AMD_UP_LDS),
        ("relu2", 2, _K_AMD_DOT4_GEMV),
        ("swiglu", 2, _K_AMD_DOT4_GEMV),
    ):
        compiled_ex = _trellis(
            _GFX1201,
            1,
            8,
            slots=16,
            shape=(2048, 512),
            fns={_K_AMD_UP_LDS, _K_AMD_DOT4_GEMV},
            activation_fn=act_fn,
            split_k=split_k,
        )
        _assert_keys(compiled_ex, {"trellis_int8_gemv_up"}, {"trellis_int8_gemv_up_swiglu"})
        assert compiled_ex["trellis_int8_gemv_up"].metadata.name == exp_up_name
        _assert_amd_trellis_compiled_kernels(compiled_ex, "gfx1201")

    # 3. 1-input M=1 4-warp LDS up_proj across bpr=3..16, softcap, uniform/var, LDS, & VGPR caps.
    for hidden, inter, top_k, act_fn, softcap, dtype, has_sm, has_ro, exp_lds, max_vgprs in (
        (768, 256, 2, "relu2", None, _BF16, False, True, 1024, 64),
        (768, 256, 10, "relu2", 16.0, _BF16, True, True, 1024, 64),
        (768, 512, 10, "relu2", 16.0, _BF16, True, False, 1024, 64),
        (1024, 512, 8, "gelu_tanh", 16.0, _FP16, True, True, 1024, 64),
        (1536, 768, 8, "relu2", 16.0, _BF16, False, True, 2048, 64),
        (2048, 512, 70_000, "gelu_tanh", None, _FP16, True, True, 2048, 64),
        (3072, 768, 8, "relu2", None, _FP32, False, True, 4096, 64),
        (4096, 768, 8, "relu2", 16.0, _BF16, True, False, 4096, 84),
    ):
        compiled_u = _trellis(
            _GFX1201,
            1,
            top_k,
            slots=16,
            shape=(hidden, inter),
            dtype=dtype,
            fns={_K_AMD_UP_LDS},
            activation_fn=act_fn,
            input_softcap=softcap,
            has_slot_map=has_sm,
            has_row_offsets=has_ro,
        )
        _assert_rdna4_up_lds_compiled(
            compiled_u, "trellis_int8_gemv_up", max_vgprs=max_vgprs, exp_lds=exp_lds
        )


_RDNA4_BATCHED_MULTIWARP_CASES = [
    ("bm2-h2048-i256-bf16", (2, 2048, 256, 256, 1, _BF16, 4096, 512, 64, 64)),
    ("bm4-h2048-i512-bf16", (4, 2048, 512, 256, 1, _BF16, 8192, 512, 64, 64)),
    ("bm8-h2048-i512-bf16", (6, 2048, 512, 256, 1, _BF16, 16384, 1024, 64, 64)),
    ("bm4-h1024-i768-fp16", (4, 1024, 768, 256, 1, _FP16, 4096, 512, 64, 64)),
    ("bm8-h1024-i768-fp16", (8, 1024, 768, 256, 1, _FP16, 8192, 1024, 64, 88)),
    ("bm4-h3072-i1024-fp32", (4, 3072, 1024, 256, 1, _FP32, 16384, 4096, 64, 64)),
    ("bm8-h3072-i1024-fp32", (8, 3072, 1024, 256, 1, _FP32, 16384, 8192, 72, 64)),
    ("bm2-h4096-i512-bf16", (2, 4096, 512, 256, 1, _BF16, 8192, 512, 96, 64)),
    ("bm8-h4096-i512-bf16", (8, 4096, 512, 256, 1, _BF16, 16384, 1024, 72, 64)),
    ("bm4-h512-i256-short", (4, 512, 256, 256, 1, _FP16, 512, 512, 64, 64)),
    ("bm4-h1280-nonpow2", (4, 1280, 512, 256, 1, _FP16, 8192, 512, 64, 64)),
    ("bm8-h2560-nonpow2", (8, 2560, 512, 256, 1, _BF16, 16384, 1024, 64, 64)),
    ("bm4-h5120-general", (4, 5120, 512, 256, 1, _BF16, 0, 512, 64, 64)),
    ("bm8-h1280-sk2", (8, 1280, 512, 256, 2, _BF16, 4, 0, 64, 64)),
    ("bm8-bs128-general", (8, 512, 256, 128, 1, _BF16, 0, 0, 64, 64)),
    ("bm4-bs64-fp32", (4, 512, 256, 64, 1, _FP32, 0, 0, 64, 64)),
]


@REQUIRES_LINUX_HIP
@pytest.mark.parametrize(
    "case", [pytest.param(spec, id=cid) for cid, spec in _RDNA4_BATCHED_MULTIWARP_CASES]
)
def test_offline_rdna4_trellis_batched_multiwarp_zero_spills(
    case: tuple[int, int, int, int, int, torch.dtype, int, int, int, int],
) -> None:
    """Verify RDNA4 batched multi-warp 0-spill gfx1201 builds, exact LDS, and VGPR caps."""
    rows, hidden, inter, bs, split_k, dtype, exp_up_sh, exp_dn_sh, max_up_v, max_dn_v = case
    compiled = _trellis(
        _GFX1201,
        rows,
        9,
        shape=(hidden, inter),
        bs=bs,
        dtype=dtype,
        fns={_K_AMD_BATCHED},
        split_k=split_k,
    )
    for key in ("trellis_int8_gemv_up", "trellis_int8_gemv_down"):
        assert compiled[key].metadata.name == _K_AMD_BATCHED
    _assert_amd_trellis_compiled_kernels(
        compiled,
        "gfx1201",
        max_sgpr_spills=0,
        expected_shared={"trellis_int8_gemv_up": exp_up_sh, "trellis_int8_gemv_down": exp_dn_sh},
        vgpr_caps={"trellis_int8_gemv_up": max_up_v, "trellis_int8_gemv_down": max_dn_v},
        split_k=split_k,
    )


@REQUIRES_LINUX_HIP
def test_offline_rdna4_trellis_batched_1w_fallback_and_uniform_occupancy() -> None:
    """Verify 1w fallback (bs=32) at bm=8 and native uniform MoE VGPR/SGPR budgets on gfx1201."""
    for split_k in (1, 2):
        compiled_1w = _trellis(
            _GFX1201, 8, 9, shape=(256, 128), bs=32, fns={_K_AMD_DOT4_GEMV}, split_k=split_k
        )
        for key in ("trellis_int8_gemv_up", "trellis_int8_gemv_down"):
            assert compiled_1w[key].metadata.name == _K_AMD_DOT4_GEMV
        _assert_amd_trellis_compiled_kernels(compiled_1w, "gfx1201", max_sgpr_spills=0)

    for rows, has_sm, acc, exp_down in (
        (1, True, True, _K_AMD_DOWN_COOP),
        (8, False, False, _K_AMD_BATCHED),
    ):
        compiled = _trellis(
            _GFX1201,
            rows,
            8,
            shape=(2048, 512),
            fns={_K_AMD_UP_LDS, _K_AMD_DOWN_COOP, _K_AMD_BATCHED},
            has_slot_map=has_sm,
            accumulate=acc,
            has_row_offsets=False,
        )
        down_key = (
            "trellis_int8_gemv_down_fused" if "down_fused" in exp_down else "trellis_int8_gemv_down"
        )
        assert compiled[down_key].metadata.name == exp_down
        _assert_amd_trellis_compiled_kernels(
            compiled,
            "gfx1201",
            max_sgpr_spills=0,
            vgpr_caps={
                "trellis_int8_gemv_up": 64,
                "trellis_int8_gemv_up_swiglu": 64,
                down_key: 64,
            },
        )


@pytest.mark.parametrize(
    ("target", "weight_format", "rows", "top_k", "hidden_size"),
    [
        pytest.param(_SM86, "convrot_int8", 1, 4, 512, id="sm86-int8-m1"),
        pytest.param(_SM86, "convrot_trellis", 1, 8, 2048, id="sm86-trellis-m1"),
        pytest.param(_SM86, "convrot_trellis", 64, 4, 512, id="sm86-trellis-prefill"),
        pytest.param(_SM121, "convrot_trellis", 1, 8, 2048, id="sm121-trellis-m1"),
        pytest.param(_SM121, "convrot_trellis", 64, 4, 512, id="sm121-trellis-prefill"),
        pytest.param(_SM121, "unquantized", 32, 4, 512, id="sm121-unquantized-m32"),
        *_amd_params(
            [
                ("convrot_int8", 1, 4, 512),
                ("convrot_trellis", 1, 8, 2048),
                ("convrot_trellis", 64, 4, 512),
            ],
            target=_GFX1200,
            id_fn=lambda c: (
                f"gfx1200-{c[0].removeprefix('convrot_')}-{'prefill' if c[1] == 64 else 'm1'}"
            ),
        ),
    ],
)
def test_offline_secondary_isa_smoke_canaries(
    target: GPUTarget, weight_format: AllMoEFormat, rows: int, top_k: int, hidden_size: int
) -> None:
    """Smoke-check identical/alias ISAs (sm86, sm121, gfx1200) across all MoE formats."""
    compiled = _compile_moe_and_assert_clean(
        target,
        mma=weight_format != "unquantized",
        max_sgpr_spills=0 if weight_format == "convrot_trellis" else None,
        weight_format=weight_format,
        rows=rows,
        top_k=top_k,
        num_slots=16,
        shape=(hidden_size, 512),
    )
    if weight_format == "convrot_trellis" and target.backend == "hip":
        if rows == 1:
            assert compiled["trellis_int8_gemv_up_swiglu"].metadata.name == _K_AMD_UP_LDS
            assert compiled["trellis_int8_gemv_down_fused"].metadata.name == _K_AMD_DOWN_COOP
        else:
            _assert_keys(compiled, _TRELLIS_GLUON_KEYS)
    elif weight_format == "convrot_trellis" and rows == 64:
        _assert_keys(compiled, _TRELLIS_GLUON_KEYS)


_UNIFORM_ROW_OFFSET_CASES = [
    ((1, 4, 16, 1024, 512, 256),),
    ((4, 2, 16, 1024, 512, 256),),
    ((64, 4, 8, 1024, 512, 256),),
    ((1, 2, 16, 512, 256, 128),),
]


@pytest.mark.parametrize(
    ("target", "spec"),
    _nv_amd_params(
        _UNIFORM_ROW_OFFSET_CASES,
        split=(),
        canaries=[(_SM80, _UNIFORM_ROW_OFFSET_CASES[0]), (_SM80, _UNIFORM_ROW_OFFSET_CASES[2])],
        id_fn=lambda t, c: f"{_target_id(t)}-m{c[0][0]}-bs{c[0][5]}",
    ),
)
def test_offline_trellis_moe_uniform_has_row_offsets_false_zero_spills(
    target: GPUTarget, spec: tuple[int, int, int, int, int, int]
) -> None:
    """Verify native 3-D uniform Trellis MoE (has_row_offsets=False) compiles spill-free."""
    rows, top_k, num_slots, hidden, inter, bs = spec
    _compile_moe_and_assert_clean(
        target,
        fns=_TRELLIS_KERNEL_FNS,
        max_sgpr_spills=0,
        weight_format="convrot_trellis",
        rows=rows,
        top_k=top_k,
        num_slots=num_slots,
        shape=(hidden, inter),
        block_size=bs,
        has_row_offsets=False,
    )


_RELU2_SOFTCAP_CASES: list[tuple[Literal["relu2", "gelu_tanh"], float | None]] = [
    ("relu2", None),
    ("relu2", 16.0),
    ("gelu_tanh", 16.0),
]
_RELU2_SOFTCAP_FORMAT_ROWS: dict[tuple[str, bool], tuple[tuple[AllMoEFormat, int], ...]] = {
    ("relu2", True): (
        ("unquantized", 1),
        ("unquantized", 64),
        ("convrot_int8", 1),
        ("convrot_int8", 64),
        ("convrot_trellis", 1),
        ("convrot_trellis", 64),
    ),
    ("relu2", False): (("unquantized", 1), ("convrot_int8", 1), ("convrot_trellis", 1)),
    ("gelu_tanh", True): (("unquantized", 64), ("convrot_int8", 1), ("convrot_trellis", 64)),
}


@pytest.mark.parametrize(
    ("target", "activation_fn", "input_softcap"),
    _nv_amd_params(
        _RELU2_SOFTCAP_CASES,
        split=(),
        canaries=[(_SM80, ("relu2", 16.0))],
        id_fn=lambda t, c: f"{_target_id(t)}-{c[0]}-sc{c[1]}",
    ),
)
def test_offline_moe_relu2_and_input_softcap_zero_spills_and_cache_reuse(
    target: GPUTarget, activation_fn: Literal["relu2", "gelu_tanh"], input_softcap: float | None
) -> None:
    """Verify relu2 + input_softcap compile spill-free across targets and reuse hashes."""
    format_rows: tuple[tuple[AllMoEFormat, int], ...] = (
        _RELU2_SOFTCAP_FORMAT_ROWS[(activation_fn, input_softcap is not None)]
        if target.arch in (120, "gfx1201")
        else (("unquantized", 1), ("convrot_int8", 64), ("convrot_trellis", 1))
    )
    for weight_format, rows in format_rows:
        kw: dict[str, Any] = {
            "weight_format": weight_format,
            "rows": rows,
            "top_k": 4,
            "num_slots": 8,
            "hidden_size": 512,
            "intermediate_size": 512,
            "activation_fn": activation_fn,
        }
        compiled = _compile_moe_and_assert_clean(
            target, fns=_ACTIVATE_KERNEL_FNS, input_softcap=input_softcap, **kw
        )
        if target.backend == "hip":
            for kernel in compiled.values():
                if not isinstance(kernel, SkippedKernel):
                    if input_softcap is None:
                        assert "ocml_tanh" not in kernel.asm.get("llir", "")
                    else:
                        assert "s_swappc" not in kernel.asm.get("amdgcn", "")
        if input_softcap is not None and rows == 1 and str(target.arch) in ("120", "gfx1201"):
            compiled_other = compile_moe_kernels(
                target, input_softcap=30.0, compiler=only_compile_fns(_ACTIVATE_KERNEL_FNS), **kw
            )
            assert {k: v.hash for k, v in compiled.items()} == {
                k: v.hash for k, v in compiled_other.items()
            }
