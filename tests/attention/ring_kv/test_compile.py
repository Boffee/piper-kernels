"""Offline 7-target zero-spill compilation tests for ``ring_kv_attention``."""

from __future__ import annotations

import functools
import sys

import pytest
import torch
from _compile_matrix import arch_covering_params
from _compile_resources import (
    assert_lds_only_fences,
    assert_warp32_lane_layout,
    compile_and_assert_zero_spills,
    cuda_target,
    hip_target,
)
from triton.backends.compiler import GPUTarget

from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.compiler import (
    TRITON_FLOAT_POINTER_TYPES,
    TritonCompileFn,
    build_kernel_source,
    opt_ptr,
)
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning import TileConfig
from piper_kernels.attention._ring_kv import dispatch as _ring_kv_dispatch
from piper_kernels.attention._ring_kv._amd import tuning as _amd_tuning
from piper_kernels.attention._ring_kv._nvidia import tuning as _nv_tuning
from piper_kernels.attention._ring_kv.contracts import (
    CONVROT_LAST_CTA_MIN_WARPS,
    HEAD_DIMS,
    RingKVInputs,
)
from piper_kernels.attention._ring_kv.kernels import (
    ring_kv_attention_kernel,
    ring_kv_split_reduce_kernel,
)
from piper_kernels.weights._convrot.int8 import kernels as _convrot_kernels
from piper_kernels.weights._convrot.int8.dispatch import plan_convrot_head_epilogue

pytestmark = pytest.mark.skipif(
    sys.platform != "linux", reason="offline compiler coverage on Linux"
)

type _AttnVariant = tuple[
    int,
    bool,
    torch.dtype,
    bool,
    bool,
    bool,
    bool,
    bool,
]
type _ReduceCase = tuple[
    int, int, bool, torch.dtype, int | None, bool, bool, bool, bool, torch.dtype | None
]

_DTYPE_TAGS = {torch.bfloat16: "bf16", torch.float16: "fp16", torch.float32: "fp32"}
_STRICT_COMPILE_FN = functools.partial(
    compile_and_assert_zero_spills,
    max_sgpr_spills=0,
    check_global_scratch=True,
)


def _target_for_arch(backend: str, arch: str) -> GPUTarget:
    if backend == "cuda":
        return cuda_target(int(arch.removeprefix("sm")))
    return hip_target(arch)


def _compile_attention_tile(  # noqa: PLR0913 - offline compile probe parameters
    target: GPUTarget,
    tile: TileConfig,
    *,
    gqa: int = 8,
    pack_gqa: bool = True,
    float_dtype: torch.dtype = torch.bfloat16,
    cache_len_dtype: torch.dtype = torch.int32,
    window_i64: bool = False,
    has_extra: bool = True,
    has_left: bool = True,
    has_right: bool = True,
    emit_partials: bool = True,
    store_lse: bool = False,
    compile_fn: TritonCompileFn = _STRICT_COMPILE_FN,
):
    fp_ptr = TRITON_FLOAT_POINTER_TYPES[float_dtype]
    cl_ptr = "*i64" if cache_len_dtype is torch.int64 else "*i32"
    overrides: dict[str, str | None] = {
        "q_ptr": fp_ptr,
        "kc_ptr": fp_ptr,
        "vc_ptr": fp_ptr,
        "cache_len_ptr": cl_ptr,
        "ke_ptr": opt_ptr(has_extra, fp_ptr),
        "ve_ptr": opt_ptr(has_extra, fp_ptr),
        "out_ptr": "*fp32" if emit_partials else fp_ptr,
        "lse_ptr": opt_ptr(emit_partials or store_lse, "*fp32"),
        "sm_scale": "fp32",
    }
    if window_i64:
        overrides["win_left"] = "i64"
        overrides["win_right"] = "i64"
    constexprs: dict[str, object] = {
        "gqa": gqa,
        "pack_gqa": pack_gqa,
        "has_extra": has_extra,
        "has_left": has_left,
        "has_right": has_right,
        "emit_partials": emit_partials,
        "store_lse": store_lse and not emit_partials,
        "block_m": tile.block_m,
        "block_n": tile.block_k,
        "head_dim": tile.block_n,
    }
    src = build_kernel_source(ring_kv_attention_kernel, constexprs=constexprs, overrides=overrides)
    compiled = compile_fn(
        src,
        target,
        {
            "num_warps": tile.num_warps,
            "num_stages": tile.num_stages,
            **lds_only_fence_options(target.backend == "hip"),
        },
    )
    if target.backend == "hip":
        assert_lds_only_fences(compiled.asm["amdgcn"])
    return compiled


def _compile_split_reduce(  # noqa: PLR0913 - offline compile probe parameters
    target: GPUTarget,
    *,
    head_dim: int,
    gqa: int = 1,
    pack_gqa: bool = False,
    float_dtype: torch.dtype = torch.bfloat16,
    block_s: int | None = None,
    store_lse: bool = True,
    has_sinks: bool = True,
    sinks_dtype: torch.dtype = torch.float32,
    has_gate: bool = True,
    gate_is_scalar: bool = False,
    gate_dtype: torch.dtype | None = None,
    convrot_group_size: int = 0,
    has_static_scale: bool = False,
    use_last_cta_quant: bool = False,
    num_heads_pad: int = 1,
    compile_fn: TritonCompileFn = _STRICT_COMPILE_FN,
):
    fp_ptr = TRITON_FLOAT_POINTER_TYPES[float_dtype]
    sinks_ptr = TRITON_FLOAT_POINTER_TYPES[sinks_dtype]
    gate_ptr = TRITON_FLOAT_POINTER_TYPES[float_dtype if gate_dtype is None else gate_dtype]
    accel = AcceleratorTarget.from_compiler_target(target)
    epilogue = plan_convrot_head_epilogue(
        batch=1,
        seq_q=1,
        q_heads=max(1, num_heads_pad),
        head_dim=head_dim,
        group_size=convrot_group_size,
        has_input_scale=has_static_scale,
        target=accel,
        use_last_cta=use_last_cta_quant,
    )
    if convrot_group_size > 0 and not epilogue.use_fused:
        raise ValueError(
            "_compile_split_reduce requested non-fused ConvRot epilogue "
            f"(head_dim={head_dim}, group_size={convrot_group_size}, num_heads_pad={num_heads_pad})"
        )
    min_warps = CONVROT_LAST_CTA_MIN_WARPS if epilogue.use_last_cta else 1
    # Derive reduce launch knobs through the public dispatch planner seam (no private imports).
    plan = _ring_kv_dispatch.select_plan(
        accel,
        RingKVInputs(
            batch=1,
            seq_q=1,
            q_heads=max(1, gqa),
            kv_heads=1,
            head_dim=head_dim,
            cache_cap=1 if block_s == 1 else 4096,
            reduce_min_warps=min_warps,
        ),
        num_multiprocessors=64,
    )
    resolved_block_s = plan.reduce_block_s if block_s is None else block_s
    num_warps = (
        plan.reduce_num_warps
        if block_s in (None, 1)
        else max(min_warps, min(plan.reduce_num_warps, block_s))
    )
    overrides: dict[str, str | None] = {
        "split_out_ptr": "*fp32",
        "split_lse_ptr": "*fp32",
        "sinks_ptr": opt_ptr(has_sinks, sinks_ptr),
        "gate_ptr": opt_ptr(has_gate, gate_ptr),
        "out_ptr": "*i8" if epilogue.use_fused else fp_ptr,
        "lse_ptr": opt_ptr(store_lse, "*fp32"),
        "rot_buf_ptr": opt_ptr(epilogue.use_fused, "*fp32"),
        "grp_amax_ptr": opt_ptr(epilogue.use_fused, "*fp32"),
        "done_cnt_ptr": opt_ptr(epilogue.use_last_cta, "*i32"),
        "static_scale_ptr": opt_ptr(epilogue.use_fused, "*fp32"),
        "scale_ptr": opt_ptr(epilogue.use_fused, "*fp32"),
    }
    constexprs: dict[str, object] = {
        "gqa": gqa if pack_gqa else 1,
        "pack_gqa": pack_gqa,
        "store_lse": store_lse,
        "has_sinks": has_sinks,
        "has_gate": has_gate,
        "gate_is_scalar": gate_is_scalar,
        "block_s": resolved_block_s,
        "head_dim": head_dim,
        **epilogue.reduce_constexprs(),
    }
    src = build_kernel_source(
        ring_kv_split_reduce_kernel, constexprs=constexprs, overrides=overrides
    )
    return compile_fn(
        src,
        target,
        {"num_warps": num_warps, **lds_only_fence_options(target.backend == "hip")},
    )


def _tuned_attn_cases() -> list[pytest.param]:
    """Enumerate every shipped V2 WaveSchedule tile across all 7 NVIDIA/AMD architectures."""
    params = []
    # Cover both worst-case Split-KV + DFlash2 extra (BF16) and direct + LSE (FP16) regimes.
    modes: tuple[tuple[str, _AttnVariant], ...] = (
        ("pack-partials", (8, True, torch.bfloat16, True, True, True, True, False)),
        ("pack-direct-fp16", (4, True, torch.float16, True, True, True, False, True)),
        ("unpack-partials", (3, False, torch.bfloat16, False, True, True, True, False)),
    )
    for backend, tunings in (
        ("cuda", _nv_tuning.ARCH_TUNINGS),
        ("hip", _amd_tuning.ARCH_TUNINGS),
    ):
        for arch, tbl in sorted(tunings.items()):
            tgt = _target_for_arch(backend, arch)
            for hd in HEAD_DIMS:
                sched = getattr(tbl, f"attn_d{hd}")
                for entry in sched.tiles:
                    cfg = entry.config
                    tile_tag = f"bm{cfg.block_m}-bn{cfg.block_k}-w{cfg.num_warps}-s{cfg.num_stages}"
                    # Primary targets (sm120, sm89, sm80, gfx1201) compile all 3 modes; canary
                    # sibling arches (sm86, sm121, gfx1200) verify worst-case pack-partials.
                    arch_modes = (
                        modes if arch in ("sm120", "sm89", "sm80", "gfx1201") else modes[:1]
                    )
                    for m_tag, variant in arch_modes:
                        params.append(
                            pytest.param(
                                tgt,
                                cfg,
                                *variant,
                                id=f"{backend}-{arch}-d{hd}-{tile_tag}-{m_tag}",
                            )
                        )
    return params


def _reduce_case_id(target: GPUTarget, case: _ReduceCase) -> str:
    d, gqa, pack, dt, bs, lse, sinks, gate, scalar_g, gdt = case
    g_tag = ""
    if gate:
        g_tag = ("Gs" if scalar_g else "Gd") + ("" if gdt is None else _DTYPE_TAGS[gdt])
    s_tag = "s1" if bs == 1 else "sN"
    flags = (
        f"{s_tag}-" + ("p" if pack else "") + ("L" if lse else "") + ("S" if sinks else "") + g_tag
    )
    return f"{target.backend}-{target.arch}-d{d}-g{gqa}-{_DTYPE_TAGS[dt]}-{flags}"


_REDUCE_CORE: tuple[_ReduceCase, ...] = (
    (64, 4, True, torch.float16, None, True, True, True, True, None),
    (128, 16, True, torch.bfloat16, 1, True, True, True, False, torch.float32),
    (128, 16, True, torch.bfloat16, None, True, True, True, False, torch.float32),
    (128, 1, False, torch.bfloat16, None, False, False, False, True, None),
    (256, 4, True, torch.bfloat16, 1, True, True, True, False, torch.float32),
    (256, 4, True, torch.bfloat16, None, True, True, True, False, torch.float32),
)

_REDUCE_COMPILE_CASES = [
    *arch_covering_params(
        _REDUCE_CORE,
        primary=cuda_target(120),
        split=(cuda_target(89), cuda_target(80)),
        both=(2, 5),
        canaries=(
            (cuda_target(86), _REDUCE_CORE[4]),
            (cuda_target(86), _REDUCE_CORE[5]),
            (cuda_target(121), _REDUCE_CORE[5]),
        ),
        id_fn=_reduce_case_id,
    ),
    *arch_covering_params(
        _REDUCE_CORE,
        primary=hip_target("gfx1201"),
        canaries=(
            (hip_target("gfx1200"), _REDUCE_CORE[4]),
            (hip_target("gfx1200"), _REDUCE_CORE[5]),
        ),
        id_fn=_reduce_case_id,
    ),
]


@pytest.mark.parametrize(
    (
        "target",
        "tile",
        "gqa",
        "pack_gqa",
        "float_dtype",
        "has_extra",
        "has_left",
        "has_right",
        "emit_partials",
        "store_lse",
    ),
    _tuned_attn_cases(),
)
def test_ring_kv_attention_compile_zero_spills(
    target: GPUTarget,
    tile: TileConfig,
    gqa: int,
    pack_gqa: bool,
    float_dtype: torch.dtype,
    has_extra: bool,
    has_left: bool,
    has_right: bool,
    emit_partials: bool,
    store_lse: bool,
) -> None:
    _compile_attention_tile(
        target,
        tile,
        gqa=gqa,
        pack_gqa=pack_gqa,
        float_dtype=float_dtype,
        has_extra=has_extra,
        has_left=has_left,
        has_right=has_right,
        emit_partials=emit_partials,
        store_lse=store_lse,
    )


@pytest.mark.parametrize(
    (
        "target",
        "head_dim",
        "gqa",
        "pack_gqa",
        "float_dtype",
        "block_s",
        "store_lse",
        "has_sinks",
        "has_gate",
        "gate_is_scalar",
        "gate_dtype",
    ),
    _REDUCE_COMPILE_CASES,
)
def test_ring_kv_split_reduce_compile_zero_spills(  # noqa: PLR0913, PLR0917 - parametrized probe
    target: GPUTarget,
    head_dim: int,
    gqa: int,
    pack_gqa: bool,
    float_dtype: torch.dtype,
    block_s: int | None,
    store_lse: bool,
    has_sinks: bool,
    has_gate: bool,
    gate_is_scalar: bool,
    gate_dtype: torch.dtype | None,
) -> None:
    _compile_split_reduce(
        target,
        head_dim=head_dim,
        gqa=gqa,
        pack_gqa=pack_gqa,
        float_dtype=float_dtype,
        block_s=block_s,
        store_lse=store_lse,
        has_sinks=has_sinks,
        has_gate=has_gate,
        gate_is_scalar=gate_is_scalar,
        gate_dtype=gate_dtype,
    )


@pytest.mark.parametrize(
    "target",
    [
        pytest.param(cuda_target(120), id="cuda-120"),
        pytest.param(cuda_target(80), id="cuda-80"),
        pytest.param(hip_target("gfx1201"), id="hip-gfx1201"),
    ],
)
@pytest.mark.parametrize("head_dim", [128, 256])
def test_ring_kv_i64_and_narrow_sinks_compile_zero_spills(target: GPUTarget, head_dim: int) -> None:
    """Cover int64 cache_len/window bounds and BF16 sinks + small-block_s reduce codegen."""
    accel = AcceleratorTarget.from_compiler_target(target)
    tbl = (
        _nv_tuning.resolve_arch_tuning(accel)
        if accel.is_nvidia_cuda
        else _amd_tuning.resolve_arch_tuning(accel)
    )
    assert tbl is not None
    for entry in getattr(tbl, f"attn_d{head_dim}").tiles:
        _compile_attention_tile(
            target,
            entry.config,
            gqa=4,
            pack_gqa=True,
            float_dtype=torch.bfloat16,
            cache_len_dtype=torch.int64,
            window_i64=True,
            has_extra=True,
            has_left=True,
            has_right=True,
            emit_partials=True,
        )
    _compile_split_reduce(
        target,
        head_dim=head_dim,
        gqa=1,
        pack_gqa=False,
        float_dtype=torch.bfloat16,
        block_s=4,
        store_lse=True,
        has_sinks=True,
        sinks_dtype=torch.bfloat16,
        has_gate=True,
        gate_is_scalar=False,
        gate_dtype=torch.float16,
    )


@pytest.mark.parametrize(
    ("target", "head_dim", "group_size", "static_scale", "use_last_cta", "block_s"),
    [
        # NVIDIA real runtime specializations (parallel quant + SM120 PDL, static direct)
        *(
            pytest.param(t, hd, gs, st, False, bs, id=f"{tid}-{cid}")
            for tid, t in (
                ("cuda-120", cuda_target(120)),
                ("cuda-89", cuda_target(89)),
                ("cuda-80", cuda_target(80)),
            )
            for cid, hd, gs, st, bs in (
                ("d64-gs64-dyn-s1", 64, 64, False, 1),
                ("d128-gs64-static", 128, 64, True, None),
                ("d128-gs256-s64-par", 128, 256, False, None),
                ("d128-gs256-s64-s1-par", 128, 256, False, 1),
                ("d256-gs256-dyn-par", 256, 256, False, None),
                ("d256-gs256-static-s1", 256, 256, True, 1),
            )
        ),
        # AMD RDNA4 last-CTA + parallel + D=256 warp32 H4 (gs=16/64/256) specializations
        *(
            pytest.param(hip_target("gfx1201"), hd, gs, st, lc, bs, id=f"hip-gfx1201-{cid}")
            for cid, hd, gs, st, lc, bs in (
                ("d64-gs64-dyn-last", 64, 64, False, True, None),
                ("d128-gs64-static", 128, 64, True, False, None),
                ("d128-gs256-s64-last", 128, 256, False, True, None),
                ("d128-gs256-s64-s1-last", 128, 256, False, True, 1),
                ("d128-gs256-s64-s1-par", 128, 256, False, False, 1),
                ("d256-gs16-dyn-last", 256, 16, False, True, None),
                ("d256-gs64-dyn-last", 256, 64, False, True, None),
                ("d256-gs256-dyn-last", 256, 256, False, True, None),
                ("d256-gs256-dyn-par", 256, 256, False, False, None),
                ("d256-gs256-static-s1", 256, 256, True, False, 1),
            )
        ),
    ],
)
def test_ring_kv_convrot_epilogue_compile_zero_spills(
    target: GPUTarget,
    head_dim: int,
    group_size: int,
    static_scale: bool,
    use_last_cta: bool,
    block_s: int | None,
) -> None:
    """Audit zero spills, LDS-only fences, arrive_last_cta ordering, and RDNA4 D=256 warp32 H4."""
    compiled = _compile_split_reduce(
        target,
        head_dim=head_dim,
        gqa=8,
        pack_gqa=True,
        float_dtype=torch.bfloat16,
        block_s=block_s,
        store_lse=True,
        has_sinks=True,
        has_gate=True,
        gate_is_scalar=False,
        convrot_group_size=group_size,
        has_static_scale=static_scale,
        use_last_cta_quant=use_last_cta,
        num_heads_pad=32 if head_dim == 128 else 16,
    )
    if target.backend == "cuda" and target.arch == 120:
        ptx = compiled.asm["ptx"]
        assert "griddepcontrol.launch_dependents" in ptx
        assert "%nctaid.x" not in ptx
    if target.backend == "hip":
        amdgcn = compiled.asm["amdgcn"]
        if use_last_cta:
            assert "s_wait_storecnt 0x0" in amdgcn
            assert "global_atomic_add_u32" in amdgcn
            assert "global_atomic_swap_b32" in amdgcn
            assert "scope:SCOPE_DEV" in amdgcn
        else:
            assert_lds_only_fences(amdgcn)
            assert "global_atomic_add_u32" not in amdgcn
        if head_dim == 256:
            assert_warp32_lane_layout(compiled, expected_instr="ds_bpermute_b32")


@pytest.mark.parametrize(
    "target",
    [
        pytest.param(cuda_target(120), id="cuda-120"),
        pytest.param(cuda_target(89), id="cuda-89"),
        pytest.param(cuda_target(80), id="cuda-80"),
        pytest.param(hip_target("gfx1201"), id="hip-gfx1201"),
    ],
)
def test_convrot_quantize_head_groups_d64_compile_zero_spills(target: GPUTarget) -> None:
    """Audit zero spills for D=64 parallel 1-CTA/head ConvRot quantize (used by ring_kv D=64)."""
    pdl = target.backend == "cuda" and target.arch == 120
    src = build_kernel_source(
        _convrot_kernels.convrot_int8_quantize_head_groups_kernel,
        constexprs={
            "num_heads_pad": 16,
            "head_dim": 64,
            "recip_scale": target.backend == "hip",
            "pdl_wait": pdl,
            "pdl_launch_dependents": pdl,
            "pdl_max_grid_x": 0,
        },
        overrides={
            "rot_buf_ptr": "*fp32",
            "grp_amax_ptr": "*fp32",
            "qdata_ptr": "*i8",
            "scale_ptr": "*fp32",
        },
        align_ptrs=True,
    )
    _STRICT_COMPILE_FN(src, target, {"num_warps": 1})
