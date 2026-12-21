"""Offline 7-target zero-spill compilation tests for ``grouped_dynamic_conv1d``."""

from __future__ import annotations

import functools
import sys

import pytest
import torch
import triton
from _compile_matrix import arch_covering_params
from _compile_resources import (
    assert_lds_only_fences,
    assert_warp32_lane_layout,
    compile_and_assert_zero_spills,
    cuda_target,
    hip_target,
)
from triton.backends.compiler import GPUTarget

from piper_kernels.ops._dynamic_conv import dispatch as _dynamic_conv_dispatch

pytestmark = pytest.mark.skipif(
    sys.platform != "linux", reason="offline compiler coverage on Linux"
)

type _ConvCase = tuple[int, int, int, bool, bool, bool]
type _PrepCase = tuple[int, int, int, torch.dtype, bool, bool, bool, int, bool]

_DTYPE_TAGS = {torch.bfloat16: "bf16", torch.float16: "fp16", torch.float32: "fp32"}


def _case_id(target: GPUTarget, case: _ConvCase) -> str:
    channels, k, grp, has_base, has_res, has_norm = case
    mode = (
        "res_norm"
        if (has_res and has_norm)
        else ("norm" if has_norm else ("res" if has_res else "conv"))
    )
    base_tag = "" if has_base else "-nobase"
    return f"{target.backend}-{target.arch}-c{channels}-k{k}-g{grp}-{mode}{base_tag}"


def _prep_case_id(target: GPUTarget, case: _PrepCase) -> str:
    channels, k, grp, dtype, has_base, has_res, has_norm, convrot_gs, static_scale = case
    mode = "rn" if (has_res and has_norm) else ("n" if has_norm else ("r" if has_res else "c"))
    base_tag = "" if has_base else "-nobase"
    scale_tag = "st" if static_scale else "dyn"
    return (
        f"{target.backend}-{target.arch}-c{channels}-k{k}-g{grp}-{_DTYPE_TAGS[dtype]}"
        f"-{mode}{base_tag}-gs{convrot_gs}-{scale_tag}"
    )


_STRICT_COMPILE = functools.partial(
    compile_and_assert_zero_spills,
    max_sgpr_spills=0,
    check_global_scratch=True,
)


# Cover tiled conv (block_c=512, warps=2), optional base_kernel=None, single-pass norm
# (Muse Glimmer 1.5 H=6656 -> block_c=8192), two-pass wide norm (H=10240), unrolled static_k,
# dynamic k=12, and non-pow2 group_size=12.
_CORE_MODES: tuple[_ConvCase, ...] = (
    (6656, 2, 16, True, False, False),
    (6656, 2, 16, False, False, False),
    (6656, 2, 16, True, True, False),
    (6656, 2, 16, True, False, True),
    (6656, 2, 16, True, True, True),
    (4096, 4, 16, True, True, True),
    (192, 12, 12, False, True, True),
    (10240, 2, 16, True, False, True),
    (10240, 2, 16, True, True, True),
)

# Cover fused ConvRot INT8 prepare_for across: non-warp32 (H=128), 1-warp warp32 (H=256),
# Qwen4 1-chunk warp32 (H=4096, dynamic + static + K=4/nobase), Muse Glimmer 1.5 2-chunk warp32
# (H=6656, gs=16/64/256, dynamic + streaming static, residual/norm combos), and wide 2-pass /
# streaming (H=10240).
_PREP_MODES: tuple[_PrepCase, ...] = (
    (128, 2, 16, torch.bfloat16, True, True, True, 64, False),
    (256, 2, 16, torch.bfloat16, True, True, True, 256, False),
    (4096, 2, 16, torch.bfloat16, True, True, True, 256, False),
    (4096, 4, 16, torch.float16, False, False, False, 64, True),
    (4096, 2, 16, torch.float32, True, True, True, 256, False),
    (6656, 2, 16, torch.bfloat16, True, True, True, 256, False),
    (6656, 2, 16, torch.float16, True, False, True, 16, False),
    (6656, 2, 16, torch.bfloat16, True, True, False, 64, True),
    (10240, 2, 16, torch.bfloat16, True, True, True, 256, False),
    (10240, 2, 16, torch.bfloat16, True, False, True, 256, False),
    (10240, 2, 16, torch.bfloat16, True, True, False, 256, True),
)

_COMPILE_CASES = [
    *arch_covering_params(
        _CORE_MODES,
        primary=cuda_target(120),
        canaries=(
            (cuda_target(80), (6656, 2, 16, True, True, True)),
            (cuda_target(80), (10240, 2, 16, True, True, True)),
            (cuda_target(89), (6656, 2, 16, True, True, True)),
            (cuda_target(86), (6656, 2, 16, True, True, True)),
            (cuda_target(121), (10240, 2, 16, True, True, True)),
        ),
        id_fn=_case_id,
    ),
    *arch_covering_params(
        _CORE_MODES,
        primary=hip_target("gfx1201"),
        canaries=((hip_target("gfx1200"), (10240, 2, 16, True, True, True)),),
        id_fn=_case_id,
    ),
]

_PREP_COMPILE_CASES = [
    *arch_covering_params(
        _PREP_MODES,
        primary=cuda_target(120),
        split=(cuda_target(89), cuda_target(80)),
        both=(5, 6, 8),
        canaries=(
            (cuda_target(86), _PREP_MODES[5]),
            (cuda_target(86), _PREP_MODES[6]),
            (cuda_target(121), _PREP_MODES[5]),
            (cuda_target(121), _PREP_MODES[8]),
        ),
        id_fn=_prep_case_id,
    ),
    *arch_covering_params(
        _PREP_MODES,
        primary=hip_target("gfx1201"),
        canaries=(
            (hip_target("gfx1200"), _PREP_MODES[5]),
            (hip_target("gfx1200"), _PREP_MODES[8]),
        ),
        id_fn=_prep_case_id,
    ),
]


@pytest.mark.parametrize(
    ("target", "channels", "kernel_size", "group_size", "has_base", "has_residual", "has_norm"),
    _COMPILE_CASES,
)
def test_grouped_dynamic_conv1d_compile_zero_spills(
    target: GPUTarget,
    channels: int,
    kernel_size: int,
    group_size: int,
    has_base: bool,
    has_residual: bool,
    has_norm: bool,
) -> None:
    compiled = _dynamic_conv_dispatch.compile_dynamic_conv1d_kernel(
        target,
        channels=channels,
        kernel_size=kernel_size,
        group_size=group_size,
        dtype=torch.bfloat16,
        has_base=has_base,
        has_residual=has_residual,
        has_norm=has_norm,
        has_norm_weight=True,
        compile_fn=_STRICT_COMPILE,
    )
    if has_residual and not has_norm:
        # Also verify unquantized prepare_for dual-store (residual + snapshot out) has 0 spills.
        _dynamic_conv_dispatch.compile_dynamic_conv1d_kernel(
            target,
            channels=channels,
            kernel_size=kernel_size,
            group_size=group_size,
            dtype=torch.bfloat16,
            has_base=has_base,
            has_residual=True,
            has_norm=False,
            return_output=True,
            compile_fn=_STRICT_COMPILE,
        )
    if target.backend == "cuda":
        if has_norm and channels > 8192:
            assert "bar.sync" in compiled.asm["ptx"]
        return

    amdgcn = compiled.asm["amdgcn"]
    if has_norm and channels > 8192:
        assert "s_wait_storecnt" in amdgcn
        assert "s_barrier_wait" in amdgcn
        assert "global_inv" in amdgcn
    elif has_norm:
        assert_lds_only_fences(amdgcn)


@pytest.mark.parametrize(
    (
        "target",
        "channels",
        "kernel_size",
        "group_size",
        "dtype",
        "has_base",
        "has_residual",
        "has_norm",
        "convrot_group_size",
        "has_static_scale",
    ),
    _PREP_COMPILE_CASES,
)
def test_grouped_dynamic_conv1d_prepare_for_compile_zero_spills(
    target: GPUTarget,
    channels: int,
    kernel_size: int,
    group_size: int,
    dtype: torch.dtype,
    has_base: bool,
    has_residual: bool,
    has_norm: bool,
    convrot_group_size: int,
    has_static_scale: bool,
) -> None:
    compiled = _dynamic_conv_dispatch.compile_dynamic_conv1d_kernel(
        target,
        channels=channels,
        kernel_size=kernel_size,
        group_size=group_size,
        dtype=dtype,
        has_base=has_base,
        has_residual=has_residual,
        has_norm=has_norm,
        has_norm_weight=True,
        convrot_group_size=convrot_group_size,
        has_static_scale=has_static_scale,
        compile_fn=_STRICT_COMPILE,
    )
    uses_warp32 = triton.next_power_of_2(channels) >= 256
    if uses_warp32:
        expected_instr = "ds_bpermute_b32" if target.backend == "hip" else "shfl.sync.bfly.b32"
        assert_warp32_lane_layout(
            compiled, expected_instr=expected_instr, num_warps=compiled.metadata.num_warps
        )
        if not has_residual:
            # Verify 0 B rotation SMEM/LDS (at most 64 B for 16-warp scalar reductions).
            # Offline compile leaves stride_rc unspecialized (so has_residual emits an 8 KB
            # residual-store convert_layout); contiguous runtime residual specializes to 64 B.
            assert compiled.metadata.shared <= 64

    needs_first_pass = has_norm or not has_static_scale
    reloads_residual = channels > 8192 and needs_first_pass and has_residual
    if target.backend == "cuda":
        ptx = compiled.asm["ptx"]
        if reloads_residual:
            assert "bar.sync" in ptx
        assert ("griddepcontrol.launch_dependents" in ptx) is (target.arch in (120, 121))
    else:
        amdgcn = compiled.asm["amdgcn"]
        if reloads_residual:
            assert "s_wait_storecnt" in amdgcn
            assert "s_barrier_wait" in amdgcn
            assert "global_inv" in amdgcn
        else:
            assert_lds_only_fences(amdgcn)
