"""Offline 7-target zero-spill compilation tests for ``grouped_dynamic_conv1d``."""

from __future__ import annotations

import sys

import pytest
import torch
from _compile_matrix import arch_covering_params
from _compile_resources import assert_amdgcn_clean, cuda_target, hip_target
from _nvidia_resources import compile_with_spill_stores
from triton.backends.compiler import GPUTarget

from piper_kernels._triton.compiler import default_triton_compile
from piper_kernels.ops._dynamic_conv import dispatch as _dynamic_conv_dispatch

pytestmark = pytest.mark.skipif(
    sys.platform != "linux", reason="offline compiler coverage on Linux"
)


def _case_id(target: GPUTarget, case: tuple[int, int, int, bool, bool, bool]) -> str:
    channels, k, grp, has_base, has_res, has_norm = case
    mode = (
        "res_norm"
        if (has_res and has_norm)
        else ("norm" if has_norm else ("res" if has_res else "conv"))
    )
    base_tag = "" if has_base else "-nobase"
    return f"{target.backend}-{target.arch}-c{channels}-k{k}-g{grp}-{mode}{base_tag}"


# Cover tiled conv (block_c=512, warps=2), optional base_kernel=None, single-pass norm
# (Muse Glimmer 1.5 H=6656 -> block_c=8192), two-pass wide norm (H=10240), unrolled static_k,
# dynamic k=12, and non-pow2 group_size=12.
_CORE_MODES: tuple[tuple[int, int, int, bool, bool, bool], ...] = (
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

_COMPILE_CASES = [
    *arch_covering_params(
        _CORE_MODES,
        primary=cuda_target(120),
        split=(cuda_target(89), cuda_target(80)),
        both=(4, -1),
        canaries=(
            (cuda_target(86), (6656, 2, 16, True, True, True)),
            (cuda_target(121), (6656, 2, 16, True, True, True)),
            (cuda_target(121), (10240, 2, 16, True, True, True)),
        ),
        id_fn=_case_id,
    ),
    *arch_covering_params(
        _CORE_MODES,
        primary=hip_target("gfx1201"),
        canaries=(
            (hip_target("gfx1200"), (6656, 2, 16, True, True, True)),
            (hip_target("gfx1200"), (10240, 2, 16, True, True, True)),
        ),
        id_fn=_case_id,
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
    if target.backend == "cuda":
        spill_counts: list[int] = []

        def _compile_cuda(source: object, tgt: GPUTarget, options: dict[str, object]) -> object:
            compiled, spills = compile_with_spill_stores(source, tgt, options)  # type: ignore[arg-type]
            assert compiled.asm.get("cubin")
            if has_norm and channels > 8192:
                assert "bar.sync" in compiled.asm["ptx"]
            spill_counts.append(spills)
            return compiled

        _dynamic_conv_dispatch.compile_dynamic_conv1d_kernel(
            target,
            channels=channels,
            kernel_size=kernel_size,
            group_size=group_size,
            dtype=torch.bfloat16,
            has_base=has_base,
            has_residual=has_residual,
            has_norm=has_norm,
            has_norm_weight=True,
            compile_fn=_compile_cuda,  # type: ignore[arg-type]
        )
        assert spill_counts == [0]
        return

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
        compile_fn=default_triton_compile,
    )
    assert_amdgcn_clean(compiled, max_sgpr_spills=0, check_global_scratch=True)
    if has_norm and channels > 8192:
        amdgcn = compiled.asm["amdgcn"]
        assert "s_wait_storecnt" in amdgcn
        assert "s_barrier_wait" in amdgcn
        assert "global_inv" in amdgcn
