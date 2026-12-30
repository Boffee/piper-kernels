"""Offline 7-target zero-spill compilation tests for ``candidate_selector``."""

from __future__ import annotations

import sys

import pytest
import torch
from _compile_matrix import arch_covering_params
from _compile_resources import assert_amdgcn_clean, assert_lds_only_fences, cuda_target, hip_target
from _nvidia_resources import compile_with_spill_stores
from triton.backends.compiler import GPUTarget

from piper_kernels._triton.compiler import default_triton_compile
from piper_kernels.ops._candidate_selector import dispatch as _selector_dispatch

pytestmark = pytest.mark.skipif(
    sys.platform != "linux", reason="offline compiler coverage on Linux"
)

type _Case = tuple[int, int, torch.dtype, torch.dtype, bool, bool, bool]


def _case_id(target: GPUTarget, case: _Case) -> str:
    top_k, rank, fdtype, idtype, stoch, ctrl_t, probs = case
    ftag = {torch.bfloat16: "bf16", torch.float16: "fp16", torch.float32: "fp32"}[fdtype]
    itag = {torch.int32: "i32", torch.int64: "i64"}[idtype]
    mode = "stoch" if stoch else "greedy"
    if ctrl_t:
        mode += "-ctrl"
    if probs:
        mode += "-probs"
    return f"{target.backend}-{target.arch}-k{top_k}-r{rank}-{ftag}-{itag}-{mode}"


# Cover Muse Glimmer 1.5 (k=16, r=256), minimal (k=1, r=64), wide (k=64, r=512), non-pow2
# (k=12, r=192), all dtypes, greedy fast path, stochastic Philox path, control tensors, and probs.
_CORE_MODES: tuple[_Case, ...] = (
    (16, 256, torch.bfloat16, torch.int64, False, False, False),
    (16, 256, torch.bfloat16, torch.int64, False, False, True),
    (16, 256, torch.bfloat16, torch.int64, True, False, False),
    (16, 256, torch.bfloat16, torch.int64, True, True, True),
    (16, 256, torch.bfloat16, torch.int32, True, True, True),
    (1, 64, torch.float16, torch.int32, False, False, False),
    (12, 192, torch.float32, torch.int32, True, True, True),
    (32, 256, torch.bfloat16, torch.int64, False, False, False),
    (32, 256, torch.bfloat16, torch.int64, True, True, True),
    (64, 256, torch.bfloat16, torch.int64, False, False, False),
    (64, 512, torch.bfloat16, torch.int64, True, True, True),
)

_COMPILE_CASES = [
    *arch_covering_params(
        _CORE_MODES,
        primary=cuda_target(120),
        split=(cuda_target(89), cuda_target(80)),
        both=(3, -1),
        canaries=(
            (cuda_target(86), (16, 256, torch.bfloat16, torch.int64, True, True, True)),
            (cuda_target(121), (16, 256, torch.bfloat16, torch.int64, True, True, True)),
            (cuda_target(121), (64, 512, torch.bfloat16, torch.int64, True, True, True)),
        ),
        id_fn=_case_id,
    ),
    *arch_covering_params(
        _CORE_MODES,
        primary=hip_target("gfx1201"),
        canaries=(
            (hip_target("gfx1200"), (16, 256, torch.bfloat16, torch.int64, True, True, True)),
            (hip_target("gfx1200"), (64, 512, torch.bfloat16, torch.int64, True, True, True)),
        ),
        id_fn=_case_id,
    ),
]


@pytest.mark.parametrize(
    (
        "target",
        "top_k",
        "rank",
        "float_dtype",
        "id_dtype",
        "may_be_stochastic",
        "has_control_tensors",
        "return_probs",
    ),
    _COMPILE_CASES,
)
def test_candidate_selector_compile_zero_spills(
    target: GPUTarget,
    top_k: int,
    rank: int,
    float_dtype: torch.dtype,
    id_dtype: torch.dtype,
    may_be_stochastic: bool,
    has_control_tensors: bool,
    return_probs: bool,
) -> None:
    if target.backend == "cuda":
        spill_counts: list[int] = []

        def _compile_cuda(source: object, tgt: GPUTarget, options: dict[str, object]) -> object:
            compiled, spills = compile_with_spill_stores(source, tgt, options)  # type: ignore[arg-type]
            assert compiled.asm.get("cubin")
            spill_counts.append(spills)
            return compiled

        _selector_dispatch.compile_candidate_selector_kernel(
            target,
            top_k=top_k,
            rank=rank,
            float_dtype=float_dtype,
            id_dtype=id_dtype,
            may_be_stochastic=may_be_stochastic,
            has_control_tensors=has_control_tensors,
            return_probs=return_probs,
            compile_fn=_compile_cuda,  # type: ignore[arg-type]
        )
        assert spill_counts == [0]
        return

    compiled = _selector_dispatch.compile_candidate_selector_kernel(
        target,
        top_k=top_k,
        rank=rank,
        float_dtype=float_dtype,
        id_dtype=id_dtype,
        may_be_stochastic=may_be_stochastic,
        has_control_tensors=has_control_tensors,
        return_probs=return_probs,
        compile_fn=default_triton_compile,
    )
    assert_amdgcn_clean(compiled, max_sgpr_spills=0, check_global_scratch=True)
    assert_lds_only_fences(compiled.asm["amdgcn"])
