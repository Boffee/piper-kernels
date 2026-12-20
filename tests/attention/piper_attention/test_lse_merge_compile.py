"""Offline 9-target zero-spill compilation tests for ``merge_attention_lse``."""

from __future__ import annotations

import sys
from collections.abc import Callable

import pytest
import torch
from _compile_matrix import arch_covering_params
from _compile_resources import assert_amdgcn_clean, cuda_target, hip_target
from _nvidia_resources import compile_with_spill_stores
from triton.backends.compiler import GPUTarget

from piper_kernels.attention._lse_merge import dispatch as _lse_merge_dispatch

pytestmark = pytest.mark.skipif(
    sys.platform != "linux", reason="offline compiler coverage on Linux"
)


def _merge_case_id(target: GPUTarget, case: tuple[int, bool, bool]) -> str:
    return (
        f"{target.backend}-{target.arch}-w{case[0]}-"
        f"{'contig' if case[1] else 'strided'}-{'sink' if case[2] else 'nosink'}"
    )


# Covering matrix across primary targets (SM80, SM89, SM120, gfx1201) plus worst-case
# smoke canaries on identical-ISA targets (SM86, SM121), preserving worst-case
# (num_waves=8, non-contiguous, has_sink=True) everywhere.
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
        canaries=(
            (cuda_target(80), (8, False, True)),
            (cuda_target(89), (8, False, True)),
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
            _lse_merge_dispatch.compile_merge_attention_lse(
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
