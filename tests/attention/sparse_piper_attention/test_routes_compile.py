"""Compile tiled radix route selection offline across NVIDIA and AMD targets."""

import pytest
from _compile_resources import (
    REQUIRES_LINUX_HIP,
    compile_and_assert_zero_spills,
    cuda_target,
    hip_target,
)
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from piper_kernels.attention._sparse_piper.kernels import (
    SELECTOR_TILE,
    SINGLE_LOAD_BLOCK_SIZES,
    sparse_piper_single_load_radix_select_packed_routes_kernel,
    sparse_piper_tiled_radix_select_packed_routes_kernel,
)

_TARGETS = [
    cuda_target(120),
    cuda_target(89),
    pytest.param(hip_target("gfx1201"), marks=REQUIRES_LINUX_HIP),
]


def _compile_route_kernel(kernel, target: GPUTarget, constants: dict[str, object]) -> None:
    signature = {name: "i32" for name in kernel.arg_names if name not in constants}
    signature.update(
        scores_ptr="*fp32",
        routes_ptr="*u16",
        head_keep_blocks_ptr="*i32",
        route_head_offsets_ptr="*i32",
        force_mask_ptr="*i32",
    )
    compiled = compile_and_assert_zero_spills(
        ASTSource(kernel, signature, constexprs=constants),
        target,
        {"num_warps": 4, "num_stages": 1},
    )
    if target.backend == "cuda":
        assert compiled.asm["cubin"]


@pytest.mark.parametrize("has_force", [False, True])
@pytest.mark.parametrize("target", _TARGETS)
def test_radix_route_selection_compiles_for_supported_targets(target, has_force):
    _compile_route_kernel(
        sparse_piper_tiled_radix_select_packed_routes_kernel,
        target,
        {"selector_tile": SELECTOR_TILE, "has_force": has_force},
    )


@pytest.mark.parametrize("block_k", SINGLE_LOAD_BLOCK_SIZES)
@pytest.mark.parametrize("has_force", [False, True])
@pytest.mark.parametrize("target", _TARGETS)
def test_single_load_radix_route_selection_compiles_for_supported_targets(
    target, block_k, has_force
):
    _compile_route_kernel(
        sparse_piper_single_load_radix_select_packed_routes_kernel,
        target,
        {"block_k": block_k, "has_force": has_force},
    )
