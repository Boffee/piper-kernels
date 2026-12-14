"""Offline compilation checks for sparse Piper routing, scoring, summary, and traversal kernels."""

import re

import pytest
import torch
import triton
from _compile_resources import (
    REQUIRES_LINUX_HIP,
    compile_and_assert_zero_spills,
    cuda_target,
    hip_target,
)
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon._runtime import GluonASTSource

from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._kernels.sparse_piper.kernels import tile_offset
from piper_kernels.attention._sparse_piper._amd import backend as amd_backend
from piper_kernels.attention._sparse_piper._nvidia import backend as nv_backend
from piper_kernels.attention._sparse_piper.contracts import MinmaxScoreInputs
from piper_kernels.attention._sparse_piper.kernels import (
    SELECTOR_TILE,
    SINGLE_LOAD_BLOCK_SIZES,
    sparse_piper_block_summary_kernel,
    sparse_piper_minmax_scores_kernel,
    sparse_piper_single_load_radix_select_packed_routes_kernel,
    sparse_piper_tiled_radix_select_packed_routes_kernel,
)

_ROUTE_TARGETS = [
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
@pytest.mark.parametrize("target", _ROUTE_TARGETS)
def test_radix_route_selection_compiles_for_supported_targets(target, has_force):
    _compile_route_kernel(
        sparse_piper_tiled_radix_select_packed_routes_kernel,
        target,
        {"selector_tile": SELECTOR_TILE, "has_force": has_force},
    )


@pytest.mark.parametrize("block_k", SINGLE_LOAD_BLOCK_SIZES)
@pytest.mark.parametrize("has_force", [False, True])
@pytest.mark.parametrize("target", _ROUTE_TARGETS)
def test_single_load_radix_route_selection_compiles_for_supported_targets(
    target, block_k, has_force
):
    _compile_route_kernel(
        sparse_piper_single_load_radix_select_packed_routes_kernel,
        target,
        {"block_k": block_k, "has_force": has_force},
    )


def _compile_minmax_scores(
    target: GPUTarget,
    *,
    block_m: int,
    block_n: int,
    block_k: int,
    has_score_scale: bool,
    specialization: str,
    query_heads_per_kv_head: int,
    lds_only_fences: bool = False,
    max_vgpr_spills: int | None = 0,
    max_private_scratch_bytes: int | None = 0,
):
    constants = {
        "query_heads_per_kv_head": query_heads_per_kv_head,
        "block_m": block_m,
        "block_n": block_n,
        "block_k": block_k,
        "has_score_scale": has_score_scale,
    }
    signature = {
        name: "i32" for name in sparse_piper_minmax_scores_kernel.arg_names if name not in constants
    }
    signature.update({name: "*fp32" for name in signature if name.endswith("_ptr")})
    signature["score_scale"] = "fp32"
    attrs = {}
    if specialization != "generic":
        # H3 D128 prefix views retain aligned pointers and strides. Q64 also
        # specializes on divisibility; the Q27 tail, K1562, and H56 do not.
        aligned = [name for name in signature if name.endswith(("_ptr", "_stride"))]
        if specialization == "h3_full_chunk":
            aligned.append("query_blocks")
        attrs = {
            (sparse_piper_minmax_scores_kernel.arg_names.index(name),): [["tt.divisibility", 16]]
            for name in aligned
        }
    compiled = compile_and_assert_zero_spills(
        ASTSource(sparse_piper_minmax_scores_kernel, signature, constexprs=constants, attrs=attrs),
        target,
        {"num_warps": 4, "num_stages": 1, **lds_only_fence_options(lds_only_fences)},
        max_vgpr_spills=max_vgpr_spills,
        max_private_scratch_bytes=max_private_scratch_bytes,
        check_lds_only_fences=True,
    )
    assert "arith.truncf" not in compiled.asm["ttgir"]
    assert "tt.fp_to_fp" not in compiled.asm["ttgir"]
    assert "bf16" not in compiled.asm["ttgir"]
    assert "f16" not in compiled.asm["ttgir"]
    assert re.search(r"tensor<[^>]*xi64", compiled.asm["ttgir"])
    return compiled


@REQUIRES_LINUX_HIP
@pytest.mark.parametrize("query_blocks", [64, 128])
@pytest.mark.parametrize("query_heads_per_kv_head", [1, 3])
@pytest.mark.parametrize("has_score_scale", [False, True])
@pytest.mark.parametrize("specialization", ["generic", "h3_full_chunk", "h3_tail_chunk"])
def test_minmax_scoring_stays_fp32_without_spills(
    query_blocks, has_score_scale, specialization, query_heads_per_kv_head
):
    schedule = amd_backend.BACKEND.plan_minmax_score(
        AcceleratorTarget("hip", "gfx1201"),
        MinmaxScoreInputs(query_blocks=query_blocks),
    )
    assert schedule is not None
    # With identical TTGIR, Triton 3.9's AMDGPU backend spills 64 bytes when
    # no pointer or stride is 16-aligned. Launches pass aligned allocations
    # and D128 strides, which select the spill-free specializations.
    allow_triton39_generic_spill = specialization == "generic" and triton.__version__ == "3.9.0"
    _compile_minmax_scores(
        hip_target("gfx1201"),
        block_m=schedule.block_m,
        block_n=schedule.block_n,
        block_k=schedule.block_k,
        has_score_scale=has_score_scale,
        specialization=specialization,
        query_heads_per_kv_head=query_heads_per_kv_head,
        lds_only_fences=schedule.lds_only_fences,
        max_vgpr_spills=None if allow_triton39_generic_spill else 0,
        max_private_scratch_bytes=64 if allow_triton39_generic_spill else 0,
    )


@pytest.mark.parametrize("query_blocks", [64, 128])
@pytest.mark.parametrize("query_heads_per_kv_head", [1, 3])
@pytest.mark.parametrize("has_score_scale", [False, True])
@pytest.mark.parametrize("specialization", ["generic", "h3_full_chunk", "h3_tail_chunk"])
def test_sm120_minmax_scoring_stays_fp32_without_spills(
    query_blocks, has_score_scale, specialization, query_heads_per_kv_head
):
    schedule = nv_backend.BACKEND.plan_minmax_score(
        AcceleratorTarget("cuda", "sm120"),
        MinmaxScoreInputs(query_blocks=query_blocks),
    )
    assert schedule is not None
    compiled = _compile_minmax_scores(
        cuda_target(120),
        block_m=schedule.block_m,
        block_n=schedule.block_n,
        block_k=schedule.block_k,
        has_score_scale=has_score_scale,
        specialization=specialization,
        query_heads_per_kv_head=query_heads_per_kv_head,
    )
    assert compiled.asm["cubin"]
    assert "mma.sync" not in compiled.asm["ptx"]


@REQUIRES_LINUX_HIP
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize(
    ("query_summary", "mean_pool_summary"),
    [(True, False), (False, False), (True, True), (False, True)],
)
@pytest.mark.parametrize("padded", [False, True])
def test_block_summary_compiles_for_rdna4(head_dim, query_summary, mean_pool_summary, padded):
    kernel = sparse_piper_block_summary_kernel
    constants = {
        "block_rows": 64,
        "head_dim": head_dim,
        "query_summary": query_summary,
        "mean_pool_summary": mean_pool_summary,
        "mask_block_lengths": padded,
        "mask_ragged_tail": not padded,
    }
    signature = {name: "i32" for name in kernel.arg_names if name not in constants}
    signature.update(
        input_ptr="*bf16",
        output_primary_ptr="*fp32",
        output_aux_ptr="*fp32",
        block_lengths_ptr="*i32",
    )
    compile_and_assert_zero_spills(
        ASTSource(kernel, signature, constexprs=constants),
        hip_target("gfx1201"),
        {"num_warps": 4, "num_stages": 1},
    )


# --- Shared Gluon tile-offset traversal compile and parity tests ---


@gluon.jit
def _tile_offset_kernel(  # noqa: PLR0913, PLR0917
    routes,
    output,
    routed_count,
    selected_count,
    sparse_blocks,
    route_stride,
    count,
    use_routes,
    distributed: gl.constexpr,
    skip_dense_routing: gl.constexpr,
    tile_stride: gl.constexpr,
):
    if distributed:
        position = gl.arange(0, 16, layout=gl.BlockedLayout([1], [32], [4], [0]))
    else:
        position = gl.program_id(0)
    tile = tile_offset(
        routes,
        position,
        routed_count,
        selected_count,
        sparse_blocks,
        route_stride,
        use_routes,
        skip_dense_routing,
        tile_stride,
    )
    gl.store(output + position, tile, position < count)


@pytest.mark.parametrize("distributed", [False, True])
@pytest.mark.parametrize("skip_dense_routing", [False, True])
@pytest.mark.parametrize("tile_stride", [1, 64])
@pytest.mark.parametrize(
    "target",
    [cuda_target(120), pytest.param(hip_target("gfx1201"), marks=REQUIRES_LINUX_HIP)],
)
def test_tile_offset_compiles_for_both_backends(
    target, distributed, skip_dense_routing, tile_stride
):
    constants = {
        "distributed": distributed,
        "skip_dense_routing": skip_dense_routing,
        "tile_stride": tile_stride,
    }
    signature = {name: "i32" for name in _tile_offset_kernel.arg_names if name not in constants}
    signature.update(routes="*u16", output="*i32", use_routes="i1")
    compiled = triton.compile(
        GluonASTSource(_tile_offset_kernel, signature, constexprs=constants),
        target=target,
        options={"num_warps": 4},
    )
    assert ("tt.load" not in compiled.asm["ttgir"]) is skip_dense_routing


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a Triton GPU")
@pytest.mark.parametrize("distributed", [False, True])
@pytest.mark.parametrize("route_stride", [1, 3])
@pytest.mark.parametrize("tile_stride", [1, 64])
@pytest.mark.parametrize("mode", ["routed", "dense-query", "route-free"])
def test_tile_offset_traverses_sparse_prefix_and_dense_suffix(
    distributed, route_stride, mode, tile_stride
):
    skip_dense_routing = mode == "route-free"
    use_routes = mode == "routed"
    # The unused strided entries are invalid tile indices and must not be selected.
    routes = torch.full((3 * route_stride,), 65535, dtype=torch.uint16, device="cuda")
    routes[::route_stride] = torch.tensor([5, 1, 6], dtype=torch.uint16, device="cuda")
    expected = [5, 1, 6, 7, 8, 9] if use_routes else list(range(10))
    if skip_dense_routing:
        routes = routes[:0]  # No route allocation/load is needed in this specialization.
    output = torch.empty(len(expected), dtype=torch.int32, device="cuda")
    _tile_offset_kernel[(1 if distributed else len(expected),)](
        routes,
        output,
        0 if skip_dense_routing else 3,
        3 if use_routes else 7,
        7,
        route_stride,
        len(expected),
        use_routes,
        distributed,
        skip_dense_routing,
        tile_stride,
        num_warps=4,
    )
    torch.testing.assert_close(
        output,
        torch.tensor(expected, dtype=torch.int32, device="cuda") * tile_stride,
        rtol=0,
        atol=0,
    )
