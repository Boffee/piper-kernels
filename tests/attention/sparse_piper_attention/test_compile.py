"""Offline compile checks for sparse Piper routing, scoring, summary, and shared Gluon helpers."""

import math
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
from piper_kernels.attention._kernels.piper.kernels import (
    conservative_value_log_scale_bound,
    tile_offset,
)
from piper_kernels.attention._piper._amd import backend as amd_backend
from piper_kernels.attention._piper._nvidia import backend as nv_backend
from piper_kernels.attention._piper.contracts import MinmaxScoreInputs
from piper_kernels.attention._piper.kernels import (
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


@pytest.mark.parametrize(
    ("target", "block_k", "has_force"),
    [
        *(
            pytest.param(
                target,
                bk,
                hf,
                marks=REQUIRES_LINUX_HIP if target.backend == "hip" else (),
                id=f"{target.backend}-{target.arch}-k{bk}-f{int(hf)}",
            )
            for target in (cuda_target(120), hip_target("gfx1201"))
            for bk in SINGLE_LOAD_BLOCK_SIZES
            for hf in (False, True)
        ),
        pytest.param(cuda_target(89), SINGLE_LOAD_BLOCK_SIZES[0], False, id="cuda-89-min-noforce"),
        pytest.param(cuda_target(89), SINGLE_LOAD_BLOCK_SIZES[-1], True, id="cuda-89-max-force"),
    ],
)
def test_single_load_radix_route_selection_compiles_for_supported_targets(
    target, block_k, has_force
):
    _compile_route_kernel(
        sparse_piper_single_load_radix_select_packed_routes_kernel,
        target,
        {"block_k": block_k, "has_force": has_force},
    )


def _compile_minmax_scores(  # noqa: PLR0913
    target: GPUTarget,
    *,
    block_m: int,
    block_n: int,
    block_k: int,
    has_score_scale: bool,
    specialization: str,
    query_heads_per_kv_head: int,
    head_dim: int = 128,
    lds_only_fences: bool = False,
    max_vgpr_spills: int | None = 0,
    max_private_scratch_bytes: int | None = 0,
):
    constants = {
        "query_heads_per_kv_head": query_heads_per_kv_head,
        "head_dim": head_dim,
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


# Covering matrix over (query_blocks, q_per_kv, has_score_scale, specialization):
# tests both query_blocks tiers, GQA=1/3, score_scale on/off, and all 3 alignment specializations
# without multiplying orthogonal flags into a 24-case Cartesian product.
_AMD_MINMAX_CASES = [
    pytest.param(64, 1, False, "generic", id="qb64-g1-noscale-generic"),
    pytest.param(64, 3, True, "generic", id="qb64-g3-scale-generic"),
    pytest.param(64, 1, True, "h3_full_chunk", id="qb64-g1-scale-full"),
    pytest.param(64, 3, False, "h3_full_chunk", id="qb64-g3-noscale-full"),
    pytest.param(64, 3, True, "h3_tail_chunk", id="qb64-g3-scale-tail"),
    pytest.param(128, 1, True, "generic", id="qb128-g1-scale-generic"),
    pytest.param(128, 3, False, "h3_full_chunk", id="qb128-g3-noscale-full"),
    pytest.param(128, 1, False, "h3_tail_chunk", id="qb128-g1-noscale-tail"),
    pytest.param(128, 3, True, "h3_tail_chunk", id="qb128-g3-scale-tail"),
]

# On SM120, query_blocks=64 and 128 resolve to the identical schedule; test 6 covering combos.
_SM120_MINMAX_CASES = [
    pytest.param(64, 1, False, "generic", id="qb64-g1-noscale-generic"),
    pytest.param(64, 3, True, "generic", id="qb64-g3-scale-generic"),
    pytest.param(64, 1, True, "h3_full_chunk", id="qb64-g1-scale-full"),
    pytest.param(128, 3, False, "h3_full_chunk", id="qb128-g3-noscale-full"),
    pytest.param(128, 1, False, "h3_tail_chunk", id="qb128-g1-noscale-tail"),
    pytest.param(128, 3, True, "h3_tail_chunk", id="qb128-g3-scale-tail"),
]


@REQUIRES_LINUX_HIP
@pytest.mark.parametrize(
    ("query_blocks", "query_heads_per_kv_head", "has_score_scale", "specialization"),
    _AMD_MINMAX_CASES,
)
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


@pytest.mark.parametrize(
    ("query_blocks", "query_heads_per_kv_head", "has_score_scale", "specialization"),
    _SM120_MINMAX_CASES,
)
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
@pytest.mark.parametrize(
    ("head_dim", "query_summary", "mean_pool_summary", "padded"),
    [
        *(
            pytest.param(128, qs, mps, pad, id=f"d128-q{int(qs)}-m{int(mps)}-p{int(pad)}")
            for qs, mps in ((True, False), (False, False), (True, True), (False, True))
            for pad in (False, True)
        ),
        *(
            pytest.param(hd, qs, mps, pad, id=f"d{hd}-q{int(qs)}-m{int(mps)}-p{int(pad)}")
            for hd in (64, 256)
            for qs, mps, pad in (
                (True, False, False),
                (False, False, True),
                (True, True, True),
                (False, True, False),
            )
        ),
    ],
)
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


# --- Shared Gluon tile-offset and value-scale primitive compile and parity tests ---


@gluon.jit
def _tile_offset_kernel(
    routes,
    output,
    routed_count,
    selected_count,
    sparse_blocks,
    route_stride,
    count,
    use_routes,
    distributed: gl.constexpr,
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
    )
    gl.store(output + position, tile, position < count)


@pytest.mark.parametrize("distributed", [False, True])
@pytest.mark.parametrize(
    "target",
    [cuda_target(120), pytest.param(hip_target("gfx1201"), marks=REQUIRES_LINUX_HIP)],
)
def test_tile_offset_compiles_for_both_backends(target, distributed):
    constants = {"distributed": distributed}
    signature = {name: "i32" for name in _tile_offset_kernel.arg_names if name not in constants}
    signature.update(routes="*u16", output="*i32", use_routes="i1")
    compiled = triton.compile(
        GluonASTSource(_tile_offset_kernel, signature, constexprs=constants),
        target=target,
        options={"num_warps": 4},
    )
    assert "tt.load" in compiled.asm["ttgir"]


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a Triton GPU")
@pytest.mark.parametrize("distributed", [False, True])
@pytest.mark.parametrize("route_stride", [1, 3])
@pytest.mark.parametrize("mode", ["routed", "dense-query"])
def test_tile_offset_traverses_sparse_prefix_and_dense_suffix(distributed, route_stride, mode):
    use_routes = mode == "routed"
    # The unused strided entries are invalid tile indices and must not be selected.
    routes = torch.full((3 * route_stride,), 65535, dtype=torch.uint16, device="cuda")
    routes[::route_stride] = torch.tensor([5, 1, 6], dtype=torch.uint16, device="cuda")
    expected = [5, 1, 6, 7, 8, 9] if use_routes else list(range(10))
    output = torch.empty(len(expected), dtype=torch.int32, device="cuda")
    _tile_offset_kernel[(1 if distributed else len(expected),)](
        routes,
        output,
        3,
        3 if use_routes else 7,
        7,
        route_stride,
        len(expected),
        use_routes,
        distributed,
        num_warps=4,
    )
    torch.testing.assert_close(
        output,
        torch.tensor(expected, dtype=torch.int32, device="cuda"),
        rtol=0,
        atol=0,
    )


@gluon.jit
def _value_log_scale_bound_kernel(input_ptr, output_ptr, elements: gl.constexpr):
    layout: gl.constexpr = gl.BlockedLayout([2], [32], [4], [0])
    offsets = gl.program_id(0) * 256 + gl.arange(0, 256, layout)
    mask = offsets < elements
    multipliers = gl.load(input_ptr + offsets, mask=mask)
    bounds = conservative_value_log_scale_bound(multipliers)
    gl.store(output_ptr + offsets, bounds, mask=mask)


@pytest.mark.parametrize(
    "target",
    [cuda_target(120), pytest.param(hip_target("gfx1201"), marks=REQUIRES_LINUX_HIP)],
)
def test_value_log_scale_bound_compiles_for_both_backends(target) -> None:
    compiled = triton.compile(
        GluonASTSource(
            _value_log_scale_bound_kernel,
            {"input_ptr": "*fp32", "output_ptr": "*fp32"},
            constexprs={"elements": 256},
        ),
        target=target,
        options={"num_warps": 4},
    )
    assert "tt.store" in compiled.asm["ttgir"]


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a Triton GPU")
def test_derived_value_log_scale_is_conservative_for_all_fp32_mantissas() -> None:
    mantissa_count = 1 << 23
    mantissas = torch.arange(mantissa_count, device="cuda", dtype=torch.int32)
    for exponent in (1, 2, 126, 127, 128, 191, 253, 254):
        multipliers = (mantissas | (exponent << 23)).view(torch.float32)
        bounds = torch.empty_like(multipliers)

        _value_log_scale_bound_kernel[(triton.cdiv(mantissa_count, 256),)](
            multipliers,
            bounds,
            elements=mantissa_count,
            num_warps=4,
        )
        exact = torch.log2(multipliers) - math.log2(255.0)
        gap = bounds - exact

        assert gap.min().item() >= 0.0
        assert gap.max().item() < 0.087
