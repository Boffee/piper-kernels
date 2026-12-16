"""Offline NVIDIA + AMD RDNA4 Triton compilation and zero-spill tests for ``SlotDirectory`` ops."""

from __future__ import annotations

import pytest
from _compile_resources import (
    REQUIRES_LINUX_HIP,
    compile_and_assert_zero_spills,
    cuda_target,
    hip_target,
)
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from piper_kernels.cache._slot_cache import kernels as cache_kernels

_OFFLINE_TARGETS = [
    *[cuda_target(arch) for arch in (80, 120)],
    pytest.param(hip_target("gfx1201"), marks=REQUIRES_LINUX_HIP),
]


@pytest.mark.parametrize("target", _OFFLINE_TARGETS)
@pytest.mark.parametrize("multi_tier", [False, True])
@pytest.mark.parametrize("multi_tile", [False, True])
def test_directory_plan_fetch_compiles_zero_spills(
    target: GPUTarget, multi_tier: bool, multi_tile: bool
) -> None:
    """Compile ``slot_cache_directory_plan_fetch_kernel`` offline on NVIDIA and AMD RDNA4."""
    cm = ".cg" if target.backend == "hip" and multi_tile else ""
    num_warps = 8 if multi_tile else 1
    sig = {
        "requested_ids_ptr": "*i32",
        "item_to_slot_ptr": "*i32",
        "slot_to_item_ptr": "*i32",
        "scratch_items_ptr": "*i32",
        "ewma_ptr": "*fp32",
        "ewma_state_ptr": "*i64",
        "item_tier_ptr": "*i32",
        "tier_ranges_ptr": "*i32",
        "seen_miss_ptr": "*u8",
        "miss_buf_ptr": "*i32",
        "out_miss_items_ptr": "*i32",
        "out_dst_slots_ptr": "*i32",
        "out_num_misses_ptr": "*i32",
        "out_slots_ptr": "*i32",
        "num_requested": "i32",
        "num_items": "i32",
        "item_offset": "i32",
        "item_count": "i32",
        "num_resident": "i32",
        "num_scratch": "i32",
        "slot_base": "i32",
        "max_promote": "i32",
        "max_plan": "i32",
        "decay": "fp32",
        "hysteresis": "fp32",
        "num_tiers": "i32",
        "do_decay": "constexpr",
        "promote": "constexpr",
        "has_item_tier": "constexpr",
        "multi_tier": "constexpr",
        "multi_tile": "constexpr",
        "block_q": "constexpr",
        "block_scan": "constexpr",
        "cm": "constexpr",
    }
    constexprs: dict[str, object] = {
        "do_decay": True,
        "promote": True,
        "has_item_tier": multi_tier,
        "multi_tier": multi_tier,
        "multi_tile": multi_tile,
        "block_q": 512 if multi_tile else 64,
        "block_scan": 512 if multi_tile else 64,
        "cm": cm,
    }
    src = ASTSource(
        cache_kernels.slot_cache_directory_plan_fetch_kernel, sig, constexprs=constexprs, attrs={}
    )
    compile_and_assert_zero_spills(src, target, options={"num_warps": num_warps})


@pytest.mark.parametrize("target", _OFFLINE_TARGETS)
@pytest.mark.parametrize("multi_tile", [False, True])
def test_directory_plan_waves_and_build_wave_map_compile_zero_spills(
    target: GPUTarget, multi_tile: bool
) -> None:
    """Compile host-less wave planner and wave-map builder offline on NVIDIA and AMD RDNA4."""
    cm = ".cg" if target.backend == "hip" and multi_tile else ""
    num_warps = 8 if multi_tile else 1
    use_pdl = target.backend == "cuda" and int(target.arch) >= 120
    waves_sig = {
        "requested_ids_ptr": "*i32",
        "item_to_slot_ptr": "*i32",
        "scratch_items_ptr": "*i32",
        "ewma_ptr": "*fp32",
        "ewma_state_ptr": "*i64",
        "item_tier_ptr": "*i32",
        "seen_miss_ptr": "*u8",
        "out_miss_items_ptr": "*i32",
        "out_num_misses_ptr": "*i32",
        "num_requested": "i32",
        "num_items": "i32",
        "item_offset": "i32",
        "item_count": "i32",
        "num_resident": "i32",
        "num_scratch": "i32",
        "slot_base": "i32",
        "num_tiers": "i32",
        "miss_cap": "i32",
        "decay": "fp32",
        "update_stats": "constexpr",
        "do_decay": "constexpr",
        "has_item_tier": "constexpr",
        "multi_tile": "constexpr",
        "block_q": "constexpr",
        "block_scan": "constexpr",
        "cm": "constexpr",
        "use_pdl": "constexpr",
    }
    waves_src = ASTSource(
        cache_kernels.slot_cache_directory_plan_waves_kernel,
        waves_sig,
        constexprs={
            "update_stats": True,
            "do_decay": True,
            "has_item_tier": True,
            "multi_tile": multi_tile,
            "block_q": 512 if multi_tile else 64,
            "block_scan": 512 if multi_tile else 64,
            "cm": cm,
            "use_pdl": use_pdl,
        },
        attrs={},
    )
    compile_and_assert_zero_spills(waves_src, target, options={"num_warps": num_warps})

    if not multi_tile:
        map_sig = {
            "miss_items_ptr": "*i32",
            "num_misses_ptr": "*i32",
            "wave_to_slot_ptr": "*i32",
            "num_items": "i32",
            "miss_cap": "i32",
            "num_resident": "i32",
            "buf_offset": "i32",
            "buf_size": "i32",
            "slot_base": "i32",
            "wave_idx": "i32",
            "block": "constexpr",
            "cm": "constexpr",
            "use_pdl": "constexpr",
        }
        map_src = ASTSource(
            cache_kernels.slot_cache_build_wave_map_kernel,
            map_sig,
            constexprs={"block": 512, "cm": "", "use_pdl": use_pdl},
            attrs={},
        )
        compile_and_assert_zero_spills(map_src, target, options={"num_warps": 1})


@pytest.mark.parametrize("target", _OFFLINE_TARGETS)
@pytest.mark.parametrize("has_dst_slots", [True, False])
@pytest.mark.parametrize("slab_flags", [0, 3])
def test_scatter_slabs_compiles_zero_spills(
    target: GPUTarget, has_dst_slots: bool, slab_flags: int
) -> None:
    """Compile ``slot_cache_scatter_slabs_u32_kernel`` offline on NVIDIA and AMD RDNA4."""
    sig = {
        "src0_ptr": "*u8",
        "dst0_ptr": "*u8",
        "do0_ptr": "*i64",
        "ib0_ptr": "*i32",
        "bytes0": "i32",
        "ss0": "i32",
        "ds0": "i32",
        "tiles0": "i32",
        "src1_ptr": "*u8",
        "dst1_ptr": "*u8",
        "do1_ptr": "*i64",
        "ib1_ptr": "*i32",
        "bytes1": "i32",
        "ss1": "i32",
        "ds1": "i32",
        "tiles1": "i32",
        "src2_ptr": "*u8",
        "dst2_ptr": "*u8",
        "do2_ptr": "*i64",
        "ib2_ptr": "*i32",
        "bytes2": "i32",
        "ss2": "i32",
        "ds2": "i32",
        "item_ids_ptr": "*i32",
        "dst_slots_ptr": "*i32",
        "num_items_ptr": "*i32",
        "plan_cap": "i32",
        "num_dst_slots": "i32",
        "num_item_bytes": "i32",
        "slice_start": "i32",
        "slice_len": "i32",
        "dst_slot_start": "i32",
        "total_tiles": "i32",
        "n_slabs": "constexpr",
        "slab_flags": "constexpr",
        "has_dst_slots": "constexpr",
        "block_w": "constexpr",
    }
    attrs: dict[tuple[int, ...], list[tuple[str, int]]] = (
        {(idx,): [("tt.divisibility", 16)] for idx in (0, 1, 4, 5, 6)} if slab_flags == 0 else {}
    )
    src = ASTSource(
        cache_kernels.slot_cache_scatter_slabs_u32_kernel,
        sig,
        constexprs={
            "n_slabs": 1,
            "slab_flags": slab_flags,
            "has_dst_slots": has_dst_slots,
            "block_w": 4096,
        },
        attrs=attrs,
    )
    compiled = compile_and_assert_zero_spills(src, target, options={"num_warps": 8})
    if target.backend == "cuda" and slab_flags == 0:
        ptx = compiled.asm["ptx"]
        assert ("ld.global.v4" in ptx) or ("ld.global.b128" in ptx)
        assert ("st.global.v4" in ptx) or ("st.global.b128" in ptx)
