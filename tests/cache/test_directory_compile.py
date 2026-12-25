"""Offline NVIDIA + AMD RDNA4 Triton compilation and zero-spill tests for ``cache`` kernels."""

from __future__ import annotations

import re

import pytest
from _compile_resources import (
    REQUIRES_LINUX_HIP,
    compile_and_assert_zero_spills,
    cuda_target,
    hip_target,
)
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.cache._slot_cache import kernels as cache_kernels
from piper_kernels.cache._slot_cache._amd import backend as amd_backend
from piper_kernels.cache._slot_cache._nvidia import backend as nv_backend
from piper_kernels.cache._slot_cache.contracts import SlotCacheBackend, SlotCacheInputs


def _backend_for(target: GPUTarget) -> tuple[AcceleratorTarget, SlotCacheBackend]:
    acc = AcceleratorTarget.from_compiler_target(target)
    return acc, (nv_backend.BACKEND if acc.is_nvidia_cuda else amd_backend.BACKEND)


def _compile_opts(num_warps: int, maxnreg: int | None = None) -> dict[str, object]:
    opts: dict[str, object] = {"num_warps": num_warps}
    if maxnreg is not None:
        opts["maxnreg"] = maxnreg
    return opts


@pytest.mark.parametrize(
    ("target", "multi_tier", "multi_tile", "block_q", "has_evict_out"),
    [
        *(
            pytest.param(
                target,
                mtier,
                mtile,
                bq,
                evict,
                marks=REQUIRES_LINUX_HIP if target.backend == "hip" else (),
                id=f"{target.backend}-{target.arch}-t{int(mtier)}-m{int(mtile)}-q{bq}-e{int(evict)}",
            )
            for target in (cuda_target(120), hip_target("gfx1201"))
            for mtier in (False, True)
            for mtile, bq in ((False, 64), (False, 512), (True, 512))
            for evict in (False, True)
        ),
        pytest.param(cuda_target(120), False, False, 16, True, id="cuda-120-q16-canary"),
        pytest.param(cuda_target(80), True, False, 512, True, id="cuda-80-q512-canary"),
        pytest.param(cuda_target(80), True, True, 512, True, id="cuda-80-mt-canary"),
    ],
)
def test_directory_plan_fetch_compiles_zero_spills(
    target: GPUTarget,
    multi_tier: bool,
    multi_tile: bool,
    block_q: int,
    has_evict_out: bool,
) -> None:
    """Compile ``slot_cache_directory_plan_fetch_kernel`` offline on NVIDIA and AMD RDNA4."""
    acc, be = _backend_for(target)
    ewma_plan = be.plan_ewma(
        acc, SlotCacheInputs(num_requested=513 if multi_tile else block_q, max_copies=16)
    )
    assert ewma_plan.block_q == block_q
    assert ewma_plan.multi_tile is multi_tile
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
        "out_evicted_items_ptr": "*i32",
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
        "max_ops": "i32",
        "max_plan": "i32",
        "decay": "fp32",
        "hysteresis": "fp32",
        "num_tiers": "i32",
        "do_decay": "constexpr",
        "promote": "constexpr",
        "has_item_tier": "constexpr",
        "multi_tier": "constexpr",
        "multi_tile": "constexpr",
        "has_evict_out": "constexpr",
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
        "has_evict_out": has_evict_out,
        "block_q": ewma_plan.block_q,
        "block_scan": ewma_plan.block_scan,
        "cm": ewma_plan.cache_modifier,
    }
    src = ASTSource(
        cache_kernels.slot_cache_directory_plan_fetch_kernel,
        sig,
        constexprs=constexprs,
        attrs={},
    )
    compile_and_assert_zero_spills(
        src, target, options=_compile_opts(ewma_plan.num_warps, ewma_plan.maxnreg)
    )


@pytest.mark.parametrize(
    ("target", "multi_tile"),
    [
        pytest.param(cuda_target(120), False, id="cuda-120-single"),
        pytest.param(cuda_target(120), True, id="cuda-120-multi"),
        pytest.param(
            hip_target("gfx1201"), False, marks=REQUIRES_LINUX_HIP, id="hip-gfx1201-single"
        ),
        pytest.param(hip_target("gfx1201"), True, marks=REQUIRES_LINUX_HIP, id="hip-gfx1201-multi"),
        pytest.param(cuda_target(80), False, id="cuda-80-canary"),
    ],
)
def test_directory_plan_waves_and_build_wave_map_compile_zero_spills(
    target: GPUTarget, multi_tile: bool
) -> None:
    """Compile host-less wave planner and wave-map builder offline on NVIDIA and AMD RDNA4."""
    acc, be = _backend_for(target)
    ewma_plan = be.plan_ewma(acc, SlotCacheInputs(num_requested=513 if multi_tile else 64))
    opts = _compile_opts(ewma_plan.num_warps, ewma_plan.maxnreg)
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
            "multi_tile": ewma_plan.multi_tile,
            "block_q": ewma_plan.block_q,
            "block_scan": ewma_plan.block_scan,
            "cm": ewma_plan.cache_modifier,
            "use_pdl": ewma_plan.use_pdl,
        },
        attrs={},
    )
    compile_and_assert_zero_spills(waves_src, target, options=opts)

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
            constexprs={
                "block": ewma_plan.block_scan,
                "cm": ewma_plan.cache_modifier,
                "use_pdl": ewma_plan.use_pdl,
            },
            attrs={},
        )
        compile_and_assert_zero_spills(map_src, target, options=opts)


@pytest.mark.parametrize(
    ("target", "has_evict_out"),
    [
        pytest.param(cuda_target(120), False, id="cuda-120-no-evict"),
        pytest.param(cuda_target(120), True, id="cuda-120-evict"),
        pytest.param(
            hip_target("gfx1201"), False, marks=REQUIRES_LINUX_HIP, id="hip-gfx1201-no-evict"
        ),
        pytest.param(hip_target("gfx1201"), True, marks=REQUIRES_LINUX_HIP, id="hip-gfx1201-evict"),
        pytest.param(cuda_target(80), True, id="cuda-80-evict-canary"),
    ],
)
def test_s3_fifo_plan_fetch_compiles_zero_spills(target: GPUTarget, has_evict_out: bool) -> None:
    """Compile host-less S3-FIFO fetch planner kernel offline on NVIDIA and AMD RDNA4."""
    acc, be = _backend_for(target)
    s3_plan = be.plan_s3_fifo(acc, SlotCacheInputs(num_requested=64, max_copies=16, use_pdl=True))
    fetch_sig = {
        "requested_ids_ptr": "*i32",
        "item_to_slot_ptr": "*i32",
        "slot_to_item_ptr": "*i32",
        "scratch_items_ptr": "*i32",
        "step_ptr": "*i64",
        "s3_state_ptr": "*i32",
        "s3_flags_ptr": "*u8",
        "s3_stamp_ptr": "*i64",
        "ws_ptr": "*i32",
        "out_miss_items_ptr": "*i32",
        "out_dst_slots_ptr": "*i32",
        "out_evicted_items_ptr": "*i32",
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
        "max_ops": "i32",
        "max_plan": "i32",
        "nr_stride": "i32",
        "promote": "constexpr",
        "has_evict_out": "constexpr",
        "cm": "constexpr",
        "use_pdl": "constexpr",
        "block": "constexpr",
        "batch_w": "constexpr",
        "scan_w": "constexpr",
    }
    fetch_src = ASTSource(
        cache_kernels.slot_cache_s3_fifo_plan_fetch_kernel,
        fetch_sig,
        constexprs={
            "promote": True,
            "has_evict_out": has_evict_out,
            "cm": s3_plan.cache_modifier,
            "use_pdl": s3_plan.use_pdl,
            "block": s3_plan.block_w,
            "batch_w": s3_plan.block_w,
            "scan_w": s3_plan.block_w,
        },
        attrs={},
    )
    compile_and_assert_zero_spills(
        fetch_src, target, options=_compile_opts(s3_plan.num_warps, s3_plan.maxnreg)
    )


@pytest.mark.parametrize(
    "target",
    [
        pytest.param(cuda_target(120), id="cuda-120"),
        pytest.param(cuda_target(80), id="cuda-80"),
        pytest.param(hip_target("gfx1201"), marks=REQUIRES_LINUX_HIP, id="hip-gfx1201"),
    ],
)
def test_s3_fifo_plan_put_compiles_zero_spills(target: GPUTarget) -> None:
    """Compile host-less S3-FIFO put planner kernel offline on NVIDIA and AMD RDNA4."""
    acc, be = _backend_for(target)
    s3_plan = be.plan_s3_fifo(acc, SlotCacheInputs(num_requested=64, max_copies=16, use_pdl=True))
    put_sig = {
        "item_ids_ptr": "*i32",
        "item_to_slot_ptr": "*i32",
        "slot_to_item_ptr": "*i32",
        "scratch_items_ptr": "*i32",
        "step_ptr": "*i64",
        "s3_state_ptr": "*i32",
        "s3_flags_ptr": "*u8",
        "s3_stamp_ptr": "*i64",
        "ws_ptr": "*i32",
        "out_src_indices_ptr": "*i32",
        "out_dst_slots_ptr": "*i32",
        "out_evict_items_ptr": "*i32",
        "out_num_ops_ptr": "*i32",
        "out_slots_ptr": "*i32",
        "num_put": "i32",
        "num_items": "i32",
        "item_offset": "i32",
        "item_count": "i32",
        "num_resident": "i32",
        "num_scratch": "i32",
        "slot_base": "i32",
        "max_plan": "i32",
        "np_stride": "i32",
        "admit": "constexpr",
        "cm": "constexpr",
        "use_pdl": "constexpr",
        "block": "constexpr",
        "batch_w": "constexpr",
        "scan_w": "constexpr",
    }
    put_src = ASTSource(
        cache_kernels.slot_cache_s3_fifo_plan_put_kernel,
        put_sig,
        constexprs={
            "admit": True,
            "cm": s3_plan.cache_modifier,
            "use_pdl": s3_plan.use_pdl,
            "block": s3_plan.block_w,
            "batch_w": s3_plan.block_w,
            "scan_w": s3_plan.block_w,
        },
        attrs={},
    )
    compile_and_assert_zero_spills(
        put_src, target, options=_compile_opts(s3_plan.num_warps, s3_plan.maxnreg)
    )


@pytest.mark.parametrize(
    ("target", "mode", "doorbell_shapes"),
    [
        *(
            pytest.param(
                target,
                mode,
                ((16, True), (64, True), (64, False), (256, True)),
                marks=REQUIRES_LINUX_HIP if target.backend == "hip" else (),
                id=f"{target.backend}-{target.arch}-{mode}",
            )
            for target in (cuda_target(120), hip_target("gfx1201"))
            for mode in ("h2d", "swap", "put_evict")
        ),
        pytest.param(
            cuda_target(80),
            "swap",
            ((64, True), (256, True)),
            id="cuda-80-swap-canary",
        ),
    ],
)
def test_mailbox_doorbell_and_exchange_compile_zero_spills(
    target: GPUTarget,
    mode: str,
    doorbell_shapes: tuple[tuple[int, bool], ...],
) -> None:
    """Compile doorbell and vectorized multi-slab exchange kernels offline with zero spills."""
    use_pdl = target.backend == "cuda" and int(target.arch) >= 120
    has_fetch = mode in ("h2d", "swap")
    has_evict = mode in ("swap", "put_evict")
    has_put = mode == "put_evict"

    doorbell_sig = {
        "ring_ptr_ptr": "*i64",
        "state_ptr": "*i64",
        "scratch_ptrs_ptr": "*i64",
        "fetch_items_ptr": "*i32",
        "evict_items_ptr": "*i32",
        "slots_ptr": "*i32",
        "num_ops_ptr": "*i32",
        "plan_cap": "i32",
        "slice_start": "i32",
        "slice_len": "i32",
        "slot_start": "i32",
        "prom_limit": "i32",
        "tag": "i32",
        "flags": "i32",
        "timeout_ns": "i64",
        "num_ring_slots": "i32",
        "slot_stride_bytes": "i64",
        "off_evict_items": "i64",
        "off_promoted_flags": "i64",
        "off_src_ptrs": "i64",
        "off_dst_ptrs": "i64",
        "n_slabs": "i32",
        "max_items": "i32",
        "max_slabs": "i32",
        "tile": "constexpr",
        "has_fetch": "constexpr",
        "has_evict": "constexpr",
        "has_slots": "constexpr",
        "do_submit": "constexpr",
        "do_wait": "constexpr",
        "use_pdl": "constexpr",
        "accelerator_backend": "constexpr",
    }
    # Verify min tile (16), default (64, slots on/off), and tiled max_items up to 2048 (tile=256)
    # across sync (True, True), submit-only (True, False), and wait-only (False, True) phases.
    for tile, has_slots in doorbell_shapes:
        phases = (
            ((True, True), (True, False), (False, True))
            if (tile in (64, 256) and has_slots)
            else ((True, True),)
        )
        for do_submit, do_wait in phases:
            doorbell_src = ASTSource(
                cache_kernels.slot_cache_mailbox_doorbell_kernel,
                doorbell_sig,
                constexprs={
                    "tile": tile,
                    "has_fetch": has_fetch,
                    "has_evict": has_evict,
                    "has_slots": has_slots and do_submit,
                    "do_submit": do_submit,
                    "do_wait": do_wait,
                    "use_pdl": use_pdl and do_wait,
                    "accelerator_backend": target.backend,
                },
                attrs={},
            )
            compiled = compile_and_assert_zero_spills(
                doorbell_src, target, options={"num_warps": 4}
            )
            if target.backend == "cuda":
                asm = compiled.asm["ptx"]
                entry = asm[asm.index("{") :]
                bar_m = re.search(r"\bbar\.sync\b", entry)
                early_m = re.search(
                    r"\b(?:bra(?:\.uni)?|st\.(?:global|release|relaxed)|atom\.)", entry
                )
            else:
                asm = compiled.asm["amdgcn"]
                entry = asm[asm.index("slot_cache_mailbox_doorbell_kernel:") :]
                bar_m = re.search(r"\bs_barrier(?:_wait)?\b", entry)
                early_m = re.search(r"\b(?:s_c?branch\w*|global_(?:store|atomic)\w*)\b", entry)
            assert bar_m is not None
            assert early_m is not None
            assert bar_m.start() < early_m.start(), (
                f"doorbell ({target.backend} {target.arch}, submit={do_submit}, wait={do_wait}) "
                "must execute an entry CTA barrier before branching or mutating mailbox state"
            )

    ex_sig = {
        "slab0_ptr": "*u8",
        "so0_ptr": "*i64",
        "ib0_ptr": "*i32",
        "put0_ptr": "*u8",
        "bytes0": "i32",
        "ss0": "i32",
        "ps0": "i32",
        "tiles0": "i32",
        "slab1_ptr": "*u8",
        "so1_ptr": "*i64",
        "ib1_ptr": "*i32",
        "put1_ptr": "*u8",
        "bytes1": "i32",
        "ss1": "i32",
        "ps1": "i32",
        "tiles1": "i32",
        "slab2_ptr": "*u8",
        "so2_ptr": "*i64",
        "ib2_ptr": "*i32",
        "put2_ptr": "*u8",
        "bytes2": "i32",
        "ss2": "i32",
        "ps2": "i32",
        "ring_ptr_ptr": "*i64",
        "state_ptr": "*i64",
        "scratch_ptrs_ptr": "*i64",
        "fetch_items_ptr": "*i32",
        "evict_items_ptr": "*i32",
        "slots_ptr": "*i32",
        "src_indices_ptr": "*i32",
        "num_ops_ptr": "*i32",
        "plan_cap": "i32",
        "num_vram_slots": "i32",
        "num_item_bytes": "i32",
        "num_put_rows": "i32",
        "slice_start": "i32",
        "slice_len": "i32",
        "slot_start": "i32",
        "slab_offset": "i32",
        "total_tiles": "i32",
        "num_blocks": "i32",
        "num_ring_slots": "i32",
        "slot_stride_bytes": "i64",
        "max_items": "i32",
        "max_slabs": "i32",
        "n_slabs": "constexpr",
        "slab_flags": "constexpr",
        "has_fetch": "constexpr",
        "has_evict": "constexpr",
        "has_put": "constexpr",
        "has_slots": "constexpr",
        "has_src_indices": "constexpr",
        "signal_done": "constexpr",
        "use_pdl": "constexpr",
        "block_w": "constexpr",
        "accelerator_backend": "constexpr",
    }
    # slab_flags bit 0 = has_offsets, bit 1 = has_item_bytes, bit 2 = is_vec16 (128-bit vector).
    # Covers 2-D vec16 (4), offset-indexed + item_bytes + vec16 (7), and 4B offset fallback (3).
    slab_flags = 4 if mode == "h2d" else (7 if mode == "swap" else 3)
    attrs: dict[tuple[int, ...], list[tuple[str, int]]] = (
        {(idx,): [("tt.divisibility", 16)] for idx in (0, 3, 4, 5, 6)}
        if (slab_flags & 4) != 0
        else {}
    )
    acc, be = _backend_for(target)
    tr_plan = be.plan_transfer(
        acc, SlotCacheInputs(max_copies=16, max_slot_bytes=65536, use_pdl=True)
    )
    ex_src = ASTSource(
        cache_kernels.slot_cache_exchange_slabs_u32_kernel,
        ex_sig,
        constexprs={
            "n_slabs": 1,
            "slab_flags": slab_flags,
            "has_fetch": has_fetch,
            "has_evict": has_evict,
            "has_put": has_put,
            "has_slots": True,
            "has_src_indices": has_put,
            "signal_done": True,
            "use_pdl": tr_plan.use_pdl,
            "block_w": tr_plan.block_words,
            "accelerator_backend": target.backend,
        },
        attrs=attrs,
    )
    compiled = compile_and_assert_zero_spills(
        ex_src, target, options={"num_warps": tr_plan.num_warps}
    )
    if mode == "swap":
        ex3_src = ASTSource(
            cache_kernels.slot_cache_exchange_slabs_u32_kernel,
            ex_sig,
            constexprs={
                **ex_src.constants,
                "n_slabs": 3,
                "slab_flags": 4 | (7 << 3) | (3 << 6),
            },
            attrs=attrs,
        )
        compile_and_assert_zero_spills(ex3_src, target, options={"num_warps": tr_plan.num_warps})
    if (slab_flags & 4) != 0:
        if target.backend == "cuda":
            ptx = compiled.asm["ptx"]
            assert (
                ("ld.global.cs.v4" in ptx) or ("ld.global.v4" in ptx) or ("ld.global.b128" in ptx)
            )
            assert (
                ("st.global.cs.v4" in ptx) or ("st.global.v4" in ptx) or ("st.global.b128" in ptx)
            )
        else:
            amdgcn = compiled.asm["amdgcn"]
            assert "global_load_b128" in amdgcn
            assert "global_store_b128" in amdgcn
