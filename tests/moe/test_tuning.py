"""Unit tests for V2 closed-vocabulary MoE tuning tables, invariants, and vendor backends."""

from __future__ import annotations

from dataclasses import replace
from functools import partial

import pytest

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning import (
    BlockConfig,
    DispatchThreshold,
    TileConfig,
    TraitTable,
    WarpTileConfig,
    WaveSchedule,
    WaveTile,
)
from piper_kernels.ops._linear.convrot.trellis.contracts import default_w8a8_scratch_budget
from piper_kernels.ops._moe import contracts as moe_contracts
from piper_kernels.ops._moe import dispatch as moe_dispatch
from piper_kernels.ops._moe._amd import backend as amd_backend
from piper_kernels.ops._moe._amd import tuning as amd_tuning
from piper_kernels.ops._moe._nvidia import backend as nv_backend
from piper_kernels.ops._moe._nvidia import tuning as nv_tuning


def test_nvidia_arch_tuning_invariants_and_rejections() -> None:
    """Verify NVIDIA V2 tuning tables across SM80..SM121 and strict SCHEMA rejections."""
    sm80 = nv_tuning.ARCH_TUNINGS["sm80"]
    sm120 = nv_tuning.ARCH_TUNINGS["sm120"]
    sm121 = nv_tuning.ARCH_TUNINGS["sm121"]

    for arch, exp_pdl in (
        ("sm80", False),
        ("sm86", False),
        ("sm89", False),
        ("sm120", True),
        ("sm121", True),
    ):
        assert AcceleratorTarget("cuda", arch).supports_pdl is exp_pdl
    for target_arch, exp_scratch in (
        (AcceleratorTarget("cuda", "sm120"), 64 * 1024 * 1024),
        (AcceleratorTarget("cuda", "sm121"), 32 * 1024 * 1024),
        (AcceleratorTarget("cuda", "sm89"), 32 * 1024 * 1024),
        (AcceleratorTarget("cuda", "sm80"), 32 * 1024 * 1024),
        (AcceleratorTarget("hip", "gfx1200"), 32 * 1024 * 1024),
        (AcceleratorTarget("hip", "gfx1201"), 32 * 1024 * 1024),
    ):
        assert default_w8a8_scratch_budget(target=target_arch) == exp_scratch
    assert sm80.int8_gemv.block_m == 8
    assert isinstance(sm120.trellis_up_swiglu, BlockConfig)
    assert sm120.trellis_up_swiglu.maxnreg == 64
    assert sm121.trellis_up_swiglu.maxnreg == 64
    assert set(sm120.trellis_down_fused.entries) == {(128,), (256,)}

    with pytest.raises(ValueError, match="Unsupported architecture"):
        nv_tuning.validate_tuning(sm120, arch="sm75")

    # Reject mismatched block_n != warps_n in int8_gemv and invalid rpw in int8_down_fused.
    with pytest.raises(ValueError, match="int8_gemv"):
        nv_tuning.validate_tuning(
            replace(sm120, int8_gemv=WarpTileConfig(8, 8, 128, 1, 4)), arch="sm120"
        )
    with pytest.raises(ValueError, match="int8_down_fused"):
        nv_tuning.validate_tuning(
            replace(sm120, int8_down_fused=WarpTileConfig(1, 16, 128, 1, 4)), arch="sm120"
        )

    # Reject unexpected bs=64 key or illegal num_warps in trellis_down_fused BlockConfig table.
    bad_df = TraitTable(
        traits=("block_size",),
        entries={
            **sm120.trellis_down_fused.entries,
            (64,): BlockConfig(2, 4, maxnreg=64),
        },
    )
    with pytest.raises(ValueError, match="trellis_down_fused"):
        nv_tuning.validate_tuning(replace(sm120, trellis_down_fused=bad_df), arch="sm120")

    # Reject empty, duplicate, or invalid warp-grid WaveSchedule in trellis_gemm.
    with pytest.raises(ValueError, match="non-empty"):
        nv_tuning.validate_tuning(replace(sm120, trellis_gemm=WaveSchedule(tiles=())), arch="sm120")
    t0 = WaveTile(sm120.trellis_gemm.tiles[0].config)
    with pytest.raises(ValueError, match="duplicate"):
        nv_tuning.validate_tuning(
            replace(sm120, trellis_gemm=WaveSchedule(tiles=(t0, t0))), arch="sm120"
        )
    with pytest.raises(ValueError, match="Trellis MoE GEMM"):
        nv_tuning.validate_tuning(
            replace(
                sm120,
                trellis_gemm=WaveSchedule(tiles=(WaveTile(WarpTileConfig(16, 32, 128, 2, 2)),)),
            ),
            arch="sm120",
        )

    # Reject inverted trellis_gemm_max_avg_m <= trellis_gemv_max_avg_m and invalid BlockConfig.
    with pytest.raises(ValueError, match="trellis_gemm_max_avg_m"):
        nv_tuning.validate_tuning(
            replace(
                sm120,
                trellis_gemv_max_avg_m=DispatchThreshold(limit=3),
                trellis_gemm_max_avg_m=DispatchThreshold(limit=3),
            ),
            arch="sm120",
        )
    with pytest.raises(ValueError, match="weighted_reduce"):
        nv_tuning.validate_tuning(replace(sm120, weighted_reduce=BlockConfig(128, 8)), arch="sm120")


def test_amd_arch_tuning_invariants_and_rejections() -> None:
    """Verify AMD gfx1200/gfx1201 V2 tuning values and strict RDNA4 SCHEMA rejections."""
    gfx1200 = amd_tuning.ARCH_TUNINGS["gfx1200"]
    gfx1201 = amd_tuning.ARCH_TUNINGS["gfx1201"]

    assert gfx1200 == gfx1201
    assert gfx1201.weighted_reduce.num_warps == 4
    assert {16, 32, 64, 128} <= {e.config.block_m for e in gfx1201.int8_gemm.tiles}
    assert any(e.config.block_m == 64 for e in gfx1201.trellis_gemm.tiles)

    with pytest.raises(ValueError, match="Unsupported architecture"):
        amd_tuning.validate_tuning(gfx1201, arch="gfx1100")

    # Reject mismatched block_n != warps_n on AMD trellis_gemv_batched WarpTileConfig.
    with pytest.raises(ValueError, match="block_n == warps_n"):
        amd_tuning.validate_tuning(
            replace(gfx1201, trellis_gemv_batched=WarpTileConfig(8, 8, 256, 1, 4)), arch="gfx1201"
        )

    # Reject dead block_k=64 axis at schema level, plus redundant N-warps and 64 KiB LDS overflow.
    with pytest.raises(ValueError, match="block_k=64"):
        amd_tuning.validate_tuning(
            replace(
                gfx1201,
                trellis_gemm=WaveSchedule(tiles=(WaveTile(WarpTileConfig(64, 64, 64, 2, 2)),)),
            ),
            arch="gfx1201",
        )
    for bad_wmma in (
        WarpTileConfig(16, 32, 128, 1, 4),
        WarpTileConfig(16, 64, 128, 1, 8),
        WarpTileConfig(32, 32, 128, 2, 4),
        WarpTileConfig(256, 64, 128, 4, 2, num_stages=2),
        WarpTileConfig(256, 128, 128, 8, 2, num_stages=2),
    ):
        with pytest.raises(ValueError, match="Trellis MoE GEMM"):
            amd_tuning.validate_tuning(
                replace(gfx1201, trellis_gemm=WaveSchedule(tiles=(WaveTile(bad_wmma),))),
                arch="gfx1201",
            )
    with pytest.raises(ValueError, match="LDS"):
        amd_tuning.validate_tuning(
            replace(
                gfx1201,
                int8_gemm=WaveSchedule(tiles=(WaveTile(TileConfig(128, 128, 256, 8, 2)),)),
            ),
            arch="gfx1201",
        )
    with pytest.raises(ValueError, match="VGPRs"):
        amd_tuning.validate_tuning(
            replace(
                gfx1201,
                int8_gemm=WaveSchedule(tiles=(WaveTile(TileConfig(128, 128, 128, 4, 1)),)),
            ),
            arch="gfx1201",
        )


def test_vendor_backends_respect_capabilities_and_make_backend_overrides() -> None:
    """Verify target capability queries and make_backend(patched_arch) planner overrides."""
    sm80 = AcceleratorTarget("cuda", "sm80")
    sm120 = AcceleratorTarget("cuda", "sm120")
    gfx1200 = AcceleratorTarget("hip", "gfx1200")
    gfx1201 = AcceleratorTarget("hip", "gfx1201")

    assert nv_backend.BACKEND.use_pdl(sm80) is False
    assert nv_backend.BACKEND.use_pdl(sm120) is True
    assert amd_backend.BACKEND.int8_accumulator_seed(gfx1200, 4096, 64) == 0
    assert amd_backend.BACKEND.int8_accumulator_seed(gfx1201, 4096, 64) != 0

    rpw_inp = moe_contracts.TrellisMoEPlanInputs(
        target=gfx1201,
        rows=1,
        top_k=4,
        num_slots=16,
        active_slots_hint=0,
        logical_elem_bytes=2,
        hidden_size=768,
        intermediate_size=512,
        gate_up_out=512,
        up_block_size=256,
        down_block_size=256,
        activation_fn="relu2",
    )
    prod_plan = amd_backend.BACKEND.plan_trellis_moe(rpw_inp)
    assert prod_plan.decode_plan is not None
    assert isinstance(prod_plan.decode_plan.launch_up, partial)
    assert prod_plan.decode_plan.launch_up.keywords["spec"].block_n == 8  # total_rows=2048 -> rpw=2

    capped_be = amd_backend.make_backend(
        replace(
            amd_tuning.ARCH_TUNINGS["gfx1201"],
            trellis_up_lds=WarpTileConfig(1, 4, 256, 1, 4),
        )
    )
    capped_plan = capped_be.plan_trellis_moe(replace(rpw_inp, top_k=16))
    assert capped_plan.decode_plan is not None
    assert isinstance(capped_plan.decode_plan.launch_up, partial)
    assert capped_plan.decode_plan.launch_up.keywords["spec"].block_n == 4

    # NVIDIA make_backend(patched_arch) overrides planner decisions without mutating BACKEND.
    sm120_arch = nv_tuning.ARCH_TUNINGS["sm120"]
    alt_wr_warps = 4 if sm120_arch.weighted_reduce.num_warps == 2 else 2
    nv_override = nv_backend.make_backend(
        replace(
            sm120_arch,
            trellis_up_swiglu=BlockConfig(4, 4, maxnreg=128),
            weighted_reduce=BlockConfig(128, alt_wr_warps),
        )
    )
    assert nv_override.weighted_reduce_warps(sm120) == alt_wr_warps
    assert nv_backend.BACKEND.weighted_reduce_warps(sm120) == sm120_arch.weighted_reduce.num_warps
    nv_up_plan = nv_override.plan_trellis_moe(
        moe_contracts.TrellisMoEPlanInputs(
            target=sm120,
            rows=1,
            top_k=4,
            num_slots=16,
            active_slots_hint=0,
            logical_elem_bytes=2,
            hidden_size=512,
            intermediate_size=256,
            gate_up_out=512,
            up_block_size=256,
            down_block_size=256,
        )
    )
    assert nv_up_plan.decode_plan is not None
    assert isinstance(nv_up_plan.decode_plan.launch_fused_up, partial)
    assert nv_up_plan.decode_plan.launch_fused_up.keywords["spec"].maxnreg == 128
    prod_nv_up = nv_backend.BACKEND.plan_trellis_moe(
        moe_contracts.TrellisMoEPlanInputs(
            target=sm120,
            rows=1,
            top_k=4,
            num_slots=16,
            active_slots_hint=0,
            logical_elem_bytes=2,
            hidden_size=512,
            intermediate_size=256,
            gate_up_out=512,
            up_block_size=256,
            down_block_size=256,
        )
    )
    assert prod_nv_up.decode_plan is not None
    assert isinstance(prod_nv_up.decode_plan.launch_fused_up, partial)
    assert (
        prod_nv_up.decode_plan.launch_fused_up.keywords["spec"].maxnreg
        == sm120_arch.trellis_up_swiglu.maxnreg
    )


def test_select_decode_split_k_uses_unified_plan_split_k() -> None:
    """Verify MoE decode Split-K guards and wave-cost sizing via L0 plan_split_k."""
    assert moe_dispatch.select_decode_split_k(0, 8, 8, 32, 16 * 1024 * 1024) == 1
    assert moe_dispatch.select_decode_split_k(32, 8, 8, 1, 16 * 1024 * 1024) == 1
    assert moe_dispatch.select_decode_split_k(32, 8, 8, 32, 512 * 1024) == 1
    assert moe_dispatch.select_decode_split_k(32, 8, 16, 32, 16 * 1024 * 1024) == 1
    assert moe_dispatch.select_decode_split_k(32, 8, 8, 32, 16 * 1024 * 1024) == 2
    assert moe_dispatch.select_decode_split_k(32, 4, 8, 32, 8 * 1024 * 1024) == 4
    assert moe_dispatch.select_decode_split_k(170, 1, 64, 64, 8 * 1024 * 1024) == 8
    # Mixtral-8x7B SM120 down_proj (512 base CTAs > 680 // 2): stay unsplit so fused_down runs.
    assert moe_dispatch.select_decode_split_k(170, 1, 512, 112, 112 * 1024 * 1024) == 1
