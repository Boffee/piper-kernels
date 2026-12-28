"""CPU planner, V2 tuning-table parity, override, and validation tests for recurrent ops."""

from __future__ import annotations

from dataclasses import replace

import pytest

from piper_kernels._triton.targets import (
    SUPPORTED_AMD_ARCHITECTURES,
    SUPPORTED_NVIDIA_ARCHITECTURES,
    AcceleratorTarget,
)
from piper_kernels._tuning import BlockConfig, DispatchThreshold, TileConfig, TraitTable
from piper_kernels.ops._recurrent._amd import backend as amd_backend
from piper_kernels.ops._recurrent._amd import tuning as amd_tuning
from piper_kernels.ops._recurrent._nvidia import backend as nv_backend
from piper_kernels.ops._recurrent._nvidia import tuning as nv_tuning
from piper_kernels.ops._recurrent.contracts import (
    CausalConv1dInputs,
    CausalConv1dPlan,
    GdnChunkInputs,
    GdnChunkPlan,
    GdnDtypeKey,
    GdnRecurrentInputs,
    GdnRecurrentPlan,
)


@pytest.mark.parametrize(
    ("backend_kind", "arch"),
    [
        *[("cuda", arch) for arch in SUPPORTED_NVIDIA_ARCHITECTURES],
        *[("hip", arch) for arch in SUPPORTED_AMD_ARCHITECTURES],
    ],
)
def test_conv1d_production_plans_across_all_canonical_targets(backend_kind: str, arch: str) -> None:
    """Verify occupancy-clamped V2 causal_conv1d plans across all 7 canonical GPUs."""
    target = AcceleratorTarget(backend_kind, arch)
    be = nv_backend.BACKEND if backend_kind == "cuda" else amd_backend.BACKEND
    # Narrow B=1, C=256 steps step block_c down to 64 (2w) to boost occupancy.
    narrow = be.plan_conv1d(target, CausalConv1dInputs(channels=256, seq_len=4, batch=1))
    assert (narrow.block_c, narrow.step_warps, narrow.prefill_block_t, narrow.prefill_warps) == (
        64,
        2,
        16,
        4,
    )
    # High-CTA B=16, C=4096 prefill saturates all 7 GPUs and keeps full 128-channel tiles.
    wide = be.plan_conv1d(target, CausalConv1dInputs(channels=4096, seq_len=132, batch=16))
    assert wide == CausalConv1dPlan(
        block_c=128,
        step_warps=4,
        prefill_block_c=128,
        prefill_block_t=16,
        prefill_warps=4,
    )


@pytest.mark.parametrize("arch", ["gfx1200", "gfx1201"])
def test_gdn_rdna4_production_plans(arch: str) -> None:
    """Verify AMD RDNA4 V2 recurrent and chunked GDN schedules."""
    target = AcceleratorTarget("hip", arch)
    be = amd_backend.BACKEND

    rec_64 = be.plan_gdn_recurrent(
        target, GdnRecurrentInputs(block_k=64, d_v=128, parallel_heads=32)
    )
    rec_128 = be.plan_gdn_recurrent(
        target, GdnRecurrentInputs(block_k=128, d_v=128, parallel_heads=32)
    )
    rec_256 = be.plan_gdn_recurrent(
        target, GdnRecurrentInputs(block_k=256, d_v=128, parallel_heads=32)
    )
    assert rec_64 == GdnRecurrentPlan(block_v=64, num_warps=4, lds_only_fences=True)
    assert rec_128 == GdnRecurrentPlan(block_v=64, num_warps=8, lds_only_fences=True)
    assert rec_256 == GdnRecurrentPlan(block_v=32, num_warps=4, lds_only_fences=True)

    # Split-V RMSNorm stays active up to RDNA4's tuned limit (8 on gfx1201 / inherited gfx1200).
    for seq_len in (1, 4, 8):
        s_norm = be.plan_gdn_recurrent(
            target,
            GdnRecurrentInputs(
                block_k=128, d_v=128, has_rms_norm=True, seq_len=seq_len, parallel_heads=32
            ),
        )
        assert s_norm.fuse_norm_split_v is True
        assert s_norm.lds_only_fences is True
    s_norm_16 = be.plan_gdn_recurrent(
        target,
        GdnRecurrentInputs(block_k=128, d_v=128, has_rms_norm=True, seq_len=16, parallel_heads=32),
    )
    assert s_norm_16.fuse_norm_split_v is False

    # d_v == 32 keeps full warp width (block_v=32 -> inline norm, never split).
    rec_v32 = be.plan_gdn_recurrent(
        target, GdnRecurrentInputs(block_k=128, d_v=32, has_rms_norm=True, parallel_heads=1)
    )
    assert rec_v32.block_v == 32
    assert rec_v32.fuse_norm_split_v is False

    # Chunked GDN prefill plans across BF16, FP16, and FP32.
    dtypes_16: tuple[GdnDtypeKey, ...] = ("bfloat16", "float16")
    for dtype in dtypes_16:
        s128 = be.plan_gdn_chunk(target, GdnChunkInputs(dtype=dtype, block_k=128, d_v=128))
        assert s128 == GdnChunkPlan(
            wy_block_d=128,
            wy_warps=8,
            wy_stages=1,
            scan_block_v=16,
            scan_warps=4,
            scan_stages=1,
            out_pre_decay_q=False,
            out_block_k=64,
            out_block_v=128,
            out_warps=8,
            out_stages=1,
            lds_only_fences=True,
        )
        s64 = be.plan_gdn_chunk(target, GdnChunkInputs(dtype=dtype, block_k=64, d_v=64))
        assert s64 == GdnChunkPlan(
            wy_block_d=64,
            wy_warps=8,
            wy_stages=1,
            scan_block_v=16,
            scan_warps=4,
            scan_stages=1,
            out_pre_decay_q=False,
            out_block_k=64,
            out_block_v=64,
            out_warps=8,
            out_stages=1,
            lds_only_fences=True,
        )

    s_fp32_32 = be.plan_gdn_chunk(target, GdnChunkInputs(dtype="float32", block_k=128, d_v=32))
    assert (s_fp32_32.lds_only_fences, s_fp32_32.out_block_k, s_fp32_32.out_block_v) == (
        True,
        32,
        32,
    )
    s_fp32_128 = be.plan_gdn_chunk(target, GdnChunkInputs(dtype="float32", block_k=128, d_v=128))
    assert (s_fp32_128.lds_only_fences, s_fp32_128.out_block_k, s_fp32_128.out_block_v) == (
        True,
        32,
        64,
    )


@pytest.mark.parametrize("arch", ["sm80", "sm86", "sm89", "sm120", "sm121"])
def test_gdn_nvidia_production_plans(arch: str) -> None:
    """Verify NVIDIA V2 recurrent occupancy clamping, split-V threshold, and chunked schedules."""
    target = AcceleratorTarget("cuda", arch)
    be = nv_backend.BACKEND
    is_sm12x = arch in ("sm120", "sm121")

    # High-batch bk=64, d_v=64 keeps tuned block_v; low-batch steps down for occupancy.
    hi_64 = be.plan_gdn_recurrent(
        target,
        GdnRecurrentInputs(block_k=64, d_v=64, has_rms_norm=True, seq_len=1, parallel_heads=192),
    )
    assert hi_64 == GdnRecurrentPlan(
        block_v=64,
        num_warps=8 if (arch == "sm80" or is_sm12x) else 4,
        lds_only_fences=False,
    )
    lo_64 = be.plan_gdn_recurrent(
        target,
        GdnRecurrentInputs(block_k=64, d_v=64, has_rms_norm=True, seq_len=1, parallel_heads=24),
        num_sms=170,
    )
    assert lo_64.block_v == 16
    assert lo_64.num_warps == (8 if (arch == "sm80" or is_sm12x) else 4)
    assert lo_64.fuse_norm_split_v is False

    # bk=128, d_v=128 on sm12x: parallel rms_norm_triton wins (split_v_norm_max_seq_len=0).
    nv_128_m1 = be.plan_gdn_recurrent(
        target,
        GdnRecurrentInputs(block_k=128, d_v=128, has_rms_norm=True, seq_len=1, parallel_heads=32),
        num_sms=170,
    )
    nv_128_mt = be.plan_gdn_recurrent(
        target,
        GdnRecurrentInputs(block_k=128, d_v=128, has_rms_norm=True, seq_len=4, parallel_heads=32),
        num_sms=170,
    )
    assert nv_128_m1.fuse_norm_split_v is False
    assert nv_128_mt.fuse_norm_split_v is False
    if is_sm12x:
        assert (nv_128_m1.block_v, nv_128_m1.num_warps) == (32, 4)

    # bk=256 and small d_v<=32 stay bounded by cfg.block_size (never forced above 16).
    nv_256 = be.plan_gdn_recurrent(
        target, GdnRecurrentInputs(block_k=256, d_v=128, parallel_heads=32)
    )
    assert nv_256 == GdnRecurrentPlan(
        block_v=16, num_warps=8 if arch == "sm80" else 4, lds_only_fences=False
    )
    assert (
        be.plan_gdn_recurrent(
            target, GdnRecurrentInputs(block_k=256, d_v=32, parallel_heads=32)
        ).block_v
        == 16
    )
    assert be.plan_gdn_recurrent(
        target, GdnRecurrentInputs(block_k=128, d_v=32, parallel_heads=32)
    ).block_v == (32 if is_sm12x else 16)

    # Chunked GDN prefill: sm86/89/120/121 unlock 0-spill fused out_block_v=128 for all BF16 n_h;
    # FP16 keeps pre_decay_q=False (no strong-decay subnormal underflow) at out_block_v=64.
    bf16_128 = be.plan_gdn_chunk(target, GdnChunkInputs(dtype="bfloat16", block_k=128, d_v=128))
    assert bf16_128.out_pre_decay_q is True
    assert bf16_128.out_block_v == (64 if arch == "sm80" else 128)
    bf16_64 = be.plan_gdn_chunk(target, GdnChunkInputs(dtype="bfloat16", block_k=64, d_v=64))
    assert (bf16_64.scan_block_v, bf16_64.scan_stages, bf16_64.out_block_v) == (32, 2, 64)
    fp16_128 = be.plan_gdn_chunk(target, GdnChunkInputs(dtype="float16", block_k=128, d_v=128))
    assert fp16_128.out_pre_decay_q is False
    assert fp16_128.out_block_v == 64
    fp32_128 = be.plan_gdn_chunk(target, GdnChunkInputs(dtype="float32", block_k=128, d_v=128))
    assert (fp32_128.wy_warps, fp32_128.out_block_v) == ((4, 64) if is_sm12x else (4, 32))


def test_make_backend_overrides_produce_distinct_plans() -> None:
    """Verify explicit V2 arch overrides flow through make_backend into all 3 plan methods."""
    sm120 = AcceleratorTarget("cuda", "sm120")
    base_nv = nv_tuning.ARCH_TUNINGS["sm120"]
    alt_nv = replace(
        base_nv,
        conv1d_step=BlockConfig(block_size=64, num_warps=2),
        conv1d_prefill=TileConfig(block_m=32, block_n=64, block_k=0, num_warps=8, num_stages=1),
        gdn_recurrent=TraitTable(
            traits=("head_dim",),
            entries={
                **base_nv.gdn_recurrent.entries,
                (128,): BlockConfig(block_size=16, num_warps=2),
            },
        ),
        split_v_norm_max_seq_len=DispatchThreshold(limit=8),
        gdn_chunk_output=TraitTable(
            traits=("dtype",),
            entries={
                **base_nv.gdn_chunk_output.entries,
                ("bfloat16",): TileConfig(64, 64, 64, num_warps=4, num_stages=2),
            },
        ),
    )
    nv_tuning.validate_tuning(alt_nv, arch="sm120")
    alt_nv_be = nv_backend.make_backend(alt_nv)
    assert alt_nv_be.plan_conv1d(
        sm120, CausalConv1dInputs(channels=4096, seq_len=132, batch=16)
    ) != nv_backend.BACKEND.plan_conv1d(
        sm120, CausalConv1dInputs(channels=4096, seq_len=132, batch=16)
    )
    assert alt_nv_be.plan_gdn_recurrent(
        sm120,
        GdnRecurrentInputs(block_k=128, d_v=128, has_rms_norm=True, seq_len=4, parallel_heads=32),
    ) == GdnRecurrentPlan(block_v=16, num_warps=2, lds_only_fences=False, fuse_norm_split_v=True)
    assert alt_nv_be.plan_gdn_chunk(
        sm120, GdnChunkInputs(dtype="bfloat16", block_k=128, d_v=128)
    ) != nv_backend.BACKEND.plan_gdn_chunk(
        sm120, GdnChunkInputs(dtype="bfloat16", block_k=128, d_v=128)
    )

    gfx1201 = AcceleratorTarget("hip", "gfx1201")
    base_amd = amd_tuning.ARCH_TUNINGS["gfx1201"]
    alt_amd = replace(
        base_amd,
        gdn_recurrent=TraitTable(
            traits=("head_dim",),
            entries={
                **base_amd.gdn_recurrent.entries,
                (64,): BlockConfig(block_size=128, num_warps=16),
            },
        ),
        split_v_norm_max_seq_len=DispatchThreshold(limit=0),
    )
    amd_tuning.validate_tuning(alt_amd, arch="gfx1201")
    alt_amd_be = amd_backend.make_backend(alt_amd)
    assert (
        alt_amd_be.plan_gdn_recurrent(
            gfx1201,
            GdnRecurrentInputs(
                block_k=128, d_v=128, has_rms_norm=True, seq_len=1, parallel_heads=32
            ),
        ).fuse_norm_split_v
        is False
    )
    # Clamping block_size=128, num_warps=16 down to block_v < 128 caps warps at 8 on RDNA4.
    clamped_amd = alt_amd_be.plan_gdn_recurrent(
        gfx1201,
        GdnRecurrentInputs(block_k=64, d_v=64, has_rms_norm=True, seq_len=1, parallel_heads=64),
    )
    assert clamped_amd.block_v == 64
    assert clamped_amd.num_warps == 8


def test_unsupported_targets_and_invalid_tunings_raise() -> None:
    """Verify unsupported targets and malformed V2 tuning tables fail fast with ValueError."""
    cdna = AcceleratorTarget("hip", "gfx942")
    with pytest.raises(ValueError, match="no AMD tuning"):
        amd_backend.BACKEND.plan_conv1d(cdna, CausalConv1dInputs(channels=256, seq_len=4))
    with pytest.raises(ValueError, match="no AMD tuning"):
        amd_backend.BACKEND.plan_gdn_recurrent(cdna, GdnRecurrentInputs(block_k=128, d_v=128))
    with pytest.raises(ValueError, match="no AMD tuning"):
        amd_backend.BACKEND.plan_gdn_chunk(
            cdna, GdnChunkInputs(dtype="bfloat16", block_k=128, d_v=128)
        )

    old_nv = AcceleratorTarget("cuda", "sm75")
    with pytest.raises(ValueError, match="no NVIDIA tuning"):
        nv_backend.BACKEND.plan_gdn_recurrent(old_nv, GdnRecurrentInputs(block_k=128, d_v=128))

    base_nv = nv_tuning.ARCH_TUNINGS["sm120"]
    with pytest.raises(ValueError, match="Unsupported"):
        nv_tuning.validate_tuning(base_nv, arch="sm75")
    with pytest.raises(ValueError, match="block_size"):
        nv_tuning.validate_tuning(
            replace(base_nv, conv1d_step=BlockConfig(block_size=48, num_warps=2)),
            arch="sm120",
        )
    with pytest.raises(ValueError, match="head_dim=256"):
        nv_tuning.validate_tuning(
            replace(
                base_nv,
                gdn_recurrent=TraitTable(
                    traits=("head_dim",),
                    entries={
                        **base_nv.gdn_recurrent.entries,
                        (256,): BlockConfig(block_size=32, num_warps=4),
                    },
                ),
            ),
            arch="sm120",
        )
    with pytest.raises(ValueError, match="split_v_norm_max_seq_len"):
        nv_tuning.validate_tuning(
            replace(base_nv, split_v_norm_max_seq_len=DispatchThreshold(limit=20)),
            arch="sm120",
        )
    with pytest.raises(ValueError, match="split_v_norm_max_seq_len"):
        nv_tuning.validate_tuning(
            replace(base_nv, split_v_norm_max_seq_len=DispatchThreshold(limit=None)),
            arch="sm120",
        )
    for bad_dt, bad_cfg in (
        ("float32", TileConfig(64, 128, 64, num_warps=8, num_stages=1, variant="pre_decay_q")),
        ("float16", TileConfig(64, 128, 32, num_warps=8, num_stages=3, variant="pre_decay_q")),
    ):
        with pytest.raises(ValueError, match="gdn_chunk_output"):
            nv_tuning.validate_tuning(
                replace(
                    base_nv,
                    gdn_chunk_output=TraitTable(
                        traits=("dtype",),
                        entries={**base_nv.gdn_chunk_output.entries, (bad_dt,): bad_cfg},
                    ),
                ),
                arch="sm120",
            )

    base_amd = amd_tuning.ARCH_TUNINGS["gfx1201"]
    with pytest.raises(ValueError, match="Unsupported"):
        amd_tuning.validate_tuning(base_amd, arch="gfx942")
    with pytest.raises(ValueError, match="gdn_chunk_wy"):
        amd_tuning.validate_tuning(
            replace(
                base_amd,
                gdn_chunk_wy=TraitTable(
                    traits=("dtype",),
                    entries={
                        **base_amd.gdn_chunk_wy.entries,
                        ("float32",): BlockConfig(block_size=128, num_warps=4),
                    },
                ),
            ),
            arch="gfx1201",
        )
