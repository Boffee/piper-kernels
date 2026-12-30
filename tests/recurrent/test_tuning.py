"""CPU planner, V2 tuning-table parity, override, and validation tests for recurrent ops."""

from __future__ import annotations

from dataclasses import replace

import pytest

from piper_kernels._triton.targets import (
    SUPPORTED_AMD_ARCHITECTURES,
    SUPPORTED_NVIDIA_ARCHITECTURES,
    AcceleratorTarget,
)
from piper_kernels._tuning import BlockConfig, TileConfig, TraitTable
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
    # Narrow B=1, C=64 steps block_c to 64 (2w) to avoid idle warps; C>=128 keeps tuned 128 (4w).
    narrow = be.plan_conv1d(target, CausalConv1dInputs(channels=64, seq_len=4, batch=1))
    is_sm12x = arch in ("sm120", "sm121")
    assert (narrow.block_c, narrow.step_warps, narrow.prefill_block_t, narrow.prefill_warps) == (
        64,
        2,
        16,
        2 if is_sm12x else 4,
    )
    mid = be.plan_conv1d(target, CausalConv1dInputs(channels=256, seq_len=4, batch=1))
    assert (mid.block_c, mid.step_warps) == (128, 4)
    # High-CTA B=16, C=4096 prefill saturates all 7 GPUs and keeps tuned prefill tiles.
    wide = be.plan_conv1d(target, CausalConv1dInputs(channels=4096, seq_len=132, batch=16))
    assert wide == CausalConv1dPlan(
        block_c=128,
        step_warps=4,
        prefill_block_c=64 if is_sm12x else 128,
        prefill_block_t=16,
        prefill_warps=2 if is_sm12x else 4,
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
    assert rec_128 == GdnRecurrentPlan(block_v=128, num_warps=16, lds_only_fences=True)
    assert rec_256 == GdnRecurrentPlan(block_v=32, num_warps=8, lds_only_fences=True)

    # d_v == 32 keeps full warp width (block_v=32 -> inline norm); low-head-count d_v >= 64
    # clamps down to block_v=16 to fill all RDNA4 WGPs.
    rec_v32 = be.plan_gdn_recurrent(
        target, GdnRecurrentInputs(block_k=128, d_v=32, parallel_heads=1)
    )
    assert rec_v32.block_v == 32
    assert rec_v32.lds_only_fences is True
    for bk, dv, heads in ((128, 128, 2), (128, 64, 4), (256, 128, 2)):
        low_h = be.plan_gdn_recurrent(
            target, GdnRecurrentInputs(block_k=bk, d_v=dv, parallel_heads=heads)
        )
        assert low_h == GdnRecurrentPlan(block_v=16, num_warps=8, lds_only_fences=True)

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
    """Verify NVIDIA V2 recurrent occupancy clamping and chunked schedules."""
    target = AcceleratorTarget("cuda", arch)
    be = nv_backend.BACKEND
    is_sm12x = arch in ("sm120", "sm121")

    # High-batch bk=64, d_v=64 keeps tuned block_v with maxnreg=None; low-batch steps down and
    # lifts ptxas register throttling (maxnreg=255) once all CTAs fit concurrently.
    expected_w64 = 8 if arch in ("sm80", "sm120", "sm121") else 4
    hi_64 = be.plan_gdn_recurrent(
        target,
        GdnRecurrentInputs(block_k=64, d_v=64, parallel_heads=768),
    )
    assert hi_64 == GdnRecurrentPlan(
        block_v=64,
        num_warps=expected_w64,
        lds_only_fences=False,
        maxnreg=None,
        use_pdl=is_sm12x,
    )
    lo_64 = be.plan_gdn_recurrent(
        target,
        GdnRecurrentInputs(block_k=64, d_v=64, parallel_heads=24),
        num_sms=170,
    )
    assert lo_64 == GdnRecurrentPlan(
        block_v=16,
        num_warps=expected_w64,
        lds_only_fences=False,
        maxnreg=255,
        use_pdl=is_sm12x,
    )

    # bk=128, d_v=128 on sm12x: low batch unthrottles maxnreg=255; high batch leaves maxnreg=None.
    nv_128 = be.plan_gdn_recurrent(
        target,
        GdnRecurrentInputs(block_k=128, d_v=128, parallel_heads=32),
        num_sms=170,
    )
    assert nv_128.lds_only_fences is False
    assert nv_128.maxnreg == 255
    if is_sm12x:
        assert (nv_128.block_v, nv_128.num_warps) == (32, 4)
    nv_128_hi = be.plan_gdn_recurrent(
        target,
        GdnRecurrentInputs(block_k=128, d_v=128, parallel_heads=256),
        num_sms=170,
    )
    assert nv_128_hi.maxnreg is None

    # bk=256 and small d_v<=32 stay bounded by cfg.block_size.
    nv_256 = be.plan_gdn_recurrent(
        target, GdnRecurrentInputs(block_k=256, d_v=128, parallel_heads=32), num_sms=170
    )
    assert nv_256 == GdnRecurrentPlan(
        block_v=16,
        num_warps=8 if arch == "sm80" else 4,
        lds_only_fences=False,
        maxnreg=255,
        use_pdl=is_sm12x,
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
        GdnRecurrentInputs(block_k=128, d_v=128, parallel_heads=32),
    ) == GdnRecurrentPlan(block_v=16, num_warps=2, lds_only_fences=False, maxnreg=255, use_pdl=True)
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
    )
    amd_tuning.validate_tuning(alt_amd, arch="gfx1201")
    alt_amd_be = amd_backend.make_backend(alt_amd)
    # Clamping block_size=128, num_warps=16 down to block_v < 128 caps warps at 8.
    clamped_amd = alt_amd_be.plan_gdn_recurrent(
        gfx1201,
        GdnRecurrentInputs(block_k=64, d_v=64, parallel_heads=64),
    )
    assert clamped_amd.block_v == 64
    assert clamped_amd.num_warps == 8

    # Explicit block_size=16 AMD recurrent entry validates and propagates cleanly.
    alt_amd_bv16 = replace(
        base_amd,
        gdn_recurrent=TraitTable(
            traits=("head_dim",),
            entries={
                **base_amd.gdn_recurrent.entries,
                (128,): BlockConfig(block_size=16, num_warps=4),
            },
        ),
    )
    amd_tuning.validate_tuning(alt_amd_bv16, arch="gfx1201")
    assert amd_backend.make_backend(alt_amd_bv16).plan_gdn_recurrent(
        gfx1201,
        GdnRecurrentInputs(block_k=128, d_v=128, parallel_heads=32),
    ) == GdnRecurrentPlan(block_v=16, num_warps=4, lds_only_fences=True)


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
                        (256,): BlockConfig(block_size=64, num_warps=4),
                    },
                ),
            ),
            arch="sm120",
        )
    with pytest.raises(ValueError, match="requires num_warps <= 8"):
        nv_tuning.validate_tuning(
            replace(
                base_nv,
                gdn_recurrent=TraitTable(
                    traits=("head_dim",),
                    entries={
                        **base_nv.gdn_recurrent.entries,
                        (64,): BlockConfig(block_size=64, num_warps=16),
                    },
                ),
            ),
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
    with pytest.raises(ValueError, match="requires num_warps <= 8"):
        amd_tuning.validate_tuning(
            replace(
                base_amd,
                gdn_recurrent=TraitTable(
                    traits=("head_dim",),
                    entries={
                        **base_amd.gdn_recurrent.entries,
                        (128,): BlockConfig(block_size=16, num_warps=16),
                    },
                ),
            ),
            arch="gfx1201",
        )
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
