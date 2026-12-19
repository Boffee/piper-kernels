"""CPU planner, tuning-table parity, candidate override, and validation tests for recurrent ops."""

from __future__ import annotations

from dataclasses import replace

import pytest

from piper_kernels._triton.targets import (
    SUPPORTED_AMD_ARCHITECTURES,
    SUPPORTED_NVIDIA_ARCHITECTURES,
    AcceleratorTarget,
)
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
    """Verify bit-exact production causal_conv1d plans across all 7 canonical GPUs."""
    target = AcceleratorTarget(backend_kind, arch)
    be = nv_backend.BACKEND if backend_kind == "cuda" else amd_backend.BACKEND
    for channels in (1, 64, 256):
        assert be.plan_conv1d(target, CausalConv1dInputs(channels=channels, seq_len=4)) == (
            CausalConv1dPlan(block_c=64, step_warps=2, prefill_block_t=16, prefill_warps=4)
        )
    for channels in (257, 512, 2048):
        assert be.plan_conv1d(target, CausalConv1dInputs(channels=channels, seq_len=64)) == (
            CausalConv1dPlan(block_c=128, step_warps=4, prefill_block_t=16, prefill_warps=4)
        )


@pytest.mark.parametrize("arch", ["gfx1200", "gfx1201"])
def test_gdn_rdna4_production_plans(arch: str) -> None:
    """Verify bit-exact AMD RDNA4 recurrent and chunked GDN schedules."""
    target = AcceleratorTarget("hip", arch)
    be = amd_backend.BACKEND

    rec_64 = be.plan_gdn_recurrent(target, GdnRecurrentInputs(block_k=64))
    rec_128 = be.plan_gdn_recurrent(target, GdnRecurrentInputs(block_k=128))
    rec_256 = be.plan_gdn_recurrent(target, GdnRecurrentInputs(block_k=256))
    if arch == "gfx1201":
        assert rec_64 == GdnRecurrentPlan(block_v=16, num_warps=2, lds_only_fences=True)
        assert rec_128 == GdnRecurrentPlan(block_v=16, num_warps=2, lds_only_fences=True)
        assert rec_256 == GdnRecurrentPlan(block_v=16, num_warps=4, lds_only_fences=True)
    else:
        assert rec_64 == GdnRecurrentPlan(block_v=32, num_warps=2, lds_only_fences=True)
        assert rec_128 == GdnRecurrentPlan(block_v=64, num_warps=8, lds_only_fences=True)
        assert rec_256 == GdnRecurrentPlan(block_v=32, num_warps=8, lds_only_fences=True)

    rec_128_norm = be.plan_gdn_recurrent(
        target, GdnRecurrentInputs(block_k=128, d_v=128, has_rms_norm=True)
    )
    assert rec_128_norm == GdnRecurrentPlan(block_v=128, num_warps=16, lds_only_fences=True)
    rec_64_norm = be.plan_gdn_recurrent(
        target, GdnRecurrentInputs(block_k=64, d_v=64, has_rms_norm=True)
    )
    assert rec_64_norm == GdnRecurrentPlan(block_v=64, num_warps=4, lds_only_fences=True)

    # Data-driven RDNA4 policy (max_seq_len=1 in tuning.json):
    # - M=1 with D_v=128 uses full-head RMSNorm (block_v=128, warps=16).
    # - M >= 2 (2..15) with D_v in (64, 128] uses wait-free split-V fused RMSNorm
    #   (block_v=32, warps=4, fuse_norm_split_v=True) consistently regardless of state_contiguous.
    for seq_len in (1, 2, 3, 4, 6, 8, 15):
        expected_norm = (
            GdnRecurrentPlan(block_v=128, num_warps=16, lds_only_fences=True)
            if seq_len == 1
            else GdnRecurrentPlan(
                block_v=32, num_warps=4, lds_only_fences=True, fuse_norm_split_v=True
            )
        )
        for state_contiguous in (False, True):
            s_norm = be.plan_gdn_recurrent(
                target,
                GdnRecurrentInputs(
                    block_k=128,
                    d_v=128,
                    has_rms_norm=True,
                    seq_len=seq_len,
                    state_contiguous=state_contiguous,
                ),
            )
            assert s_norm == expected_norm
        s_plain = be.plan_gdn_recurrent(target, GdnRecurrentInputs(block_k=128, seq_len=seq_len))
        if arch == "gfx1201":
            expected_plain = GdnRecurrentPlan(block_v=16, num_warps=2, lds_only_fences=True)
        elif seq_len <= 3:
            expected_plain = GdnRecurrentPlan(block_v=64, num_warps=8, lds_only_fences=True)
        else:
            expected_plain = GdnRecurrentPlan(block_v=32, num_warps=4, lds_only_fences=True)
        assert s_plain == expected_plain
    for seq_len in (1, 4, 8, 15):
        s_d64 = be.plan_gdn_recurrent(
            target, GdnRecurrentInputs(block_k=64, d_v=64, has_rms_norm=True, seq_len=seq_len)
        )
        s_d32 = be.plan_gdn_recurrent(
            target, GdnRecurrentInputs(block_k=128, d_v=32, has_rms_norm=True, seq_len=seq_len)
        )
        assert s_d64 == GdnRecurrentPlan(block_v=64, num_warps=4, lds_only_fences=True)
        assert s_d32 == GdnRecurrentPlan(block_v=32, num_warps=8, lds_only_fences=True)

    # Chunked GDN prefill plans across BF16, FP16, and FP32.
    dtypes_16: tuple[GdnDtypeKey, ...] = ("bfloat16", "float16")
    for dtype in dtypes_16:
        s128 = be.plan_gdn_chunk(target, GdnChunkInputs(dtype=dtype, block_k=128, d_v=128))
        assert s128 == GdnChunkPlan(
            prep_block_t=8,
            tril_warps=2,
            wy_block_d=128,
            wy_warps=8,
            scan_block_v=64,
            scan_warps=8,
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
            prep_block_t=8,
            tril_warps=2,
            wy_block_d=64,
            wy_warps=8,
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
        s128_v64 = be.plan_gdn_chunk(target, GdnChunkInputs(dtype=dtype, block_k=128, d_v=64))
        assert (s128_v64.wy_warps, s128_v64.out_warps) == (8, 8)

    s_fp32_32 = be.plan_gdn_chunk(target, GdnChunkInputs(dtype="float32", block_k=128, d_v=32))
    assert (
        s_fp32_32.lds_only_fences,
        s_fp32_32.wy_warps,
        s_fp32_32.out_block_k,
        s_fp32_32.out_block_v,
    ) == ((True, 8, 32, 32) if arch == "gfx1201" else (True, 4, 32, 32))
    s_fp32_128 = be.plan_gdn_chunk(target, GdnChunkInputs(dtype="float32", block_k=128, d_v=128))
    assert (
        s_fp32_128.lds_only_fences,
        s_fp32_128.wy_warps,
        s_fp32_128.out_block_k,
        s_fp32_128.out_block_v,
    ) == ((True, 4, 32, 32) if arch == "gfx1201" else (True, 4, 32, 64))


@pytest.mark.parametrize("arch", ["sm80", "sm86", "sm89", "sm120", "sm121"])
def test_gdn_nvidia_production_plans(arch: str) -> None:
    """Verify bit-exact NVIDIA recurrent and chunked GDN schedules across sm80..sm121."""
    target = AcceleratorTarget("cuda", arch)
    be = nv_backend.BACKEND
    is_ampere_ada = arch in ("sm80", "sm86", "sm89")

    # Ampere/Ada use full-head RMSNorm at block_k <= 64 and wide-V (32, 2) on verify/many-heads;
    # Blackwell (sm120/sm121) uses 0-spill (16, 4) for verify/multi-step block_k <= 64 and
    # wait-free split-V RMSNorm (16, 2) on M=1 decode.
    nv_64 = be.plan_gdn_recurrent(
        target, GdnRecurrentInputs(block_k=64, d_v=64, has_rms_norm=True, seq_len=8)
    )
    assert nv_64 == (
        GdnRecurrentPlan(block_v=64, num_warps=8, lds_only_fences=False)
        if is_ampere_ada
        else GdnRecurrentPlan(block_v=16, num_warps=4, lds_only_fences=False)
    )
    nv_64_m1 = be.plan_gdn_recurrent(
        target, GdnRecurrentInputs(block_k=64, d_v=64, has_rms_norm=True, seq_len=1)
    )
    assert nv_64_m1 == (
        GdnRecurrentPlan(block_v=64, num_warps=8, lds_only_fences=False)
        if is_ampere_ada
        else GdnRecurrentPlan(
            block_v=16, num_warps=2, lds_only_fences=False, fuse_norm_split_v=True
        )
    )
    nv_64_32 = be.plan_gdn_recurrent(
        target, GdnRecurrentInputs(block_k=64, d_v=32, has_rms_norm=True)
    )
    assert nv_64_32 == (
        GdnRecurrentPlan(block_v=32, num_warps=2, lds_only_fences=False)
        if is_ampere_ada
        else GdnRecurrentPlan(
            block_v=16, num_warps=2, lds_only_fences=False, fuse_norm_split_v=True
        )
    )
    expected_128 = (16, 4) if arch == "sm80" else (16, 2)
    nv_128 = be.plan_gdn_recurrent(
        target, GdnRecurrentInputs(block_k=128, d_v=128, has_rms_norm=True, seq_len=8)
    )
    assert nv_128 == GdnRecurrentPlan(
        block_v=expected_128[0], num_warps=expected_128[1], lds_only_fences=False
    )
    nv_128_m1 = be.plan_gdn_recurrent(
        target, GdnRecurrentInputs(block_k=128, d_v=128, has_rms_norm=True, seq_len=1)
    )
    assert nv_128_m1 == GdnRecurrentPlan(
        block_v=expected_128[0],
        num_warps=expected_128[1],
        lds_only_fences=False,
        fuse_norm_split_v=not is_ampere_ada,
    )
    expected_256_warps = 8 if arch == "sm80" else 4
    nv_256 = be.plan_gdn_recurrent(target, GdnRecurrentInputs(block_k=256))
    assert nv_256 == GdnRecurrentPlan(
        block_v=16, num_warps=expected_256_warps, lds_only_fences=False
    )
    nv_256_m1_norm = be.plan_gdn_recurrent(
        target, GdnRecurrentInputs(block_k=256, d_v=128, has_rms_norm=True, seq_len=1)
    )
    assert nv_256_m1_norm == GdnRecurrentPlan(
        block_v=16,
        num_warps=expected_256_warps,
        lds_only_fences=False,
        fuse_norm_split_v=not is_ampere_ada,
    )

    # Wide-V (32, 2) applies on sm86/sm89; sm80 uses (16, 4) and sm120/sm121 use (16, 2).
    expected_wide = (32, 2) if arch in ("sm86", "sm89") else expected_128
    s_ro = be.plan_gdn_recurrent(
        target,
        GdnRecurrentInputs(
            block_k=128,
            d_v=128,
            has_rms_norm=True,
            total_heads=32,
            commit=False,
            state_contiguous=False,
        ),
    )
    assert (s_ro.block_v, s_ro.num_warps) == expected_wide
    s_h48 = be.plan_gdn_recurrent(
        target,
        GdnRecurrentInputs(
            block_k=128,
            d_v=128,
            has_rms_norm=True,
            total_heads=48,
            commit=True,
            state_contiguous=True,
        ),
    )
    assert (s_h48.block_v, s_h48.num_warps) == expected_wide
    s_h48_strided = be.plan_gdn_recurrent(
        target,
        GdnRecurrentInputs(
            block_k=128,
            d_v=128,
            has_rms_norm=True,
            total_heads=48,
            commit=True,
            state_contiguous=False,
        ),
    )
    assert (s_h48_strided.block_v, s_h48_strided.num_warps) == expected_128
    s_dv32 = be.plan_gdn_recurrent(
        target,
        GdnRecurrentInputs(
            block_k=128,
            d_v=32,
            has_rms_norm=True,
            total_heads=48,
            commit=False,
            state_contiguous=True,
        ),
    )
    assert (s_dv32.block_v, s_dv32.num_warps) == expected_128
    # Pending replay disables sm80..sm89 wide-V (32, 2) for 0-spill; sm120/sm121 (16, 2) is 0-spill.
    s_pend = be.plan_gdn_recurrent(
        target,
        GdnRecurrentInputs(
            block_k=128,
            d_v=128,
            has_rms_norm=True,
            seq_len=6,
            total_heads=32,
            commit=False,
            state_contiguous=True,
            has_pending=True,
        ),
    )
    assert s_pend == GdnRecurrentPlan(
        block_v=expected_128[0], num_warps=expected_128[1], lds_only_fences=False
    )

    # Chunked GDN prefill: sm80 uses scan_stages=2 and out_block_v=64 (0-spill);
    # sm86/sm89 use scan_stages=1 and out_block_v=128; sm120/sm121 use out_block_k=64, bv=64.
    expected_scan_stages_128 = 2 if arch == "sm80" else 1
    bf16_128 = be.plan_gdn_chunk(target, GdnChunkInputs(dtype="bfloat16", block_k=128, d_v=128))
    assert bf16_128 == GdnChunkPlan(
        prep_block_t=16 if is_ampere_ada else 8,
        tril_warps=2,
        wy_block_d=64,
        wy_warps=8,
        scan_block_v=16,
        scan_warps=4,
        scan_stages=expected_scan_stages_128,
        out_pre_decay_q=True,
        out_block_k=32 if is_ampere_ada else 64,
        out_block_v=128 if arch in ("sm86", "sm89") else 64,
        out_warps=8,
        out_stages=3,
        lds_only_fences=False,
    )
    bf16_64 = be.plan_gdn_chunk(target, GdnChunkInputs(dtype="bfloat16", block_k=64, d_v=64))
    assert (bf16_64.scan_block_v, bf16_64.scan_stages, bf16_64.out_block_v) == (32, 2, 64)
    fp16_128 = be.plan_gdn_chunk(target, GdnChunkInputs(dtype="float16", block_k=128, d_v=128))
    assert (
        fp16_128.scan_block_v,
        fp16_128.scan_stages,
        fp16_128.out_pre_decay_q,
        fp16_128.out_block_v,
        fp16_128.out_stages,
    ) == (
        (16, expected_scan_stages_128, False, 64, 2)
        if is_ampere_ada
        else (16, expected_scan_stages_128, True, 64, 3)
    )
    fp32_128 = be.plan_gdn_chunk(target, GdnChunkInputs(dtype="float32", block_k=128, d_v=128))
    assert (fp32_128.prep_block_t, fp32_128.wy_warps, fp32_128.out_block_v) == (
        (16, 4, 32) if is_ampere_ada else (8, 4, 64)
    )


def test_make_backend_overrides_produce_distinct_plans() -> None:
    """Verify explicit arch tuning overrides flow through make_backend into all 3 plan methods."""
    sm120 = AcceleratorTarget("cuda", "sm120")
    base_nv = nv_tuning.ARCH_TUNINGS["sm120"]
    alt_nv = replace(
        base_nv,
        conv1d=nv_tuning.Conv1dTuning(
            rules=(
                nv_tuning.Conv1dRule(
                    cfg=nv_tuning.Conv1dConfig(
                        block_c=128, step_warps=2, prefill_block_t=32, prefill_warps=8
                    )
                ),
            )
        ),
        gdn_recurrent=replace(
            base_nv.gdn_recurrent,
            rules=(
                nv_tuning.NvidiaGdnRecurrentRule(
                    cfg=nv_tuning.NvidiaGdnRecurrentConfig(block_v=32, num_warps=4)
                ),
            ),
        ),
        gdn_chunk=nv_tuning.GdnChunkTuning(
            rules=(
                nv_tuning.GdnChunkRule(
                    cfg=nv_tuning.GdnChunkConfig(
                        prep_block_t=8,
                        scan_block_v=32,
                        scan_warps=8,
                        out_pre_decay_q=False,
                        out_block_k=64,
                        out_block_v=64,
                        out_stages=2,
                    )
                ),
            )
        ),
    )
    nv_tuning.validate_tuning(alt_nv, arch="sm120")
    alt_nv_be = nv_backend.make_backend(alt_nv)
    assert alt_nv_be.plan_conv1d(sm120, CausalConv1dInputs(channels=256, seq_len=64)) != (
        nv_backend.BACKEND.plan_conv1d(sm120, CausalConv1dInputs(channels=256, seq_len=64))
    )
    assert alt_nv_be.plan_gdn_recurrent(sm120, GdnRecurrentInputs(block_k=128)) == (
        GdnRecurrentPlan(block_v=32, num_warps=4, lds_only_fences=False)
    )
    assert alt_nv_be.plan_gdn_chunk(
        sm120, GdnChunkInputs(dtype="bfloat16", block_k=128, d_v=128)
    ) != nv_backend.BACKEND.plan_gdn_chunk(
        sm120, GdnChunkInputs(dtype="bfloat16", block_k=128, d_v=128)
    )

    gfx1201 = AcceleratorTarget("hip", "gfx1201")
    base_amd = amd_tuning.ARCH_TUNINGS["gfx1201"]
    alt_amd = replace(
        base_amd,
        gdn_recurrent=replace(
            base_amd.gdn_recurrent,
            rules=(
                amd_tuning.AmdGdnRecurrentRule(
                    cfg=amd_tuning.AmdGdnRecurrentConfig(
                        block_v=16, num_warps=2, prefer_full_rms_norm=False
                    )
                ),
            ),
        ),
    )
    amd_tuning.validate_tuning(alt_amd, arch="gfx1201")
    alt_amd_be = amd_backend.make_backend(alt_amd)
    assert alt_amd_be.plan_gdn_recurrent(
        gfx1201, GdnRecurrentInputs(block_k=128, d_v=128, has_rms_norm=True)
    ) == GdnRecurrentPlan(block_v=16, num_warps=2, lds_only_fences=True)


def test_unsupported_targets_and_invalid_tunings_raise() -> None:
    """Verify unsupported targets and malformed tuning tables fail fast with ValueError."""
    cdna = AcceleratorTarget("hip", "gfx942")
    with pytest.raises(ValueError, match="no AMD tuning"):
        amd_backend.BACKEND.plan_conv1d(cdna, CausalConv1dInputs(channels=256, seq_len=4))
    with pytest.raises(ValueError, match="no AMD tuning"):
        amd_backend.BACKEND.plan_gdn_recurrent(cdna, GdnRecurrentInputs(block_k=128))
    with pytest.raises(ValueError, match="no AMD tuning"):
        amd_backend.BACKEND.plan_gdn_chunk(
            cdna, GdnChunkInputs(dtype="bfloat16", block_k=128, d_v=128)
        )

    old_nv = AcceleratorTarget("cuda", "sm75")
    with pytest.raises(ValueError, match="no NVIDIA tuning"):
        nv_backend.BACKEND.plan_gdn_recurrent(old_nv, GdnRecurrentInputs(block_k=128))

    base_nv = nv_tuning.ARCH_TUNINGS["sm120"]
    with pytest.raises(ValueError, match="Unsupported NVIDIA architecture"):
        nv_tuning.validate_tuning(base_nv, arch="sm75")
    with pytest.raises(ValueError, match="catch-all"):
        nv_tuning.validate_tuning(
            replace(
                base_nv,
                conv1d=nv_tuning.Conv1dTuning(
                    rules=(
                        nv_tuning.Conv1dRule(
                            max_channels=256,
                            cfg=nv_tuning.Conv1dConfig(64, 2, 16, 4),
                        ),
                    )
                ),
            ),
            arch="sm120",
        )
    with pytest.raises(ValueError, match="block_c"):
        nv_tuning.validate_tuning(
            replace(
                base_nv,
                conv1d=nv_tuning.Conv1dTuning(
                    rules=(nv_tuning.Conv1dRule(cfg=nv_tuning.Conv1dConfig(48, 2, 16, 4)),)
                ),
            ),
            arch="sm120",
        )
    with pytest.raises(ValueError, match="wide_v_verify_or_many_heads"):
        nv_tuning.validate_tuning(
            replace(
                base_nv,
                gdn_recurrent=replace(
                    base_nv.gdn_recurrent,
                    rules=(
                        nv_tuning.NvidiaGdnRecurrentRule(
                            cfg=nv_tuning.NvidiaGdnRecurrentConfig(
                                block_v=32, num_warps=2, wide_v_verify_or_many_heads=True
                            )
                        ),
                    ),
                ),
            ),
            arch="sm120",
        )
    with pytest.raises(ValueError, match="catch-all"):
        nv_tuning.validate_tuning(
            replace(
                base_nv,
                gdn_chunk=nv_tuning.GdnChunkTuning(
                    rules=(nv_tuning.GdnChunkRule(dtype="float32", cfg=nv_tuning.GdnChunkConfig()),)
                ),
            ),
            arch="sm120",
        )

    base_amd = amd_tuning.ARCH_TUNINGS["gfx1201"]
    with pytest.raises(ValueError, match="Unsupported AMD architecture"):
        amd_tuning.validate_tuning(base_amd, arch="gfx942")
    with pytest.raises(ValueError, match="max_seq_len"):
        amd_tuning.validate_tuning(
            replace(
                base_amd,
                gdn_recurrent=replace(
                    base_amd.gdn_recurrent,
                    rules=(
                        amd_tuning.AmdGdnRecurrentRule(
                            max_seq_len=0,
                            cfg=amd_tuning.AmdGdnRecurrentConfig(block_v=32, num_warps=4),
                        ),
                        *base_amd.gdn_recurrent.rules,
                    ),
                ),
            ),
            arch="gfx1201",
        )
