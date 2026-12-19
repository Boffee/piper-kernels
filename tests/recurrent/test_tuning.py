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

    rec_64 = be.plan_gdn_recurrent(target, GdnRecurrentInputs(block_k=64, d_v=128))
    rec_128 = be.plan_gdn_recurrent(target, GdnRecurrentInputs(block_k=128, d_v=128))
    rec_256 = be.plan_gdn_recurrent(target, GdnRecurrentInputs(block_k=256, d_v=128))
    assert rec_64 == GdnRecurrentPlan(block_v=32, num_warps=2, lds_only_fences=True)
    assert rec_128 == (
        GdnRecurrentPlan(block_v=32, num_warps=2, lds_only_fences=True)
        if arch == "gfx1201"
        else GdnRecurrentPlan(block_v=64, num_warps=8, lds_only_fences=True)
    )
    assert rec_256 == GdnRecurrentPlan(
        block_v=32, num_warps=4 if arch == "gfx1201" else 8, lds_only_fences=True
    )

    rec_128_norm = be.plan_gdn_recurrent(
        target, GdnRecurrentInputs(block_k=128, d_v=128, has_rms_norm=True)
    )
    assert rec_128_norm == (
        GdnRecurrentPlan(block_v=32, num_warps=8, lds_only_fences=True, fuse_norm_split_v=True)
        if arch == "gfx1201"
        else GdnRecurrentPlan(block_v=128, num_warps=16, lds_only_fences=True)
    )
    rec_128_v64_norm = be.plan_gdn_recurrent(
        target, GdnRecurrentInputs(block_k=128, d_v=64, has_rms_norm=True, n_h=3)
    )
    assert rec_128_v64_norm == GdnRecurrentPlan(block_v=64, num_warps=8, lds_only_fences=True)
    rec_64_norm = be.plan_gdn_recurrent(
        target, GdnRecurrentInputs(block_k=64, d_v=64, has_rms_norm=True)
    )
    assert rec_64_norm == (
        GdnRecurrentPlan(block_v=32, num_warps=2, lds_only_fences=True, fuse_norm_split_v=True)
        if arch == "gfx1201"
        else GdnRecurrentPlan(block_v=64, num_warps=4, lds_only_fences=True)
    )
    # Oversized d_v > 128 falls through cleanly to split-V tiling.
    rec_128_v160 = be.plan_gdn_recurrent(
        target, GdnRecurrentInputs(block_k=128, d_v=160, has_rms_norm=True)
    )
    assert rec_128_v160 == rec_128

    # Declarative RDNA4 policy (max_seq_len=1 in tuning.json):
    # - gfx1201 M=1 uses wait-free split-V RMSNorm (32, 8); M>=2 uses split-V (32, 4).
    # - gfx1200 M=1 uses full-head RMSNorm (128, 16); M>=2 uses wait-free split-V (32, 4).
    mt_128_norm = GdnRecurrentPlan(
        block_v=32, num_warps=4, lds_only_fences=True, fuse_norm_split_v=True
    )
    for seq_len in (1, 2, 3, 4, 6, 8, 15):
        s_norm = be.plan_gdn_recurrent(
            target,
            GdnRecurrentInputs(block_k=128, d_v=128, has_rms_norm=True, seq_len=seq_len),
        )
        assert s_norm == (rec_128_norm if seq_len == 1 else mt_128_norm)
        s_plain = be.plan_gdn_recurrent(
            target, GdnRecurrentInputs(block_k=128, d_v=128, seq_len=seq_len)
        )
        expected_plain = (
            GdnRecurrentPlan(block_v=32, num_warps=2, lds_only_fences=True)
            if arch == "gfx1201"
            else GdnRecurrentPlan(
                block_v=64 if seq_len <= 3 else 32,
                num_warps=8 if seq_len <= 3 else 4,
                lds_only_fences=True,
            )
        )
        assert s_plain == expected_plain
    for seq_len in (1, 4, 8, 15):
        s_d64 = be.plan_gdn_recurrent(
            target, GdnRecurrentInputs(block_k=64, d_v=64, has_rms_norm=True, seq_len=seq_len)
        )
        s_d32 = be.plan_gdn_recurrent(
            target, GdnRecurrentInputs(block_k=128, d_v=32, has_rms_norm=True, seq_len=seq_len)
        )
        s_128_v64 = be.plan_gdn_recurrent(
            target, GdnRecurrentInputs(block_k=128, d_v=64, has_rms_norm=True, seq_len=seq_len)
        )
        assert s_d64 == rec_64_norm
        assert s_d32 == GdnRecurrentPlan(
            block_v=32, num_warps=4 if arch == "gfx1201" else 8, lds_only_fences=True
        )
        assert s_128_v64 == (
            mt_128_norm if (arch == "gfx1201" and seq_len > 1) else rec_128_v64_norm
        )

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
        s128_v64 = be.plan_gdn_chunk(
            target, GdnChunkInputs(dtype=dtype, block_k=128, d_v=64, n_h=3)
        )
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

    # Block_k=64 with RMSNorm: sm80 uses (64, 8), sm86/sm89 use 0-spill (64, 4), and Blackwell
    # uses autotuned split-V norm on M=1 and inline (64, 4) on multi-token decode.
    nv_64_mt = be.plan_gdn_recurrent(
        target, GdnRecurrentInputs(block_k=64, d_v=64, has_rms_norm=True, seq_len=8)
    )
    assert nv_64_mt == GdnRecurrentPlan(
        block_v=64, num_warps=8 if arch == "sm80" else 4, lds_only_fences=False
    )
    nv_64_m1 = be.plan_gdn_recurrent(
        target, GdnRecurrentInputs(block_k=64, d_v=64, has_rms_norm=True, seq_len=1, n_h=1)
    )
    assert nv_64_m1 == (
        GdnRecurrentPlan(block_v=64, num_warps=8 if arch == "sm80" else 4, lds_only_fences=False)
        if is_ampere_ada
        else GdnRecurrentPlan(
            block_v=16, num_warps=2, lds_only_fences=False, fuse_norm_split_v=True
        )
    )
    nv_64_m1_dp = be.plan_gdn_recurrent(
        target, GdnRecurrentInputs(block_k=64, d_v=64, has_rms_norm=True, seq_len=1, n_h=3)
    )
    assert nv_64_m1_dp == GdnRecurrentPlan(
        block_v=64, num_warps=8 if arch == "sm80" else 4, lds_only_fences=False
    )
    nv_64_32 = be.plan_gdn_recurrent(
        target, GdnRecurrentInputs(block_k=64, d_v=32, has_rms_norm=True)
    )
    assert nv_64_32 == GdnRecurrentPlan(block_v=32, num_warps=2, lds_only_fences=False)

    # Block_k=128: Qwen3-Next (d_v=128, n_h=1) vs Mistral 5 Nano (d_v=64, n_h=3).
    nv_128_qwen_m1 = be.plan_gdn_recurrent(
        target, GdnRecurrentInputs(block_k=128, d_v=128, has_rms_norm=True, seq_len=1, n_h=1)
    )
    assert nv_128_qwen_m1 == (
        GdnRecurrentPlan(block_v=16, num_warps=4 if arch == "sm80" else 2, lds_only_fences=False)
        if is_ampere_ada
        else GdnRecurrentPlan(
            block_v=32, num_warps=8, lds_only_fences=False, fuse_norm_split_v=True
        )
    )
    nv_128_qwen_mt = be.plan_gdn_recurrent(
        target, GdnRecurrentInputs(block_k=128, d_v=128, has_rms_norm=True, seq_len=8, n_h=1)
    )
    assert nv_128_qwen_mt == (
        GdnRecurrentPlan(block_v=16, num_warps=4 if arch == "sm80" else 2, lds_only_fences=False)
        if is_ampere_ada
        else GdnRecurrentPlan(block_v=32, num_warps=4, lds_only_fences=False)
    )
    nv_128_dp_m1 = be.plan_gdn_recurrent(
        target, GdnRecurrentInputs(block_k=128, d_v=64, has_rms_norm=True, seq_len=1, n_h=3)
    )
    assert nv_128_dp_m1 == (
        GdnRecurrentPlan(block_v=16, num_warps=4 if arch == "sm80" else 2, lds_only_fences=False)
        if is_ampere_ada
        else GdnRecurrentPlan(
            block_v=16, num_warps=2, lds_only_fences=False, fuse_norm_split_v=True
        )
    )
    nv_128_dp_mt = be.plan_gdn_recurrent(
        target, GdnRecurrentInputs(block_k=128, d_v=64, has_rms_norm=True, seq_len=4, n_h=3)
    )
    assert nv_128_dp_mt == GdnRecurrentPlan(
        block_v=16,
        num_warps=2 if arch in ("sm86", "sm89") else 4,
        lds_only_fences=False,
    )
    nv_128_plain = be.plan_gdn_recurrent(
        target, GdnRecurrentInputs(block_k=128, d_v=128, has_rms_norm=False)
    )
    assert nv_128_plain == GdnRecurrentPlan(
        block_v=16, num_warps=4 if arch == "sm80" else 2, lds_only_fences=False
    )
    nv_256 = be.plan_gdn_recurrent(target, GdnRecurrentInputs(block_k=256, d_v=128))
    assert nv_256 == GdnRecurrentPlan(
        block_v=16, num_warps=8 if arch == "sm80" else 4, lds_only_fences=False
    )

    # Chunked GDN prefill: single-step (n_h=1) unlocks 0-spill fused out_block_v=128 on sm120/121,
    # while multi-step (n_h>1) stays strictly 0-spill at out_block_v=64.
    bf16_128_nh1 = be.plan_gdn_chunk(
        target, GdnChunkInputs(dtype="bfloat16", block_k=128, d_v=128, n_h=1)
    )
    assert bf16_128_nh1 == GdnChunkPlan(
        prep_block_t=16,
        tril_warps=2,
        wy_block_d=64,
        wy_warps=8,
        scan_block_v=16,
        scan_warps=4,
        scan_stages=2 if is_ampere_ada else 1,
        out_pre_decay_q=True,
        out_block_k=32,
        out_block_v=64 if arch == "sm80" else 128,
        out_warps=8,
        out_stages=3 if is_ampere_ada else 2,
        lds_only_fences=False,
    )
    bf16_128_nh3 = be.plan_gdn_chunk(
        target, GdnChunkInputs(dtype="bfloat16", block_k=128, d_v=128, n_h=3)
    )
    assert bf16_128_nh3.out_block_v == (128 if arch in ("sm86", "sm89") else 64)
    bf16_64 = be.plan_gdn_chunk(target, GdnChunkInputs(dtype="bfloat16", block_k=64, d_v=64, n_h=3))
    assert (bf16_64.scan_block_v, bf16_64.scan_stages, bf16_64.out_block_v) == (32, 2, 64)
    fp16_128_nh1 = be.plan_gdn_chunk(
        target, GdnChunkInputs(dtype="float16", block_k=128, d_v=128, n_h=1)
    )
    assert fp16_128_nh1.out_block_v == (64 if is_ampere_ada else 128)
    fp16_128_nh3 = be.plan_gdn_chunk(
        target, GdnChunkInputs(dtype="float16", block_k=128, d_v=128, n_h=3)
    )
    assert fp16_128_nh3.out_block_v == 64
    fp32_128 = be.plan_gdn_chunk(target, GdnChunkInputs(dtype="float32", block_k=128, d_v=128))
    assert (fp32_128.prep_block_t, fp32_128.wy_warps, fp32_128.out_block_v) == (
        (16, 4, 32) if is_ampere_ada else (16, 4, 64)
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
        gdn_recurrent=nv_tuning.GdnRecurrentTuning(
            rules=(
                nv_tuning.GdnRecurrentRule(
                    cfg=nv_tuning.GdnRecurrentConfig(block_v=32, num_warps=4)
                ),
            )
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
    assert alt_nv_be.plan_gdn_recurrent(sm120, GdnRecurrentInputs(block_k=128, d_v=128)) == (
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
        gdn_recurrent=amd_tuning.GdnRecurrentTuning(
            rules=(
                amd_tuning.GdnRecurrentRule(
                    cfg=amd_tuning.GdnRecurrentConfig(block_v=16, num_warps=2)
                ),
            )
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
        amd_backend.BACKEND.plan_gdn_recurrent(cdna, GdnRecurrentInputs(block_k=128, d_v=128))
    with pytest.raises(ValueError, match="no AMD tuning"):
        amd_backend.BACKEND.plan_gdn_chunk(
            cdna, GdnChunkInputs(dtype="bfloat16", block_k=128, d_v=128)
        )

    old_nv = AcceleratorTarget("cuda", "sm75")
    with pytest.raises(ValueError, match="no NVIDIA tuning"):
        nv_backend.BACKEND.plan_gdn_recurrent(old_nv, GdnRecurrentInputs(block_k=128, d_v=128))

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
    with pytest.raises(ValueError, match="fuse_norm_split_v"):
        nv_tuning.validate_tuning(
            replace(
                base_nv,
                gdn_recurrent=nv_tuning.GdnRecurrentTuning(
                    rules=(
                        nv_tuning.GdnRecurrentRule(
                            has_rms_norm=False,
                            cfg=nv_tuning.GdnRecurrentConfig(
                                block_v=16, num_warps=2, fuse_norm_split_v=True
                            ),
                        ),
                        nv_tuning.GdnRecurrentRule(
                            cfg=nv_tuning.GdnRecurrentConfig(block_v=16, num_warps=2)
                        ),
                    )
                ),
            ),
            arch="sm120",
        )
    with pytest.raises(ValueError, match="block_v < max_d_v"):
        nv_tuning.validate_tuning(
            replace(
                base_nv,
                gdn_recurrent=nv_tuning.GdnRecurrentTuning(
                    rules=(
                        nv_tuning.GdnRecurrentRule(
                            max_d_v=64,
                            has_rms_norm=True,
                            cfg=nv_tuning.GdnRecurrentConfig(
                                block_v=64, num_warps=4, fuse_norm_split_v=True
                            ),
                        ),
                        nv_tuning.GdnRecurrentRule(
                            cfg=nv_tuning.GdnRecurrentConfig(block_v=16, num_warps=2)
                        ),
                    )
                ),
            ),
            arch="sm120",
        )
    with pytest.raises(ValueError, match="max_n_h"):
        nv_tuning.validate_tuning(
            replace(
                base_nv,
                gdn_chunk=nv_tuning.GdnChunkTuning(
                    rules=(
                        nv_tuning.GdnChunkRule(max_n_h=0, cfg=nv_tuning.GdnChunkConfig()),
                        nv_tuning.GdnChunkRule(cfg=nv_tuning.GdnChunkConfig()),
                    )
                ),
            ),
            arch="sm120",
        )
    with pytest.raises(ValueError, match="catch-all"):
        nv_tuning.validate_tuning(
            replace(
                base_nv,
                gdn_chunk=nv_tuning.GdnChunkTuning(
                    rules=(nv_tuning.GdnChunkRule(max_n_h=1, cfg=nv_tuning.GdnChunkConfig()),)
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
                gdn_recurrent=amd_tuning.GdnRecurrentTuning(
                    rules=(
                        amd_tuning.GdnRecurrentRule(
                            max_seq_len=0,
                            cfg=amd_tuning.GdnRecurrentConfig(block_v=32, num_warps=4),
                        ),
                        *base_amd.gdn_recurrent.rules,
                    )
                ),
            ),
            arch="gfx1201",
        )
    with pytest.raises(ValueError, match="max_d_v"):
        amd_tuning.validate_tuning(
            replace(
                base_amd,
                gdn_recurrent=amd_tuning.GdnRecurrentTuning(
                    rules=(
                        amd_tuning.GdnRecurrentRule(
                            max_d_v=0,
                            cfg=amd_tuning.GdnRecurrentConfig(block_v=32, num_warps=4),
                        ),
                        *base_amd.gdn_recurrent.rules,
                    )
                ),
            ),
            arch="gfx1201",
        )
