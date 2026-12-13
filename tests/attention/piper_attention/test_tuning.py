"""CPU tests for dense Piper Attention declarative tuning tables and backend plans."""

from __future__ import annotations

import sys
from dataclasses import replace

import pytest

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._piper._amd import backend as amd_backend
from piper_kernels.attention._piper._amd import tuning as amd_tuning
from piper_kernels.attention._piper._nvidia import backend as nv_backend
from piper_kernels.attention._piper._nvidia import tuning as nv_tuning
from piper_kernels.attention._piper.contracts import (
    WINDOW_MODES,
    PiperAttentionInputs,
    WindowMode,
)

_NV_ARCHES = ("sm80", "sm86", "sm89", "sm120", "sm121")
_AMD_ARCHES = ("gfx1200", "gfx1201")


def test_nvidia_and_amd_target_resolution_gates() -> None:
    """Verify canonical NVIDIA SM8x/SM12x and AMD RDNA4 target gates."""
    for arch in _NV_ARCHES:
        target = AcceleratorTarget("cuda", arch)
        assert nv_tuning.resolve_arch_tuning(target) is nv_tuning.ARCH_TUNINGS[arch]
        assert amd_tuning.resolve_arch_tuning(target) is None
    for arch in _AMD_ARCHES:
        target = AcceleratorTarget("hip", arch)
        if sys.platform in ("linux", "win32"):
            assert amd_tuning.resolve_arch_tuning(target) is amd_tuning.ARCH_TUNINGS[arch]
        else:
            assert amd_tuning.resolve_arch_tuning(target) is None
        assert nv_tuning.resolve_arch_tuning(target) is None
    for unsupported in (
        AcceleratorTarget("cpu", "cpu"),
        AcceleratorTarget("cuda", "sm75"),
        AcceleratorTarget("cuda", "sm87"),
        AcceleratorTarget("cuda", "sm90"),
        AcceleratorTarget("cuda", "sm100"),
        AcceleratorTarget("hip", "gfx942"),
        AcceleratorTarget("hip", "gfx1100"),
    ):
        assert nv_tuning.resolve_arch_tuning(unsupported) is None
        assert amd_tuning.resolve_arch_tuning(unsupported) is None


@pytest.mark.parametrize("arch", _NV_ARCHES)
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("window_mode", WINDOW_MODES)
@pytest.mark.parametrize("quantized_query", [False, True])
def test_nvidia_production_schedule_parity(
    arch: str,
    head_dim: int,
    window_mode: WindowMode,
    quantized_query: bool,
) -> None:
    """Verify JSON-backed NVIDIA schedules match the exact legacy production policy."""
    target = AcceleratorTarget("cuda", arch)
    plan = nv_backend.BACKEND.plan_attention(
        target,
        PiperAttentionInputs(
            head_dim=head_dim,
            window_mode=window_mode,
            quantized_query=quantized_query,
        ),
    )
    assert plan.accel_backend == "cuda"
    assert plan.qk_granularity == "per_thread"
    assert plan.supports_quantized_query is (arch in ("sm89", "sm120", "sm121"))
    assert plan.execution_plan is not None
    ep = plan.execution_plan
    is_sm12x = arch in ("sm120", "sm121")
    expected_block_m = (
        64
        if head_dim == 128
        or (is_sm12x and window_mode == "windowed")
        or ((not is_sm12x) and window_mode == "causal" and quantized_query)
        else 128
    )
    assert ep.block_m == expected_block_m
    assert plan.block_m == expected_block_m
    assert ep.max_registers == (232 if (not is_sm12x and head_dim == 128) else None)
    assert ep.fuse_query_quantization is (head_dim == 64 and not quantized_query)
    expected_ctas = 2 if (is_sm12x and window_mode == "none") else 0
    assert ep.output_ctas_per_sm == expected_ctas
    assert plan.output_ctas_per_sm == expected_ctas


@pytest.mark.parametrize("arch", _AMD_ARCHES)
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("window_mode", WINDOW_MODES)
def test_amd_production_schedule_parity(
    monkeypatch: pytest.MonkeyPatch,
    arch: str,
    head_dim: int,
    window_mode: WindowMode,
) -> None:
    """Verify JSON-backed AMD schedules match the exact RDNA4 peeled-boundary & WGP policy."""
    monkeypatch.setattr(sys, "platform", "linux")
    target = AcceleratorTarget("hip", arch)
    plan = amd_backend.BACKEND.plan_attention(
        target,
        PiperAttentionInputs(
            head_dim=head_dim,
            window_mode=window_mode,
            quantized_query=False,
        ),
    )
    assert plan.accel_backend == "hip"
    assert plan.block_m == 64
    assert plan.qk_granularity == "per_warp"
    assert plan.supports_quantized_query is True
    assert plan.execution_plan is None
    assert plan.output_ctas_per_sm == 0
    assert plan.peel_boundary is (head_dim == 128 and window_mode != "windowed")
    assert plan.wgp_mode is True


def test_nvidia_validate_tuning_rejects_invalid_tables() -> None:
    """Verify NVIDIA validator catches illegal fused-Q, register bounds, and missing rules."""
    sm120 = nv_tuning.ARCH_TUNINGS["sm120"]

    bad_rule = nv_tuning.NvidiaAttentionRule(
        head_dim=64,
        window_mode="none",
        quantized_query=True,
        cfg=nv_tuning.NvidiaAttentionConfig(block_m=64, fuse_query_quantization=True),
    )
    bad_rule_tbl = replace(
        sm120,
        attention=replace(sm120.attention, rules=(bad_rule, *sm120.attention.rules)),
    )
    with pytest.raises(ValueError, match="fuse_query_quantization=True"):
        nv_tuning.validate_tuning(bad_rule_tbl, arch="sm120")

    bad_wildcard = nv_tuning.NvidiaAttentionRule(
        head_dim=64,
        window_mode=None,
        quantized_query=None,
        cfg=nv_tuning.NvidiaAttentionConfig(block_m=64, fuse_query_quantization=True),
    )
    bad_wildcard_tbl = replace(
        sm120,
        attention=replace(sm120.attention, rules=(bad_wildcard, *sm120.attention.rules)),
    )
    with pytest.raises(ValueError, match="fuse_query_quantization=True"):
        nv_tuning.validate_tuning(bad_wildcard_tbl, arch="sm120")

    bad_reg = nv_tuning.NvidiaAttentionRule(
        head_dim=128,
        cfg=nv_tuning.NvidiaAttentionConfig(block_m=64, max_registers=32),
    )
    bad_reg_tbl = replace(
        sm120,
        attention=replace(sm120.attention, rules=(bad_reg, *sm120.attention.rules)),
    )
    with pytest.raises(ValueError, match="max_registers"):
        nv_tuning.validate_tuning(bad_reg_tbl, arch="sm120")

    only_d64 = tuple(r for r in sm120.attention.rules if r.head_dim == 64)
    only_d64_tbl = replace(sm120, attention=replace(sm120.attention, rules=only_d64))
    with pytest.raises(ValueError, match="No matching NVIDIA"):
        nv_tuning.validate_tuning(only_d64_tbl, arch="sm120")


def test_amd_validate_tuning_rejects_invalid_tables() -> None:
    """Verify AMD tuning validator catches illegal windowed peel_boundary and missing rules."""
    gfx1201 = amd_tuning.ARCH_TUNINGS["gfx1201"]

    bad_windowed = amd_tuning.AmdAttentionRule(
        head_dim=128,
        window_mode="windowed",
        cfg=amd_tuning.AmdAttentionConfig(peel_boundary=True, wgp_mode=True),
    )
    bad_windowed_tbl = replace(
        gfx1201,
        attention=replace(gfx1201.attention, rules=(bad_windowed, *gfx1201.attention.rules)),
    )
    with pytest.raises(ValueError, match="peel_boundary=True"):
        amd_tuning.validate_tuning(bad_windowed_tbl, arch="gfx1201")

    bad_catchall = amd_tuning.AmdAttentionRule(
        head_dim=128,
        window_mode=None,
        cfg=amd_tuning.AmdAttentionConfig(peel_boundary=True, wgp_mode=True),
    )
    bad_catchall_tbl = replace(
        gfx1201,
        attention=replace(gfx1201.attention, rules=(bad_catchall, *gfx1201.attention.rules)),
    )
    with pytest.raises(ValueError, match="peel_boundary=True"):
        amd_tuning.validate_tuning(bad_catchall_tbl, arch="gfx1201")

    only_d64 = tuple(r for r in gfx1201.attention.rules if r.head_dim == 64)
    only_d64_tbl = replace(gfx1201, attention=replace(gfx1201.attention, rules=only_d64))
    with pytest.raises(ValueError, match="No matching AMD"):
        amd_tuning.validate_tuning(only_d64_tbl, arch="gfx1201")


def test_pinned_backend_overrides_are_respected() -> None:
    """Verify make_backend(arch) pins a custom tuning table without device probes."""
    sm120 = nv_tuning.ARCH_TUNINGS["sm120"]
    custom_nv = replace(
        sm120,
        attention=replace(sm120.attention, output_ctas_per_sm=4),
    )
    nv_be = nv_backend.make_backend(custom_nv)
    nv_plan = nv_be.plan_attention(
        AcceleratorTarget("cuda", "sm120"),
        PiperAttentionInputs(head_dim=64, window_mode="none"),
    )
    assert nv_plan.output_ctas_per_sm == 4

    gfx1201 = amd_tuning.ARCH_TUNINGS["gfx1201"]
    custom_amd = replace(
        gfx1201,
        attention=amd_tuning.AmdAttentionTuning(
            rules=(
                amd_tuning.AmdAttentionRule(
                    head_dim=64,
                    cfg=amd_tuning.AmdAttentionConfig(peel_boundary=False, wgp_mode=False),
                ),
                amd_tuning.AmdAttentionRule(
                    head_dim=128,
                    cfg=amd_tuning.AmdAttentionConfig(peel_boundary=False, wgp_mode=False),
                ),
            )
        ),
    )
    amd_be = amd_backend.make_backend(custom_amd)
    amd_plan = amd_be.plan_attention(
        AcceleratorTarget("hip", "gfx1201"),
        PiperAttentionInputs(head_dim=128, window_mode="causal"),
    )
    assert amd_plan.peel_boundary is False
    assert amd_plan.wgp_mode is False
