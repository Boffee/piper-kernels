"""CPU unit tests for the shared head-split ConvRot INT8 epilogue planner."""

from __future__ import annotations

from piper_kernels._triton import amd_compiler_workarounds
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.weights._convrot.int8.dispatch import (
    convrot_head_needs_rot_buf,
    plan_convrot_head_epilogue,
)


def test_plan_convrot_head_epilogue_nvidia_pdl_and_caps() -> None:
    """Verify SM12x unified in-kernel PDL gating (default & custom caps) and SM8x no-PDL."""
    sm120 = AcceleratorTarget("cuda", "sm120")
    sm89 = AcceleratorTarget("cuda", "sm89")

    # Default SM120 cap (16 tokens): unified in-kernel gate emits pdl_max_grid_x.
    p_def = plan_convrot_head_epilogue(
        batch=1,
        seq_q=1,
        q_heads=32,
        head_dim=128,
        group_size=256,
        has_input_scale=False,
        target=sm120,
    )
    assert p_def.use_fused is True
    assert p_def.needs_stride64 is True
    assert p_def.needs_rot_buf is True
    assert p_def.use_last_cta is False
    assert p_def.pdl_max_tokens == 16
    assert p_def.reduce_constexprs() == {
        "convrot_h4_groups": 128,
        "needs_stride64": True,
        "has_static_scale": False,
        "use_last_cta_quant": False,
        "num_heads_pad": 1,
        "accelerator_backend": "cuda",
        "pdl_launch_dependents": True,
        "pdl_max_grid_x": 512,
    }
    assert p_def.quant_launch_kwargs() == {
        "pdl_wait": True,
        "pdl_launch_dependents": True,
        "launch_pdl": True,
        "pdl_max_grid_x": 16,
    }

    # Custom cap (trellis_kv autotuned pdl_epilogue_max_tokens=8) with parallel groups quant.
    p_trellis = plan_convrot_head_epilogue(
        batch=4,
        seq_q=8,
        q_heads=16,
        head_dim=128,
        group_size=64,
        has_input_scale=False,
        target=sm120,
        use_last_cta=False,
        pdl_max_tokens=8,
    )
    assert p_trellis.pdl_max_tokens == 8
    assert p_trellis.reduce_constexprs()["pdl_max_grid_x"] == 128
    assert p_trellis.quant_launch_kwargs() == {
        "pdl_wait": True,
        "pdl_launch_dependents": True,
        "launch_pdl": True,
        "pdl_max_grid_x": 128,
    }

    # Explicit pdl_max_tokens=0 and SM89 both disable PDL cleanly.
    for target, cap in ((sm120, 0), (sm89, None), (sm89, 8)):
        p_off = plan_convrot_head_epilogue(
            batch=1,
            seq_q=1,
            q_heads=32,
            head_dim=128,
            group_size=256,
            has_input_scale=False,
            target=target,
            pdl_max_tokens=cap,
        )
        assert p_off.pdl_max_tokens == 0
        assert p_off.reduce_constexprs()["pdl_launch_dependents"] is False
        assert p_off.reduce_constexprs()["pdl_max_grid_x"] == 0
        assert p_off.quant_launch_kwargs() == {}


def test_plan_convrot_head_epilogue_static_amd_and_fallbacks() -> None:
    """Verify static-scale direct store, AMD RDNA4 last-CTA/fences, and wide-group fallbacks."""
    sm120 = AcceleratorTarget("cuda", "sm120")
    gfx1201 = AcceleratorTarget("hip", "gfx1201")

    # Static scale with gs <= D: direct INT8 store, no rot_buf, no last-CTA on either vendor.
    for target in (sm120, gfx1201):
        p_static = plan_convrot_head_epilogue(
            batch=1,
            seq_q=1,
            q_heads=32,
            head_dim=128,
            group_size=64,
            has_input_scale=True,
            target=target,
        )
        assert p_static.use_fused is True
        assert p_static.has_static_scale is True
        assert p_static.needs_rot_buf is False
        assert p_static.use_last_cta is False
        assert p_static.quant_launch_kwargs() == {}

    # Static scale with D=128, gs=256: still needs rot_buf for cross-head stride-64 butterfly.
    p_static_s64 = plan_convrot_head_epilogue(
        batch=1,
        seq_q=1,
        q_heads=32,
        head_dim=128,
        group_size=256,
        has_input_scale=True,
        target=gfx1201,
    )
    assert p_static_s64.use_fused is True
    assert p_static_s64.needs_stride64 is True
    assert p_static_s64.needs_rot_buf is True
    assert p_static_s64.use_last_cta is True

    # AMD RDNA4 last-CTA (<=16 tokens) vs parallel (>16 tokens) + LDS fence options.
    p_small = plan_convrot_head_epilogue(
        batch=1,
        seq_q=16,
        q_heads=16,
        head_dim=128,
        group_size=256,
        has_input_scale=False,
        target=gfx1201,
    )
    assert p_small.use_last_cta is True
    assert p_small.accel_backend == "hip"
    assert p_small.num_heads_pad == 16
    assert p_small.pdl_max_tokens == 0
    assert p_small.quant_launch_kwargs() == {}

    p_large_s64 = plan_convrot_head_epilogue(
        batch=2,
        seq_q=16,
        q_heads=16,
        head_dim=128,
        group_size=256,
        has_input_scale=False,
        target=gfx1201,
    )
    assert p_large_s64.use_last_cta is False
    assert p_large_s64.num_heads_pad == 1
    expected_lds_opts = amd_compiler_workarounds.lds_only_fence_options(True)
    assert p_large_s64.quant_launch_kwargs() == expected_lds_opts

    p_large_grp = plan_convrot_head_epilogue(
        batch=2,
        seq_q=16,
        q_heads=16,
        head_dim=128,
        group_size=64,
        has_input_scale=False,
        target=gfx1201,
    )
    assert p_large_grp.use_last_cta is False
    assert p_large_grp.quant_launch_kwargs() == {}

    # Wide-group fallback: D=64/gs=256 and D=128/gs=256 with in_features > 4096 (q_heads=48).
    for q_heads, head_dim in ((8, 64), (48, 128)):
        assert (
            convrot_head_needs_rot_buf(
                q_heads=q_heads, head_dim=head_dim, group_size=256, has_input_scale=False
            )
            is False
        )
        p_fb = plan_convrot_head_epilogue(
            batch=1,
            seq_q=1,
            q_heads=q_heads,
            head_dim=head_dim,
            group_size=256,
            has_input_scale=False,
            target=gfx1201,
        )
        assert p_fb.group_size == 256
        assert p_fb.use_fused is False
        assert p_fb.h4_groups == 0
        assert p_fb.use_last_cta is False
        assert p_fb.pdl_max_tokens == 0
