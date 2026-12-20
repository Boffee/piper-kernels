"""CPU unit tests for the shared head-split ConvRot INT8 epilogue planner."""

from __future__ import annotations

from piper_kernels._triton import amd_compiler_workarounds
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.weights._convrot.int8.dispatch import (
    convrot_head_epilogue_flags,
    plan_convrot_head_epilogue,
)


def test_plan_convrot_head_epilogue_nvidia_host_and_in_kernel_pdl() -> None:
    """Verify SM12x host-gated PDL, in-kernel-gated PDL (trellis_kv), and SM8x no-PDL."""
    sm120 = AcceleratorTarget("cuda", "sm120")
    sm89 = AcceleratorTarget("cuda", "sm89")

    # Standard host-gated SM120 decode (total_tokens <= 16): PDL enabled, no per-Hq grid cap.
    p_host = plan_convrot_head_epilogue(
        batch=1,
        seq_q=1,
        q_heads=32,
        head_dim=128,
        group_size=256,
        has_input_scale=False,
        target=sm120,
    )
    assert p_host.use_fused is True
    assert p_host.needs_stride64 is True
    assert p_host.needs_rot_buf is True
    assert p_host.use_last_cta is False
    assert p_host.reduce_pdl_kwargs == {"pdl_launch_dependents": True}
    assert p_host.quant_stride64_kwargs == {
        "pdl_wait": True,
        "pdl_launch_dependents": True,
        "launch_pdl": True,
    }
    assert p_host.quant_groups_kwargs == p_host.quant_stride64_kwargs

    # Above host PDL cap (> 16 tokens): host-gated PDL disables cleanly.
    p_large = plan_convrot_head_epilogue(
        batch=2,
        seq_q=16,
        q_heads=32,
        head_dim=128,
        group_size=256,
        has_input_scale=False,
        target=sm120,
    )
    assert p_large.reduce_pdl_kwargs == {}
    assert p_large.quant_stride64_kwargs == {}
    assert p_large.quant_groups_kwargs == {}

    # In-kernel-gated PDL (trellis_kv autotuned pdl_max_epilogue_tokens=8): emits pdl_max_grid_x.
    p_trellis = plan_convrot_head_epilogue(
        batch=4,
        seq_q=8,
        q_heads=16,
        head_dim=128,
        group_size=256,
        has_input_scale=False,
        target=sm120,
        use_last_cta=False,
        pdl_max_tokens=8,
        pdl_in_kernel_gate=True,
    )
    assert p_trellis.reduce_pdl_kwargs == {"pdl_launch_dependents": True, "pdl_max_grid_x": 128}
    assert p_trellis.quant_stride64_kwargs == {
        "pdl_wait": True,
        "pdl_launch_dependents": True,
        "launch_pdl": True,
        "pdl_max_grid_x": 8,
    }
    assert p_trellis.quant_groups_kwargs == {
        "pdl_wait": True,
        "pdl_launch_dependents": True,
        "launch_pdl": True,
        "pdl_max_grid_x": 128,
    }

    # SM89 disables PDL even when caller passes a positive pdl_max_tokens.
    for pdl_max_tokens, in_kernel_gate in ((None, False), (8, True)):
        p_sm89 = plan_convrot_head_epilogue(
            batch=1,
            seq_q=1,
            q_heads=32,
            head_dim=128,
            group_size=256,
            has_input_scale=False,
            target=sm89,
            pdl_max_tokens=pdl_max_tokens,
            pdl_in_kernel_gate=in_kernel_gate,
        )
        assert p_sm89.reduce_pdl_kwargs == {}
        assert p_sm89.quant_stride64_kwargs == {}
        assert p_sm89.quant_groups_kwargs == {}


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
    assert p_small.recip_scale is True
    assert p_small.num_heads_pad == 16
    assert p_small.reduce_pdl_kwargs == {}
    assert p_small.quant_stride64_kwargs == amd_compiler_workarounds.lds_only_fence_options(True)
    assert p_small.quant_groups_kwargs == {}

    p_large = plan_convrot_head_epilogue(
        batch=2,
        seq_q=16,
        q_heads=16,
        head_dim=128,
        group_size=256,
        has_input_scale=False,
        target=gfx1201,
    )
    assert p_large.use_last_cta is False
    assert p_large.num_heads_pad == 1
    assert p_large.quant_stride64_kwargs == amd_compiler_workarounds.lds_only_fence_options(True)

    # Wide-group fallback: D=64/gs=256 and D=128/gs=256 with in_features > 4096 (q_heads=48).
    for q_heads, head_dim in ((8, 64), (48, 128)):
        assert convrot_head_epilogue_flags(
            q_heads=q_heads, head_dim=head_dim, group_size=256, has_input_scale=False
        ) == (False, False)
        p_fb = plan_convrot_head_epilogue(
            batch=1,
            seq_q=1,
            q_heads=q_heads,
            head_dim=head_dim,
            group_size=256,
            has_input_scale=False,
            target=gfx1201,
        )
        assert p_fb.is_convrot is True
        assert p_fb.use_fused is False
        assert p_fb.h4_groups == 0
        assert p_fb.use_last_cta is False
