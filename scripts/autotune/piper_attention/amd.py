"""AMD RDNA4 (gfx1200/gfx1201) Model C autotuning stage definitions for dense Piper Attention."""

from __future__ import annotations

from collections.abc import Callable

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._piper._amd import launch as amd_launch
from piper_kernels.attention._piper._amd import tuning as amd_tuning
from piper_kernels.attention._piper._amd.kernels import piper_attention_amd_kernel
from piper_kernels.attention._piper._tuning import HEAD_DIM_VALUES
from piper_kernels.attention._piper.contracts import (
    WINDOW_MODES,
    PreparedContextOperands,
    PreparedQueryOperands,
    WindowMode,
)

from ..engine import (
    CandidateFamily,
    StageDefinition,
    StageHarness,
    StageReport,
    register_stage,
    resolve_prod_tuning,
)
from ._harness import (
    AttentionFixture,
    build_attention_harness,
    make_attention_fixture,
)

type AmdAttentionShape = tuple[int, WindowMode]

AMD_ATTENTION_SHAPES: tuple[AmdAttentionShape, ...] = tuple(
    (head_dim, window_mode) for head_dim in HEAD_DIM_VALUES for window_mode in WINDOW_MODES
)

AMD_ATTENTION_SPACE = (
    CandidateFamily(
        amd_tuning.AmdAttentionConfig,
        axes={
            "peel_boundary": (False, True),
            "wgp_mode": (True, False),
        },
    ),
)


def build_amd_attention_rules(
    report: StageReport[AmdAttentionShape, amd_tuning.AmdAttentionConfig],
) -> tuple[amd_tuning.AmdAttentionRule, ...]:
    """Compress all 6 ``(head_dim, window_mode)`` winners losslessly."""
    winners = {res.shape: res.winner for res in report.results}
    rules: list[amd_tuning.AmdAttentionRule] = []
    for head_dim in HEAD_DIM_VALUES:
        windowed_cfg = winners[(head_dim, "windowed")]
        for wm in ("none", "causal"):
            wm_cfg = winners[(head_dim, wm)]
            if wm_cfg != windowed_cfg:
                rules.append(
                    amd_tuning.AmdAttentionRule(
                        head_dim=head_dim,
                        window_mode=wm,
                        cfg=wm_cfg,
                    )
                )
        rules.append(amd_tuning.AmdAttentionRule(head_dim=head_dim, cfg=windowed_cfg))
    return tuple(rules)


def _prepare_amd_operands(
    fix: AttentionFixture,
) -> tuple[PreparedContextOperands, PreparedQueryOperands]:
    wl = fix.workload
    ctx = amd_launch.prepare_context(
        fix.key_bhsd,
        fix.value_bhsd,
        is_causal=wl.is_causal,
        window_left=wl.window_left,
        window_right=wl.window_right,
    )
    return ctx, amd_launch.prepare_query(fix.query_bhsd, fix.scale)


def _prepare_amd_attention(
    dev: torch.device,
    target: AcceleratorTarget,
) -> StageHarness[AmdAttentionShape, amd_tuning.AmdAttentionConfig]:
    resolve_prod_tuning(amd_tuning.resolve_arch_tuning, target)
    spill_cache: dict[AmdAttentionShape, tuple[PreparedContextOperands, PreparedQueryOperands]] = {}

    def _make_spill_launcher(
        shape: AmdAttentionShape,
        cfg: amd_tuning.AmdAttentionConfig,
        get_fixture: Callable[[int, WindowMode], AttentionFixture],
    ) -> Callable[[torch.Tensor, torch.Tensor | None], object]:
        if shape not in spill_cache:
            spill_cache[shape] = _prepare_amd_operands(get_fixture(shape[0], shape[1]))
        ctx, pq = spill_cache[shape]
        launch = amd_launch.AmdAttentionLaunch(
            peel_boundary=cfg.peel_boundary,
            wgp_mode=cfg.wgp_mode,
        )
        return lambda out, lse: amd_launch.launch_attention_into(
            ctx, pq, out, lse=lse, launch=launch
        )

    def _make_runner(
        _shape: AmdAttentionShape,
        fix: AttentionFixture,
        output: torch.Tensor,
    ) -> Callable[[amd_tuning.AmdAttentionConfig], torch.Tensor]:
        ctx, pq = _prepare_amd_operands(fix)

        def _run(cfg: amd_tuning.AmdAttentionConfig) -> torch.Tensor:
            launch = amd_launch.AmdAttentionLaunch(
                peel_boundary=cfg.peel_boundary,
                wgp_mode=cfg.wgp_mode,
            )
            return amd_launch.launch_attention_into(ctx, pq, output, launch=launch)

        return _run

    return build_attention_harness(
        dev,
        target,
        kernel=piper_attention_amd_kernel,
        qk_quantization="per_warp",
        seed_base=200,
        make_runner=_make_runner,
        make_spill_launcher=_make_spill_launcher,
        make_fixture=make_attention_fixture,
    )


ATTENTION = register_stage(
    StageDefinition[AmdAttentionShape, amd_tuning.AmdAttentionConfig](
        stage_id="piper_attention.attention",
        backends=("hip",),
        description=(
            "Tune AMD RDNA4 dense Piper Attention (peel_boundary, wgp_mode) rules across "
            "head_dim 64/128 and all window modes with AMDGPU VGPR+SGPR spill verification."
        ),
        tuning=amd_tuning,
        rules_field="attention",
        shapes=AMD_ATTENTION_SHAPES,
        space=AMD_ATTENTION_SPACE,
        spill_key=lambda s, c: (s[0], s[1], c),
        prod_cfg=lambda arch, s: amd_tuning.match_attention_rule(
            arch.attention,
            head_dim=s[0],
            window_mode=s[1],
        ),
        build_rules=build_amd_attention_rules,
        candidate_rule=lambda s, c: amd_tuning.AmdAttentionRule(
            head_dim=s[0],
            window_mode=s[1],
            cfg=c,
        ),
        prepare=_prepare_amd_attention,
        coarse_anchor_only=False,
    )
)

__all__ = [
    "AMD_ATTENTION_SHAPES",
    "AMD_ATTENTION_SPACE",
    "ATTENTION",
    "AmdAttentionShape",
    "build_amd_attention_rules",
]
