"""AMD RDNA4 (gfx1200/gfx1201) Model C autotuning stage definitions for dense Piper Attention."""

from __future__ import annotations

from collections.abc import Callable
from functools import cache

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._piper._amd import launch as amd_launch
from piper_kernels.attention._piper._amd import tuning as amd_tuning
from piper_kernels.attention._piper._amd.kernels import dense_piper_attention_amd_kernel
from piper_kernels.attention._piper._tuning import HEAD_DIM_VALUES, LseMergeConfig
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
    triton_spills,
)
from ._harness import (
    LSE_MERGE_SHAPES,
    LSE_MERGE_SPACE,
    AttentionFixture,
    attention_workloads,
    build_lse_merge_harness,
    build_lse_merge_patch,
    make_attention_checker,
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


def _prepare_amd_attention(
    dev: torch.device,
    target: AcceleratorTarget,
) -> StageHarness[AmdAttentionShape, amd_tuning.AmdAttentionConfig]:
    prod = amd_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported AMD target {target}")

    reference_by_shape: dict[tuple[int, ...], torch.Tensor] = {}

    @cache
    def _spill_bundle(
        head_dim: int, window_mode: WindowMode
    ) -> tuple[AttentionFixture, PreparedContextOperands, PreparedQueryOperands]:
        wl = attention_workloads(head_dim, window_mode)[0]
        fix = make_attention_fixture(
            dev,
            wl,
            seed=600 + head_dim + WINDOW_MODES.index(window_mode),
            qk_quantization="per_warp",
            compute_reference=False,
        )
        ctx = amd_launch.prepare_context(
            fix.key_bhsd,
            fix.value_bhsd,
            is_causal=wl.is_causal,
            window_left=wl.window_left,
            window_right=wl.window_right,
        )
        pq = amd_launch.prepare_query(fix.query_bhsd, fix.scale)
        return fix, ctx, pq

    def spills(shape: AmdAttentionShape, cfg: amd_tuning.AmdAttentionConfig) -> int:
        head_dim, window_mode = shape
        fix, ctx, pq = _spill_bundle(head_dim, window_mode)
        launch = amd_launch.AmdAttentionLaunch(
            peel_boundary=cfg.peel_boundary,
            wgp_mode=cfg.wgp_mode,
        )
        out = torch.empty_like(fix.query_bhsd)
        lse = torch.empty(fix.query_bhsd.shape[:3], device=dev, dtype=torch.float32)
        probes: list[Callable[[], object]] = [
            lambda: amd_launch.launch_attention_into(ctx, pq, out, launch=launch),
            lambda: amd_launch.launch_attention_into(ctx, pq, out, lse=lse, launch=launch),
        ]
        return triton_spills(
            dense_piper_attention_amd_kernel,
            probes,
            include_amd_sgpr=True,
        )

    def runners(
        shape: AmdAttentionShape,
    ) -> list[Callable[[amd_tuning.AmdAttentionConfig], torch.Tensor]]:
        head_dim, window_mode = shape
        out_runners: list[Callable[[amd_tuning.AmdAttentionConfig], torch.Tensor]] = []
        for idx, wl in enumerate(attention_workloads(head_dim, window_mode)):
            fix = make_attention_fixture(
                dev,
                wl,
                seed=200 + head_dim + WINDOW_MODES.index(window_mode) * 10 + idx,
                qk_quantization="per_warp",
                compute_reference=(idx == 0),
            )
            if fix.reference_bhsd is not None:
                reference_by_shape[tuple(fix.reference_bhsd.shape)] = fix.reference_bhsd
            ctx = amd_launch.prepare_context(
                fix.key_bhsd,
                fix.value_bhsd,
                is_causal=wl.is_causal,
                window_left=wl.window_left,
                window_right=wl.window_right,
            )
            pq = amd_launch.prepare_query(fix.query_bhsd, fix.scale)
            output = torch.empty_like(fix.query_bhsd)

            def _make_runner(
                c: PreparedContextOperands = ctx,
                q: PreparedQueryOperands = pq,
                out_buf: torch.Tensor = output,
            ) -> Callable[[amd_tuning.AmdAttentionConfig], torch.Tensor]:
                def _run(cfg: amd_tuning.AmdAttentionConfig) -> torch.Tensor:
                    launch = amd_launch.AmdAttentionLaunch(
                        peel_boundary=cfg.peel_boundary,
                        wgp_mode=cfg.wgp_mode,
                    )
                    return amd_launch.launch_attention_into(c, q, out_buf, launch=launch)

                return _run

            out_runners.append(_make_runner())
        return out_runners

    return StageHarness(
        runners=runners,
        spills=spills,
        check=make_attention_checker(reference_by_shape),
    )


def _prepare_amd_lse_merge(
    dev: torch.device,
    target: AcceleratorTarget,
) -> StageHarness[str, LseMergeConfig]:
    if amd_tuning.resolve_arch_tuning(target) is None:
        raise ValueError(f"Unsupported AMD target {target}")
    return build_lse_merge_harness(dev, include_amd_sgpr=True)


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

LSE_MERGE = register_stage(
    StageDefinition[str, LseMergeConfig](
        stage_id="piper_attention.lse_merge",
        backends=("hip",),
        description=(
            "Tune AMD RDNA4 multi-wave LSE merge kernel warp count across contiguous, "
            "strided, and sink-enabled merge workloads with AMDGPU VGPR+SGPR spill verification."
        ),
        tuning=amd_tuning,
        patch_field="lse_merge",
        shapes=LSE_MERGE_SHAPES,
        space=LSE_MERGE_SPACE,
        prod_cfg=lambda arch, _s: arch.lse_merge,
        build_patch=build_lse_merge_patch,
        candidate_patch=lambda _s, c: {"num_warps": c.num_warps},
        prepare=_prepare_amd_lse_merge,
        coarse_anchor_only=False,
    )
)

__all__ = [
    "AMD_ATTENTION_SHAPES",
    "AMD_ATTENTION_SPACE",
    "ATTENTION",
    "LSE_MERGE",
    "AmdAttentionShape",
    "build_amd_attention_rules",
]
