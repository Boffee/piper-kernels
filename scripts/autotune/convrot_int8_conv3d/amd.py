"""AMD RDNA4 Model C autotuning stages for ConvRot INT8 Conv3D."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import cache

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops._conv3d.convrot.int8 import dispatch, kernels
from piper_kernels.ops._conv3d.convrot.int8._amd import backend as amd_backend
from piper_kernels.ops._conv3d.convrot.int8._amd import tuning as amd_tuning
from piper_kernels.ops._conv3d.convrot.int8.contracts import (
    Conv3dPlanInputs,
    ConvolutionExecutionPlan,
    ConvolutionPlan,
    PreparationPlan,
    tile_count,
)

from ..engine import (
    CandidateFamily,
    Guard,
    Refine,
    StageDefinition,
    StageHarness,
    StageReport,
    default_int8_parity,
    register_stage,
    resolve_tuning_arch,
    triton_spills,
)
from ._harness import (
    PreparationFixture,
    PreparedConv3dFixture,
    make_preparation_fixture,
    make_prepared_conv3d_fixture,
    spatial_dims_for_rows,
)

type AmdPreparationShape = int | None
type AmdConvolutionShape = tuple[int, int | None]

_AMD_PREPARATION_SHAPES: tuple[AmdPreparationShape, ...] = (128, 256, 512, 1024, 2048, None)

_AMD_CONVOLUTION_ROW_TIERS: tuple[int, ...] = (96, 1280, 5040, 20160, 40800)
_AMD_CONVOLUTION_OUT_TIERS: tuple[int | None, ...] = (64, 128, 256, 512, None)
_AMD_CONVOLUTION_SHAPES: tuple[AmdConvolutionShape, ...] = tuple(
    (rows, out_tier)
    for out_tier in _AMD_CONVOLUTION_OUT_TIERS
    for rows in _AMD_CONVOLUTION_ROW_TIERS
)


def _amd_preparation_probe_channels(shape: AmdPreparationShape) -> int:
    return 4096 if shape is None else shape


def _amd_preparation_workloads(channels: int) -> tuple[tuple[int, int], ...]:
    if channels <= 128:
        return ((64, 40800), (128, 40800))
    if channels == 256:
        return ((256, 40800), (256, 293760))
    if channels == 512:
        return ((512, 20160),)
    if channels == 1024:
        return ((1024, 5120),)
    if channels == 2048:
        return ((2048, 2048),)
    return ((channels, 1024),)


def _match_amd_preparation_prod(
    arch: amd_tuning.AmdArchTuning, shape: AmdPreparationShape
) -> amd_tuning.AmdPreparationConfig:
    return amd_tuning.match_preparation_config(
        arch, channels=_amd_preparation_probe_channels(shape)
    )


def build_amd_preparation_rules(
    report: StageReport[AmdPreparationShape, amd_tuning.AmdPreparationConfig],
) -> tuple[amd_tuning.AmdPreparationRule, ...]:
    """Compress winning AMD preparation configs across channel tiers into minimal rules."""
    ordered = sorted(
        ((res.shape, res.winner) for res in report.results),
        key=lambda item: (1 if item[0] is None else 0, item[0] or 0),
    )
    runs: list[tuple[int | None, amd_tuning.AmdPreparationConfig]] = []
    for ch_tier, cfg in ordered:
        if runs and runs[-1][1] == cfg:
            runs[-1] = (ch_tier, cfg)
        else:
            runs.append((ch_tier, cfg))
    if not runs:
        raise ValueError("build_amd_preparation_rules received empty results")
    return tuple(
        amd_tuning.AmdPreparationRule(
            max_channels=None if idx == len(runs) - 1 else ch_tier,
            cfg=cfg,
        )
        for idx, (ch_tier, cfg) in enumerate(runs)
    )


def _validate_amd_preparation_cand(
    target: AcceleratorTarget,
    shape: AmdPreparationShape,
    cfg: amd_tuning.AmdPreparationConfig,
) -> None:
    base = amd_tuning.resolve_arch_tuning(target)
    if base is None:
        raise ValueError(f"Unsupported AMD target {target}")
    arch_name = resolve_tuning_arch(amd_tuning, target)
    rule = amd_tuning.AmdPreparationRule(max_channels=shape, cfg=cfg)
    amd_tuning.validate_tuning(
        replace(
            base,
            preparation=replace(base.preparation, rules=(rule, base.preparation.rules[-1])),
        ),
        arch=arch_name,
    )


def _prepare_amd_preparation(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[AmdPreparationShape, amd_tuning.AmdPreparationConfig]:
    prod = amd_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported AMD target {target}")

    @cache
    def _spill_fixture(channels: int, group_norm: bool) -> PreparationFixture:
        # Use odd non-power-of-two spatial dims so constexpr division is not folded to bit shifts.
        return make_preparation_fixture(
            dev,
            channels=channels,
            frames=3,
            height=17,
            width=19,
            group_norm=group_norm,
            seed=620 + channels + int(group_norm),
        )

    def _run_fixture(fix: PreparationFixture, cfg: amd_tuning.AmdPreparationConfig) -> torch.Tensor:
        plan = PreparationPlan(block_m=cfg.block_m, num_warps=cfg.num_warps)
        if fix.norm_weight is not None and fix.norm_bias is not None:
            return dispatch.prepare_group_norm_silu_input(
                fix.activation,
                fix.norm_weight,
                fix.norm_bias,
                fix.norm_groups,
                fix.norm_epsilon,
                fix.group_size,
                fix.input_scale,
                plan=plan,
                accelerator_backend="hip",
            )
        return dispatch.prepare_input(
            fix.activation,
            fix.group_size,
            fix.input_scale,
            plan=plan,
            accelerator_backend="hip",
        )

    def spills(shape: AmdPreparationShape, cfg: amd_tuning.AmdPreparationConfig) -> int:
        channels = _amd_preparation_probe_channels(shape)
        fixtures = [_spill_fixture(channels, gn) for gn in (False, True)]
        probes = [lambda f=fix, c=cfg: _run_fixture(f, c) for fix in fixtures]
        return triton_spills(
            kernels.prepare_channelwise_kernel,
            probes,
            include_amd_sgpr=True,
        )

    def runners(
        shape: AmdPreparationShape,
    ) -> list[Callable[[amd_tuning.AmdPreparationConfig], torch.Tensor]]:
        channels = _amd_preparation_probe_channels(shape)
        out: list[Callable[[amd_tuning.AmdPreparationConfig], torch.Tensor]] = []
        for idx, (ch, rows) in enumerate(_amd_preparation_workloads(channels)):
            frames, height, width = spatial_dims_for_rows(rows)
            for gn in (False, True):
                fix = make_preparation_fixture(
                    dev,
                    channels=ch,
                    frames=frames,
                    height=height,
                    width=width,
                    group_norm=gn,
                    seed=120 + ch + rows + int(gn) + idx,
                )

                def _make_runner(
                    f: PreparationFixture = fix,
                ) -> Callable[[amd_tuning.AmdPreparationConfig], torch.Tensor]:
                    return lambda cfg: _run_fixture(f, cfg)

                out.append(_make_runner())
        return out

    return StageHarness(
        runners=runners,
        spills=spills,
        check=default_int8_parity,
    )


def _amd_convolution_workloads(out_tier: int | None) -> tuple[tuple[int, int], ...]:
    if out_tier is None:
        return ((1024, 512),)
    if out_tier == 512:
        return ((512, 256), (512, 512))
    if out_tier == 256:
        return ((256, 256),)
    if out_tier == 128:
        return ((128, 128), (128, 256))
    return ((64, 64), (64, 128))


def _match_amd_convolution_prod(
    arch: amd_tuning.AmdArchTuning, shape: AmdConvolutionShape
) -> amd_tuning.AmdConvolutionConfig:
    rows, out_tier = shape
    outputs = 1024 if out_tier is None else out_tier
    return amd_tuning.match_convolution_config(arch, rows=rows, outputs=outputs)


def _amd_convolution_rule(
    max_rows: int | None,
    max_outputs: int | None,
    cfg: amd_tuning.AmdConvolutionConfig,
) -> amd_tuning.AmdConvolutionRule:
    min_rows = 128 if cfg.block_m == 128 else (64 if cfg.block_n > 64 else None)
    return amd_tuning.AmdConvolutionRule(
        max_rows=max_rows,
        max_outputs=max_outputs,
        min_rows=min_rows,
        min_tiles=64 if cfg.block_m == 128 else None,
        require_aligned_n=(cfg.block_n == 256),
        cfg=cfg,
    )


def _is_guarded_convolution_rule(rule: amd_tuning.AmdConvolutionRule) -> bool:
    return (
        rule.min_rows is not None
        or rule.min_outputs is not None
        or rule.min_tiles is not None
        or rule.require_aligned_n
    )


def _append_amd_convolution_fallbacks(
    rules: list[amd_tuning.AmdConvolutionRule],
    report: StageReport[AmdConvolutionShape, amd_tuning.AmdConvolutionConfig],
) -> None:
    if rules[-1].require_aligned_n:
        unaligned_cfg = next(
            (
                res.winner
                for res in reversed(report.results)
                if res.winner.block_m == 128 and res.winner.block_n == 128
            ),
            amd_tuning.AmdConvolutionConfig(128, 128, 64, 8, 2),
        )
        rules.append(
            amd_tuning.AmdConvolutionRule(
                min_rows=128,
                min_outputs=128,
                min_tiles=64,
                cfg=unaligned_cfg,
            )
        )
    last = rules[-1]
    if (
        last.max_rows is not None
        or last.max_outputs is not None
        or _is_guarded_convolution_rule(last)
    ):
        fallback_cfg = next(
            (
                res.winner
                for res in reversed(report.results)
                if res.winner.block_n == 64 and res.winner.block_m <= 64
            ),
            amd_tuning.AmdConvolutionConfig(32, 64, 64, 4, 2),
        )
        rules.append(amd_tuning.AmdConvolutionRule(cfg=fallback_cfg))


def _smooth_amd_convolution_tier(
    entries: list[tuple[int, amd_tuning.AmdConvolutionConfig]],
) -> list[tuple[int, amd_tuning.AmdConvolutionConfig]]:
    """Collapse isolated 1-point interior tie flip-flops across adjacent row tiers."""
    ordered = sorted(entries, key=lambda item: item[0])
    if len(ordered) <= 2:
        return ordered
    cfgs = [cfg for _, cfg in ordered]
    for idx in range(1, len(cfgs) - 1):
        if cfgs[idx - 1] == cfgs[idx + 1] and cfgs[idx] != cfgs[idx - 1]:
            cfgs[idx] = cfgs[idx - 1]
    return [(bound, cfg) for (bound, _), cfg in zip(ordered, cfgs, strict=True)]


def build_amd_convolution_rules(
    report: StageReport[AmdConvolutionShape, amd_tuning.AmdConvolutionConfig],
) -> tuple[amd_tuning.AmdConvolutionRule, ...]:
    """Compress AMD RDNA4 Conv3D winners into minimal validated first-match rules."""
    raw_by_tier: dict[int | None, list[tuple[int, amd_tuning.AmdConvolutionConfig]]] = {}
    for res in report.results:
        rows, out_tier = res.shape
        raw_by_tier.setdefault(out_tier, []).append((rows, res.winner))

    by_tier: dict[int | None, list[tuple[int | None, amd_tuning.AmdConvolutionConfig]]] = {}
    for out_tier, entries in raw_by_tier.items():
        ordered = _smooth_amd_convolution_tier(entries)
        runs: list[tuple[int, amd_tuning.AmdConvolutionConfig]] = []
        for bound, cfg in ordered:
            effective_bound = 127 if bound < 128 else bound
            if runs and runs[-1][1] == cfg:
                runs[-1] = (effective_bound, cfg)
            else:
                runs.append((effective_bound, cfg))
        by_tier[out_tier] = [
            (None if idx == len(runs) - 1 else bound, cfg) for idx, (bound, cfg) in enumerate(runs)
        ]

    ordered_tiers = sorted(by_tier, key=lambda t: (1 if t is None else 0, t or 0))
    kept_tiers = [
        tier
        for idx, tier in enumerate(ordered_tiers)
        if not (
            tier is not None
            and idx + 1 < len(ordered_tiers)
            and by_tier[tier] == by_tier[ordered_tiers[idx + 1]]
        )
    ]

    rules: list[amd_tuning.AmdConvolutionRule] = []
    for tier in kept_tiers:
        for max_rows, cfg in by_tier[tier]:
            rules.append(_amd_convolution_rule(max_rows, tier, cfg))
        if tier == 64 and rules and _is_guarded_convolution_rule(rules[-1]):
            narrow_cfg = next(
                (
                    cfg
                    for _, cfg in sorted(raw_by_tier[64], key=lambda item: item[0], reverse=True)
                    if cfg.block_m <= 64 and cfg.block_n == 64
                ),
                amd_tuning.AmdConvolutionConfig(32, 64, 64, 4, 2),
            )
            rules.append(amd_tuning.AmdConvolutionRule(max_outputs=64, cfg=narrow_cfg))
    if not rules:
        raise ValueError("build_amd_convolution_rules received empty results")

    _append_amd_convolution_fallbacks(rules, report)
    return tuple(rules)


def _validate_amd_convolution_cand(
    target: AcceleratorTarget,
    shape: AmdConvolutionShape,
    cfg: amd_tuning.AmdConvolutionConfig,
) -> None:
    base = amd_tuning.resolve_arch_tuning(target)
    if base is None:
        raise ValueError(f"Unsupported AMD target {target}")
    arch_name = resolve_tuning_arch(amd_tuning, target)
    rows, out_tier = shape
    rule = amd_tuning.AmdConvolutionRule(
        max_rows=rows,
        max_outputs=out_tier,
        min_rows=128 if cfg.block_m == 128 else None,
        min_tiles=64 if cfg.block_m == 128 else None,
        require_aligned_n=(cfg.block_n == 256),
        cfg=cfg,
    )
    amd_tuning.validate_tuning(
        replace(
            base,
            convolution=replace(base.convolution, rules=(rule, base.convolution.rules[-1])),
        ),
        arch=arch_name,
    )


def _prepare_amd_convolution(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[AmdConvolutionShape, amd_tuning.AmdConvolutionConfig]:
    prod = amd_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported AMD target {target}")

    @cache
    def make_be(cfg: amd_tuning.AmdConvolutionConfig) -> amd_backend.AmdBackend:
        return amd_backend.make_backend(
            replace(
                prod,
                convolution=replace(
                    prod.convolution,
                    rules=(
                        amd_tuning.AmdConvolutionRule(
                            require_aligned_n=(cfg.block_n == 256), cfg=cfg
                        ),
                        prod.convolution.rules[-1],
                    ),
                ),
            )
        )

    def resolve_plan(
        cfg: amd_tuning.AmdConvolutionConfig, fix: PreparedConv3dFixture
    ) -> ConvolutionExecutionPlan:
        rows = fix.frames * fix.height * fix.width
        return make_be(cfg).select_execution_plan(
            target,
            Conv3dPlanInputs(
                channels=fix.channels,
                outputs=fix.outputs,
                input_rows=rows,
                output_rows=rows,
                output_height=fix.height,
                weight_aligned=True,
                group_norm=False,
            ),
            convolution_plan=ConvolutionPlan(
                block_m=cfg.block_m,
                block_n=cfg.block_n,
                block_k=cfg.block_k,
                num_warps=cfg.num_warps,
                num_stages=cfg.num_stages,
            ),
        )

    @cache
    def _spill_fixture(
        channels: int,
        outputs: int,
        frames: int,
        height: int,
        width: int,
        with_bias_and_residual: bool,
    ) -> PreparedConv3dFixture:
        return make_prepared_conv3d_fixture(
            dev,
            channels=channels,
            outputs=outputs,
            frames=frames,
            height=height,
            width=width,
            with_bias_and_residual=with_bias_and_residual,
            seed=720 + channels + outputs + frames + int(with_bias_and_residual),
        )

    def _run_fixture(
        fix: PreparedConv3dFixture, cfg: amd_tuning.AmdConvolutionConfig
    ) -> torch.Tensor:
        return dispatch.conv3d_prepared(
            fix.input_qdata,
            fix.operands,
            execution_plan=resolve_plan(cfg, fix),
        )

    def spills(_shape: AmdConvolutionShape, cfg: amd_tuning.AmdConvolutionConfig) -> int:
        # Non-power-of-two spatial dims with volume % 4 == 0 prevent constexpr division
        # folding while keeping FP16 NCTHW channel strides 8-byte aligned on RDNA4.
        probe_specs = [(64, max(128, cfg.block_n), 3, 17, 20)]
        if prod.convolution.use_int8_accumulator_seed:
            probe_specs.append((256, max(256, cfg.block_n), 7, 29, 44))
        probes: list[Callable[[], object]] = []
        for channels, outputs, frames, height, width in probe_specs:
            for with_epilogue in (False, True):
                fix = _spill_fixture(channels, outputs, frames, height, width, with_epilogue)
                probes.append(lambda f=fix, c=cfg: _run_fixture(f, c))
        return triton_spills(kernels.conv3d_kernel, probes, include_amd_sgpr=True)

    def runners(
        shape: AmdConvolutionShape,
    ) -> list[Callable[[amd_tuning.AmdConvolutionConfig], torch.Tensor]]:
        rows, out_tier = shape
        frames, height, width = spatial_dims_for_rows(rows)
        out: list[Callable[[amd_tuning.AmdConvolutionConfig], torch.Tensor]] = []
        for idx, (outputs, channels) in enumerate(_amd_convolution_workloads(out_tier)):
            fix = make_prepared_conv3d_fixture(
                dev,
                channels=channels,
                outputs=outputs,
                frames=frames,
                height=height,
                width=width,
                with_bias_and_residual=(idx == 1),
                seed=220 + rows + outputs + channels + idx,
            )

            def _make_runner(
                f: PreparedConv3dFixture = fix,
            ) -> Callable[[amd_tuning.AmdConvolutionConfig], torch.Tensor]:
                return lambda cfg: _run_fixture(f, cfg)

            out.append(_make_runner())
        return out

    return StageHarness(runners=runners, spills=spills)


PREPARATION = register_stage(
    StageDefinition[AmdPreparationShape, amd_tuning.AmdPreparationConfig](
        stage_id="convrot_int8_conv3d.preparation",
        backends=("hip",),
        description=(
            "Tune AMD RDNA4 ConvRot INT8 Conv3D preparation.rules across channel widths "
            "with AMDGPU VGPR/SGPR spill verification."
        ),
        tuning=amd_tuning,
        rules_field="preparation",
        shapes=_AMD_PREPARATION_SHAPES,
        space=(
            CandidateFamily(
                amd_tuning.AmdPreparationConfig,
                axes={
                    "block_m": (1, 2, 4, 8, 16, 32),
                    "num_warps": (2, 4, 8),
                },
            ),
        ),
        spill_key=lambda s, c: (_amd_preparation_probe_channels(s), c),
        prod_cfg=_match_amd_preparation_prod,
        build_rules=build_amd_preparation_rules,
        validate_candidate=_validate_amd_preparation_cand,
        prepare=_prepare_amd_preparation,
    )
)

CONVOLUTION = register_stage(
    StageDefinition[AmdConvolutionShape, amd_tuning.AmdConvolutionConfig](
        stage_id="convrot_int8_conv3d.convolution",
        backends=("hip",),
        description=(
            "Tune AMD RDNA4 ConvRot INT8 Conv3D convolution.rules across (rows, outputs) regimes "
            "with AMDGPU VGPR/SGPR spill and accumulator-seed verification."
        ),
        tuning=amd_tuning,
        rules_field="convolution",
        shapes=_AMD_CONVOLUTION_SHAPES,
        space=(
            CandidateFamily(
                amd_tuning.AmdConvolutionConfig,
                axes={
                    "block_m": (32, 64, 128),
                    "block_n": (64, 128, 256),
                    "block_k": (32, 64, 128),
                    "num_warps": (4, 8),
                    "num_stages": Refine((2, 3), coarse=2),
                },
                where=(
                    Guard(
                        "accumulator VGPRs/lane <= 128 (RDNA4 wave32 256-VGPR file)",
                        lambda _t, _s, c: (c.block_m * c.block_n) // (32 * c.num_warps) <= 128,
                    ),
                    Guard(
                        "narrow outputs<=64 use block_n=64",
                        lambda _t, s, c: s[1] != 64 or c.block_n == 64,
                    ),
                    Guard(
                        "short rows<128 use block_m<=64",
                        lambda _t, s, c: s[0] >= 128 or c.block_m <= 64,
                    ),
                    Guard(
                        "block_n=256 requires outputs>=256",
                        lambda _t, s, c: c.block_n < 256 or s[1] is None or s[1] >= 256,
                    ),
                    Guard(
                        "block_m=128 requires >= 64 full-grid output tiles",
                        lambda _t, s, c: (
                            c.block_m < 128
                            or tile_count(
                                s[0], 1024 if s[1] is None else s[1], c.block_m, c.block_n
                            )
                            >= 64
                        ),
                    ),
                ),
            ),
        ),
        spill_key=lambda _s, c: c,
        prod_cfg=_match_amd_convolution_prod,
        build_rules=build_amd_convolution_rules,
        validate_candidate=_validate_amd_convolution_cand,
        prepare=_prepare_amd_convolution,
    )
)

__all__ = [
    "CONVOLUTION",
    "PREPARATION",
    "build_amd_convolution_rules",
    "build_amd_preparation_rules",
]
