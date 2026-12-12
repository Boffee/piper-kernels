"""NVIDIA SM8x/SM12x Model C autotuning stages for ConvRot INT8 Conv3D."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import cache

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops._conv3d.convrot.int8 import dispatch, kernels
from piper_kernels.ops._conv3d.convrot.int8._nvidia import backend as nv_backend
from piper_kernels.ops._conv3d.convrot.int8._nvidia import tuning as nv_tuning
from piper_kernels.ops._conv3d.convrot.int8.contracts import (
    Conv3dPlanInputs,
    ConvolutionExecutionPlan,
    ConvolutionPlan,
    PreparationPlan,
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

# (channels_tier, max_rows_tier, group_norm):
# - channels_tier=None probes the 4096-channel catch-all tier
# - max_rows_tier=None probes the large-volume regime for that channel tier
type NvidiaPreparationShape = tuple[int | None, int | None, bool]
type NvidiaConvolutionShape = tuple[int, int | None]
type _PreparationRun = tuple[int | None, nv_tuning.NvidiaPreparationConfig]
type _PreparationEntry = tuple[int | None, bool | None, nv_tuning.NvidiaPreparationConfig]

_NVIDIA_PREPARATION_SHAPES: tuple[NvidiaPreparationShape, ...] = (
    (128, None, False),
    (128, None, True),
    (256, 81920, False),
    (256, 81920, True),
    (256, None, False),
    (256, None, True),
    (512, 4096, False),
    (512, 4096, True),
    (512, None, False),
    (512, None, True),
    (1024, None, False),
    (1024, None, True),
    (2048, None, False),
    (2048, None, True),
    (None, None, False),
    (None, None, True),
)

_NVIDIA_CONVOLUTION_ROW_TIERS: tuple[int, ...] = (96, 1280, 5040, 20160, 40800, 80640)
_NVIDIA_CONVOLUTION_OUT_TIERS: tuple[int | None, ...] = (64, 256, 512, None)
_NVIDIA_CONVOLUTION_SHAPES: tuple[NvidiaConvolutionShape, ...] = tuple(
    (rows, out_tier)
    for out_tier in _NVIDIA_CONVOLUTION_OUT_TIERS
    for rows in _NVIDIA_CONVOLUTION_ROW_TIERS
)

_NVIDIA_PREPARATION_DEFAULT_ROWS: dict[int, int] = {
    64: 40800,
    128: 40800,
    256: 293760,
    512: 20160,
    1024: 5120,
    2048: 2048,
}


def _nvidia_preparation_probe_dims(shape: NvidiaPreparationShape) -> tuple[int, int]:
    channels_tier, max_rows, _ = shape
    channels = 4096 if channels_tier is None else channels_tier
    rows = (
        max_rows if max_rows is not None else _NVIDIA_PREPARATION_DEFAULT_ROWS.get(channels, 1024)
    )
    return channels, rows


def _nvidia_preparation_workloads(shape: NvidiaPreparationShape) -> tuple[tuple[int, int], ...]:
    channels_tier, max_rows, _ = shape
    if channels_tier == 128:
        return ((64, 40800), (128, 40800))
    if channels_tier == 256 and max_rows == 81920:
        return ((256, 40800), (256, 80640))
    return (_nvidia_preparation_probe_dims(shape),)


def _match_nvidia_preparation_prod(
    arch: nv_tuning.NvidiaArchTuning, shape: NvidiaPreparationShape
) -> nv_tuning.NvidiaPreparationConfig:
    channels, rows = _nvidia_preparation_probe_dims(shape)
    return nv_tuning.match_preparation_config(
        arch, channels=channels, rows=rows, group_norm=shape[2]
    )


def _collapse_row_runs[CfgT](
    entries: list[tuple[int | None, CfgT]],
) -> list[tuple[int | None, CfgT]]:
    ordered = sorted(entries, key=lambda item: (1 if item[0] is None else 0, item[0] or 0))
    runs: list[tuple[int | None, CfgT]] = []
    for bound, cfg in ordered:
        if runs and runs[-1][1] == cfg:
            runs[-1] = (bound, cfg)
        else:
            runs.append((bound, cfg))
    return [(None if idx == len(runs) - 1 else bound, cfg) for idx, (bound, cfg) in enumerate(runs)]


def build_nvidia_preparation_rules(
    report: StageReport[NvidiaPreparationShape, nv_tuning.NvidiaPreparationConfig],
) -> tuple[nv_tuning.NvidiaPreparationRule, ...]:
    """Compress ``(channels_tier, max_rows, group_norm)`` winners into minimal rules."""
    by_ch_gn: dict[int | None, dict[bool, list[_PreparationRun]]] = {}
    for res in report.results:
        ch_tier, max_rows, group_norm = res.shape
        by_ch_gn.setdefault(ch_tier, {}).setdefault(group_norm, []).append((max_rows, res.winner))

    per_channel: dict[int | None, list[_PreparationEntry]] = {}
    for ch_tier, gn_map in by_ch_gn.items():
        collapsed = {gn: _collapse_row_runs(entries) for gn, entries in gn_map.items()}
        if True in collapsed and False in collapsed and collapsed[True] == collapsed[False]:
            per_channel[ch_tier] = [(mr, None, cfg) for mr, cfg in collapsed[False]]
        elif True in collapsed and False in collapsed:
            per_channel[ch_tier] = [
                *[(mr, True, cfg) for mr, cfg in collapsed[True]],
                *[(mr, None, cfg) for mr, cfg in collapsed[False]],
            ]
        else:
            only_runs = next(iter(collapsed.values()))
            per_channel[ch_tier] = [(mr, None, cfg) for mr, cfg in only_runs]

    ordered_tiers = sorted(per_channel, key=lambda t: (1 if t is None else 0, t or 0))
    kept_tiers: list[int | None] = []
    for idx, tier in enumerate(ordered_tiers):
        if (
            tier is not None
            and idx + 1 < len(ordered_tiers)
            and per_channel[tier] == per_channel[ordered_tiers[idx + 1]]
        ):
            continue
        kept_tiers.append(tier)

    rules: list[nv_tuning.NvidiaPreparationRule] = []
    for tier in kept_tiers:
        for max_rows, gn_flag, cfg in per_channel[tier]:
            rules.append(
                nv_tuning.NvidiaPreparationRule(
                    max_channels=tier,
                    max_rows=max_rows,
                    group_norm=gn_flag,
                    cfg=cfg,
                )
            )
    if not rules:
        raise ValueError("build_nvidia_preparation_rules received empty results")
    rules[-1] = nv_tuning.NvidiaPreparationRule(cfg=rules[-1].cfg)
    return tuple(rules)


def _validate_nvidia_preparation_cand(
    target: AcceleratorTarget,
    shape: NvidiaPreparationShape,
    cfg: nv_tuning.NvidiaPreparationConfig,
) -> None:
    base = nv_tuning.resolve_arch_tuning(target)
    if base is None:
        raise ValueError(f"Unsupported NVIDIA target {target}")
    arch_name = resolve_tuning_arch(nv_tuning, target)
    ch_tier, max_rows, group_norm = shape
    rule = nv_tuning.NvidiaPreparationRule(
        max_channels=ch_tier, max_rows=max_rows, group_norm=group_norm, cfg=cfg
    )
    nv_tuning.validate_tuning(
        replace(
            base,
            preparation=replace(base.preparation, rules=(rule, base.preparation.rules[-1])),
        ),
        arch=arch_name,
    )


def _prepare_nvidia_preparation(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[NvidiaPreparationShape, nv_tuning.NvidiaPreparationConfig]:
    prod = nv_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported NVIDIA target {target}")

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
            seed=600 + channels + int(group_norm),
        )

    def _run_fixture(
        fix: PreparationFixture, cfg: nv_tuning.NvidiaPreparationConfig
    ) -> torch.Tensor:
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
                accelerator_backend="cuda",
            )
        return dispatch.prepare_input(
            fix.activation,
            fix.group_size,
            fix.input_scale,
            plan=plan,
            accelerator_backend="cuda",
        )

    def spills(shape: NvidiaPreparationShape, cfg: nv_tuning.NvidiaPreparationConfig) -> int:
        channels, _ = _nvidia_preparation_probe_dims(shape)
        fix = _spill_fixture(channels, shape[2])
        return triton_spills(
            kernels.prepare_channelwise_kernel,
            lambda f=fix, c=cfg: _run_fixture(f, c),
        )

    def runners(
        shape: NvidiaPreparationShape,
    ) -> list[Callable[[nv_tuning.NvidiaPreparationConfig], torch.Tensor]]:
        out: list[Callable[[nv_tuning.NvidiaPreparationConfig], torch.Tensor]] = []
        for idx, (channels, rows) in enumerate(_nvidia_preparation_workloads(shape)):
            frames, height, width = spatial_dims_for_rows(rows)
            fix = make_preparation_fixture(
                dev,
                channels=channels,
                frames=frames,
                height=height,
                width=width,
                group_norm=shape[2],
                seed=100 + channels + rows + idx,
            )

            def _make_runner(
                f: PreparationFixture = fix,
            ) -> Callable[[nv_tuning.NvidiaPreparationConfig], torch.Tensor]:
                return lambda cfg: _run_fixture(f, cfg)

            out.append(_make_runner())
        return out

    return StageHarness(
        runners=runners,
        spills=spills,
        check=default_int8_parity,
    )


def _nvidia_convolution_workloads(out_tier: int | None) -> tuple[tuple[int, int], ...]:
    """Return representative ``(outputs, channels)`` pairs for one output-width tier."""
    if out_tier is None:
        return ((1024, 512),)
    if out_tier == 512:
        return ((512, 256), (512, 512))
    if out_tier == 256:
        return ((256, 128), (256, 256))
    return ((64, 64), (64, 128))


def _match_nvidia_convolution_prod(
    arch: nv_tuning.NvidiaArchTuning, shape: NvidiaConvolutionShape
) -> nv_tuning.NvidiaConvolutionConfig:
    rows, out_tier = shape
    outputs = 1024 if out_tier is None else out_tier
    return nv_tuning.match_convolution_config(arch, rows=rows, outputs=outputs)


def _smooth_nvidia_convolution_tier(
    entries: list[tuple[int, nv_tuning.NvidiaConvolutionConfig]],
) -> list[tuple[int, nv_tuning.NvidiaConvolutionConfig]]:
    """Enforce monotonic ``block_m`` (<=3 tiles) and remove 1-point tie flip-flops."""
    if len(entries) <= 1:
        return entries
    rows = [r for r, _ in entries]
    cfgs = [c for _, c in entries]
    for i in range(1, len(cfgs)):
        if cfgs[i].block_m < cfgs[i - 1].block_m:
            cfgs[i] = cfgs[i - 1]
    for i in range(1, len(cfgs) - 1):
        if cfgs[i - 1] == cfgs[i + 1] and cfgs[i] != cfgs[i - 1]:
            cfgs[i] = cfgs[i - 1]
    while len({c.block_m for c in cfgs}) > 3:
        distinct = sorted({c.block_m for c in cfgs})
        interior = distinct[1:-1]
        drop_bm = min(interior, key=lambda bm: sum(1 for c in cfgs if c.block_m == bm))
        for i, c in enumerate(cfgs):
            if c.block_m == drop_bm:
                cfgs[i] = cfgs[i - 1] if i > 0 else cfgs[i + 1]
    return list(zip(rows, cfgs, strict=True))


def build_nvidia_convolution_rules(
    report: StageReport[NvidiaConvolutionShape, nv_tuning.NvidiaConvolutionConfig],
) -> tuple[nv_tuning.NvidiaConvolutionRule, ...]:
    """Compress 2-D ``(rows, outputs_tier)`` winners into minimal first-match rules."""
    raw_by_tier: dict[int | None, list[tuple[int, nv_tuning.NvidiaConvolutionConfig]]] = {}
    for res in report.results:
        rows, out_tier = res.shape
        raw_by_tier.setdefault(out_tier, []).append((rows, res.winner))

    by_tier: dict[int | None, list[tuple[int | None, nv_tuning.NvidiaConvolutionConfig]]] = {}
    for out_tier, entries in raw_by_tier.items():
        smoothed = _smooth_nvidia_convolution_tier(sorted(entries, key=lambda item: item[0]))
        runs: list[tuple[int, nv_tuning.NvidiaConvolutionConfig]] = []
        for bound, cfg in smoothed:
            effective_bound = 127 if bound < 128 else bound
            if runs and runs[-1][1] == cfg:
                runs[-1] = (effective_bound, cfg)
            else:
                runs.append((effective_bound, cfg))
        by_tier[out_tier] = [
            (None if idx == len(runs) - 1 else bound, cfg) for idx, (bound, cfg) in enumerate(runs)
        ]

    ordered_tiers = sorted(by_tier, key=lambda t: (1 if t is None else 0, t or 0))
    kept_tiers: list[int | None] = []
    for idx, tier in enumerate(ordered_tiers):
        if (
            tier is not None
            and idx + 1 < len(ordered_tiers)
            and by_tier[tier] == by_tier[ordered_tiers[idx + 1]]
        ):
            continue
        kept_tiers.append(tier)

    rules: list[nv_tuning.NvidiaConvolutionRule] = []
    for tier in kept_tiers:
        for max_rows, cfg in by_tier[tier]:
            rules.append(
                nv_tuning.NvidiaConvolutionRule(
                    max_rows=max_rows,
                    max_outputs=tier,
                    cfg=cfg,
                )
            )
    if not rules:
        raise ValueError("build_nvidia_convolution_rules received empty results")
    rules[-1] = nv_tuning.NvidiaConvolutionRule(cfg=rules[-1].cfg)
    return tuple(rules)


def _validate_nvidia_convolution_cand(
    target: AcceleratorTarget,
    shape: NvidiaConvolutionShape,
    cfg: nv_tuning.NvidiaConvolutionConfig,
) -> None:
    base = nv_tuning.resolve_arch_tuning(target)
    if base is None:
        raise ValueError(f"Unsupported NVIDIA target {target}")
    arch_name = resolve_tuning_arch(nv_tuning, target)
    rows, out_tier = shape
    rule = nv_tuning.NvidiaConvolutionRule(max_rows=rows, max_outputs=out_tier, cfg=cfg)
    nv_tuning.validate_tuning(
        replace(
            base,
            convolution=replace(base.convolution, rules=(rule, base.convolution.rules[-1])),
        ),
        arch=arch_name,
    )


def _prepare_nvidia_convolution(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[NvidiaConvolutionShape, nv_tuning.NvidiaConvolutionConfig]:
    prod = nv_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported NVIDIA target {target}")

    @cache
    def make_be(cfg: nv_tuning.NvidiaConvolutionConfig) -> nv_backend.NvidiaBackend:
        return nv_backend.make_backend(
            replace(
                prod,
                convolution=replace(
                    prod.convolution, rules=(nv_tuning.NvidiaConvolutionRule(cfg=cfg),)
                ),
            )
        )

    def resolve_plan(
        cfg: nv_tuning.NvidiaConvolutionConfig, fix: PreparedConv3dFixture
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
                weight_aligned=fix.operands.weight_qdata.data_ptr() % 16 == 0,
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
            seed=700 + channels + outputs + height + int(with_bias_and_residual),
        )

    def _run_fixture(
        fix: PreparedConv3dFixture, cfg: nv_tuning.NvidiaConvolutionConfig
    ) -> torch.Tensor:
        return dispatch.conv3d_prepared(
            fix.input_qdata,
            fix.operands,
            execution_plan=resolve_plan(cfg, fix),
        )

    def spills(_shape: NvidiaConvolutionShape, cfg: nv_tuning.NvidiaConvolutionConfig) -> int:
        out_width = max(256, cfg.block_n)
        # Non-power-of-two spatial dims prevent constexpr division strength reduction.
        probe_specs = [(512, out_width, 3, 17, 19)]
        if prod.convolution.descriptor_channels:
            probe_specs.append((256, out_width, 1, 257, 19))
        probes: list[Callable[[], object]] = []
        for channels, outputs, frames, height, width in probe_specs:
            for with_epilogue in (False, True):
                fix = _spill_fixture(channels, outputs, frames, height, width, with_epilogue)
                probes.append(lambda f=fix, c=cfg: _run_fixture(f, c))
        return triton_spills(kernels.conv3d_kernel, probes)

    def runners(
        shape: NvidiaConvolutionShape,
    ) -> list[Callable[[nv_tuning.NvidiaConvolutionConfig], torch.Tensor]]:
        rows, out_tier = shape
        frames, height, width = spatial_dims_for_rows(rows)
        out: list[Callable[[nv_tuning.NvidiaConvolutionConfig], torch.Tensor]] = []
        for idx, (outputs, channels) in enumerate(_nvidia_convolution_workloads(out_tier)):
            fix = make_prepared_conv3d_fixture(
                dev,
                channels=channels,
                outputs=outputs,
                frames=frames,
                height=height,
                width=width,
                with_bias_and_residual=False,
                seed=200 + rows + outputs + channels + idx,
            )

            def _make_runner(
                f: PreparedConv3dFixture = fix,
            ) -> Callable[[nv_tuning.NvidiaConvolutionConfig], torch.Tensor]:
                return lambda cfg: _run_fixture(f, cfg)

            out.append(_make_runner())
        return out

    return StageHarness(runners=runners, spills=spills)


PREPARATION = register_stage(
    StageDefinition[NvidiaPreparationShape, nv_tuning.NvidiaPreparationConfig](
        stage_id="convrot_int8_conv3d.preparation",
        backends=("cuda",),
        description=(
            "Tune NVIDIA ConvRot INT8 Conv3D preparation.rules across channel widths, "
            "volume regimes, and fused GroupNorm+SiLU with zero-spill verification."
        ),
        tuning=nv_tuning,
        rules_field="preparation",
        shapes=_NVIDIA_PREPARATION_SHAPES,
        space=(
            CandidateFamily(
                nv_tuning.NvidiaPreparationConfig,
                axes={
                    "block_m": (2, 4, 8, 16, 32, 64),
                    "num_warps": (4, 8),
                },
            ),
        ),
        spill_key=lambda s, c: (_nvidia_preparation_probe_dims(s)[0], s[2], c),
        prod_cfg=_match_nvidia_preparation_prod,
        build_rules=build_nvidia_preparation_rules,
        validate_candidate=_validate_nvidia_preparation_cand,
        prepare=_prepare_nvidia_preparation,
    )
)

CONVOLUTION = register_stage(
    StageDefinition[NvidiaConvolutionShape, nv_tuning.NvidiaConvolutionConfig](
        stage_id="convrot_int8_conv3d.convolution",
        backends=("cuda",),
        description=(
            "Tune NVIDIA ConvRot INT8 Conv3D convolution.rules across (rows, outputs) regimes "
            "with TMA-descriptor and pointer-load spill verification."
        ),
        tuning=nv_tuning,
        rules_field="convolution",
        shapes=_NVIDIA_CONVOLUTION_SHAPES,
        space=(
            CandidateFamily(
                nv_tuning.NvidiaConvolutionConfig,
                axes={
                    "block_m": (32, 64, 128),
                    "block_n": (32, 64, 128),
                    "block_k": (32, 64, 128),
                    "num_warps": (2, 4, 8),
                    "num_stages": Refine((2, 3, 4), coarse=3),
                },
                where=(
                    Guard(
                        "narrow outputs<=64 use block_n<=64",
                        lambda _t, s, c: s[1] != 64 or c.block_n <= 64,
                    ),
                    Guard(
                        "short rows<128 use block_m<=64",
                        lambda _t, s, c: s[0] >= 128 or c.block_m <= 64,
                    ),
                    Guard(
                        "32x32 tiles use <=4 warps; >=128x128 tiles use >=4 warps",
                        lambda _t, _s, c: (
                            (c.block_m * c.block_n > 1024 or c.num_warps <= 4)
                            and (c.block_m * c.block_n < 16384 or c.num_warps >= 4)
                        ),
                    ),
                ),
            ),
        ),
        spill_key=lambda _s, c: c,
        prod_cfg=_match_nvidia_convolution_prod,
        build_rules=build_nvidia_convolution_rules,
        validate_candidate=_validate_nvidia_convolution_cand,
        prepare=_prepare_nvidia_convolution,
    )
)

__all__ = [
    "CONVOLUTION",
    "PREPARATION",
    "build_nvidia_convolution_rules",
    "build_nvidia_preparation_rules",
]
