"""NVIDIA SM8x/SM12x Model C autotuning stages for ConvRot INT8 Conv3D."""

from __future__ import annotations

from dataclasses import replace
from functools import cache

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops._conv3d.convrot.int8._nvidia import backend as nv_backend
from piper_kernels.ops._conv3d.convrot.int8._nvidia import tuning as nv_tuning
from piper_kernels.ops._conv3d.convrot.int8.contracts import PreparationPlan

from ..engine import (
    CandidateFamily,
    Guard,
    Refine,
    StageDefinition,
    StageHarness,
    StageReport,
    cap_tier_keys,
    collapse_interior_ties,
    collapse_runs,
    enforce_monotonic_key,
    prune_identical_tiers,
    register_stage,
)
from ._harness import build_convolution_harness, build_preparation_harness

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
        collapsed = {gn: collapse_runs(entries) for gn, entries in gn_map.items()}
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

    rules: list[nv_tuning.NvidiaPreparationRule] = []
    for tier in prune_identical_tiers(per_channel):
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


def _prepare_nvidia_preparation(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[NvidiaPreparationShape, nv_tuning.NvidiaPreparationConfig]:
    if nv_tuning.resolve_arch_tuning(target) is None:
        raise ValueError(f"Unsupported NVIDIA target {target}")
    return build_preparation_harness(
        dev,
        target,
        to_plan=lambda c: PreparationPlan(block_m=c.block_m, num_warps=c.num_warps),
        spill_specs=lambda s: ((_nvidia_preparation_probe_dims(s)[0], s[2]),),
        workload_specs=lambda s: [
            (ch, rows, s[2]) for ch, rows in _nvidia_preparation_workloads(s)
        ],
        seed_base=100,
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
    cfgs = enforce_monotonic_key([c for _, c in entries], key=lambda c: c.block_m)
    cfgs = collapse_interior_ties(cfgs)
    cfgs = cap_tier_keys(
        rows,
        cfgs,
        key=lambda c: c.block_m,
        limit=3,
        can_promote=lambda r, _cur, nxt: r >= nxt.block_m,
    )
    return list(zip(rows, cfgs, strict=True))


def build_nvidia_convolution_rules(
    report: StageReport[NvidiaConvolutionShape, nv_tuning.NvidiaConvolutionConfig],
) -> tuple[nv_tuning.NvidiaConvolutionRule, ...]:
    """Compress 2-D ``(rows, outputs_tier)`` winners into minimal first-match rules."""
    raw_by_tier: dict[int | None, list[tuple[int, nv_tuning.NvidiaConvolutionConfig]]] = {}
    for res in report.results:
        rows, out_tier = res.shape
        raw_by_tier.setdefault(out_tier, []).append((rows, res.winner))

    by_tier = {
        out_tier: collapse_runs(
            _smooth_nvidia_convolution_tier(sorted(entries, key=lambda item: item[0])),
            min_bound=127,
        )
        for out_tier, entries in raw_by_tier.items()
    }

    rules: list[nv_tuning.NvidiaConvolutionRule] = []
    for tier in prune_identical_tiers(by_tier):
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

    def spill_specs(
        cfg: nv_tuning.NvidiaConvolutionConfig,
    ) -> list[tuple[int, int, int, int, int]]:
        out_width = max(256, cfg.block_n)
        # Non-power-of-two spatial dims prevent constexpr division strength reduction.
        specs = [(512, out_width, 3, 17, 19)]
        if prod.convolution.descriptor_channels:
            specs.append((256, out_width, 1, 257, 19))
        return specs

    return build_convolution_harness(
        dev,
        target,
        make_backend_for_cfg=make_be,
        spill_probe_specs=spill_specs,
        workloads_for_tier=_nvidia_convolution_workloads,
        seed_base=200,
    )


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
        candidate_rule=lambda s, c: nv_tuning.NvidiaPreparationRule(
            max_channels=s[0], max_rows=s[1], group_norm=s[2], cfg=c
        ),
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
        candidate_rule=lambda s, c: nv_tuning.NvidiaConvolutionRule(
            max_rows=s[0], max_outputs=s[1], cfg=c
        ),
        prepare=_prepare_nvidia_convolution,
    )
)

__all__ = [
    "CONVOLUTION",
    "PREPARATION",
    "build_nvidia_convolution_rules",
    "build_nvidia_preparation_rules",
]
