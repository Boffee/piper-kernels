"""AMD RDNA4 Model C autotuning stages for ConvRot INT8 Conv3D."""

from __future__ import annotations

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops._conv3d.convrot.int8._amd import backend as amd_backend
from piper_kernels.ops._conv3d.convrot.int8._amd import tuning as amd_tuning
from piper_kernels.ops._conv3d.convrot.int8.contracts import tile_count

from ..engine import (
    CandidateFamily,
    Guard,
    Refine,
    StageDefinition,
    StageHarness,
    StageReport,
    collapse_runs,
    register_stage,
    resolve_prod_tuning,
)
from ._harness import (
    ConvolutionShape,
    build_convolution_harness,
    build_preparation_harness,
    compress_convolution_tiers,
    probe_outputs,
)

type AmdPreparationShape = int | None

_AMD_PREPARATION_SHAPES: tuple[AmdPreparationShape, ...] = (128, 256, 512, 1024, 2048, None)

_AMD_CONVOLUTION_ROW_TIERS: tuple[int, ...] = (96, 1280, 5040, 20160, 40800)
_AMD_CONVOLUTION_OUT_TIERS: tuple[int | None, ...] = (64, 128, 256, 512, None)
_AMD_CONVOLUTION_SHAPES: tuple[ConvolutionShape, ...] = tuple(
    (rows, out_tier)
    for out_tier in _AMD_CONVOLUTION_OUT_TIERS
    for rows in _AMD_CONVOLUTION_ROW_TIERS
)

_AMD_PREPARATION_WORKLOADS: dict[int, tuple[tuple[int, int], ...]] = {
    128: ((64, 40800), (128, 40800)),
    256: ((256, 40800), (256, 293760)),
    512: ((512, 20160),),
    1024: ((1024, 5120),),
    2048: ((2048, 2048),),
}

_AMD_CONVOLUTION_WORKLOADS: dict[int | None, tuple[tuple[int, int], ...]] = {
    None: ((1024, 512),),
    512: ((512, 256), (512, 512)),
    256: ((256, 256),),
    128: ((128, 128), (128, 256)),
    64: ((64, 64), (64, 128)),
}


def _amd_preparation_probe_channels(shape: AmdPreparationShape) -> int:
    return 4096 if shape is None else shape


def build_amd_preparation_rules(
    report: StageReport[AmdPreparationShape, amd_tuning.AmdPreparationConfig],
) -> tuple[amd_tuning.AmdPreparationRule, ...]:
    """Compress winning AMD preparation configs across channel tiers into minimal rules."""
    if not report.results:
        raise ValueError("build_amd_preparation_rules received empty results")
    runs = collapse_runs((res.shape, res.winner) for res in report.results)
    return tuple(amd_tuning.AmdPreparationRule(max_channels=ch, cfg=cfg) for ch, cfg in runs)


def _prepare_amd_preparation(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[AmdPreparationShape, amd_tuning.AmdPreparationConfig]:
    resolve_prod_tuning(amd_tuning.resolve_arch_tuning, target)

    def _workloads(shape: AmdPreparationShape) -> list[tuple[int, int, bool]]:
        channels = _amd_preparation_probe_channels(shape)
        pairs = _AMD_PREPARATION_WORKLOADS.get(max(128, channels), ((channels, 1024),))
        return [(ch, rows, gn) for ch, rows in pairs for gn in (False, True)]

    return build_preparation_harness(
        dev,
        target,
        spill_specs=lambda s: (
            (_amd_preparation_probe_channels(s), False),
            (_amd_preparation_probe_channels(s), True),
        ),
        workload_specs=_workloads,
        seed_base=120,
    )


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
    report: StageReport[ConvolutionShape, amd_tuning.AmdConvolutionConfig],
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


def build_amd_convolution_rules(
    report: StageReport[ConvolutionShape, amd_tuning.AmdConvolutionConfig],
) -> tuple[amd_tuning.AmdConvolutionRule, ...]:
    """Compress AMD RDNA4 Conv3D winners into minimal validated first-match rules."""
    raw_by_tier, by_tier, tiers = compress_convolution_tiers(report)
    rules: list[amd_tuning.AmdConvolutionRule] = []
    for tier in tiers:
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


def _prepare_amd_convolution(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[ConvolutionShape, amd_tuning.AmdConvolutionConfig]:
    prod = resolve_prod_tuning(amd_tuning.resolve_arch_tuning, target)

    def spill_specs(
        cfg: amd_tuning.AmdConvolutionConfig,
    ) -> list[tuple[int, int, int, int, int]]:
        # Non-power-of-two spatial dims with volume % 4 == 0 prevent constexpr division
        # folding while keeping FP16 NCTHW channel strides 8-byte aligned on RDNA4.
        specs = [(64, max(128, cfg.block_n), 3, 17, 20)]
        if prod.convolution.use_int8_accumulator_seed:
            specs.append((256, max(256, cfg.block_n), 7, 29, 44))
        return specs

    return build_convolution_harness(
        dev,
        target,
        backend=amd_backend.BACKEND,
        spill_probe_specs=spill_specs,
        workloads_for_tier=lambda tier: _AMD_CONVOLUTION_WORKLOADS.get(tier, ((64, 64), (64, 128))),
        epilogue_on_second_workload=True,
        seed_base=220,
    )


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
        prod_cfg=lambda arch, s: amd_tuning.match_preparation_config(
            arch, channels=_amd_preparation_probe_channels(s)
        ),
        build_rules=build_amd_preparation_rules,
        candidate_rule=lambda s, c: amd_tuning.AmdPreparationRule(max_channels=s, cfg=c),
        prepare=_prepare_amd_preparation,
    )
)

CONVOLUTION = register_stage(
    StageDefinition[ConvolutionShape, amd_tuning.AmdConvolutionConfig](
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
                            or tile_count(s[0], probe_outputs(s[1]), c.block_m, c.block_n) >= 64
                        ),
                    ),
                ),
            ),
        ),
        spill_key=lambda _s, c: c,
        prod_cfg=lambda arch, s: amd_tuning.match_convolution_config(
            arch, rows=s[0], outputs=probe_outputs(s[1])
        ),
        build_rules=build_amd_convolution_rules,
        candidate_rule=lambda s, c: _amd_convolution_rule(s[0], s[1], c),
        prepare=_prepare_amd_convolution,
        smooths_rules=True,
    )
)

__all__ = [
    "CONVOLUTION",
    "PREPARATION",
    "build_amd_convolution_rules",
    "build_amd_preparation_rules",
]
