"""AMD gfx1200/gfx1201 Model C autotuning stage definitions for ConvRot INT8 W8A8 linear."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, replace
from functools import cache

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops._linear.convrot.int8 import kernels as shared_kernels
from piper_kernels.ops._linear.convrot.int8._amd import backend as amd_backend
from piper_kernels.ops._linear.convrot.int8._amd import tuning as amd_tuning

from ..engine import (
    CandidateFamily,
    Guard,
    Refine,
    StageDefinition,
    StageHarness,
    StageReport,
    compress_rules,
    register_stage,
)
from ._harness import KernelProbeGroup, build_gemm_harness, build_multi_gemm_harness

# (rows, wide_k_8192) sweep grid matching AmdGemmRule axes:
# - rows <= 64 short batches (including M=1..16 Split-K decode)
# - rows > 64 medium/steady-state prefill batches at standard K up to 4096
# - (4096, True) tests 8192-multiple K with >= 64 output tiles
_AMD_GEMM_SHAPES: tuple[tuple[int, bool], ...] = (
    (16, False),
    (32, False),
    (64, False),
    (128, False),
    (256, False),
    (1024, False),
    (4096, False),
    (4096, True),
)


def _amd_gemm_workloads(rows: int, wide_k_8192: bool) -> tuple[tuple[int, int, int], ...]:
    if wide_k_8192:
        return ((rows, 2048, 8192), (rows, 4096, 8192), (rows, 6144, 16384))
    if rows <= 16:
        return (
            (1, 4096, 4096),
            (1, 2048, 8192),
            (4, 4096, 4096),
            (16, 1024, 4096),
            (16, 4096, 4096),
            (16, 14336, 5376),
        )
    if rows <= 64:
        return (
            (rows, 1024, 4096),
            (rows, 4096, 4096),
            (rows, 14336, 5376),
            (rows, 4096, 14336),
        )
    return ((rows, 4096, 4096), (rows, 14336, 5376), (rows, 4096, 14336))


def _matches_short_batch_row_tile(
    target: AcceleratorTarget,
    shape: tuple[int, bool],
    cfg: amd_tuning.AmdGemmConfig,
) -> bool:
    rows, _ = shape
    if rows > 64:
        return True
    arch = amd_tuning.resolve_arch_tuning(target)
    if arch is None or not arch.gemm.enable_128m_fast_path:
        return True
    return cfg.block_m == rows


def _match_amd_gemm_prod(
    arch: amd_tuning.AmdArchTuning, shape: tuple[int, bool]
) -> amd_tuning.AmdGemmConfig:
    rows, wide_k_8192 = shape
    in_features = 8192 if wide_k_8192 else 5376
    out_features = 4096 if wide_k_8192 else 14336
    return amd_tuning.match_gemm_config(
        arch, in_features=in_features, rows=rows, out_features=out_features
    )


def build_amd_gemm_rules(
    report: StageReport[tuple[int, bool], amd_tuning.AmdGemmConfig],
) -> tuple[amd_tuning.AmdGemmRule, ...]:
    """Compress winning AMD RDNA4 GEMM configs into minimal ``AmdGemmRule`` rows."""
    std_results = [r for r in report.results if not r.shape[1]]
    wide_k_results = [r for r in report.results if r.shape[1]]
    compressed = compress_rules(std_results, exact_key=lambda _s: 0, range_key=lambda s: s[0])
    rules: list[amd_tuning.AmdGemmRule] = []
    for _, max_rows, cfg in compressed:
        if max_rows is not None:
            rules.append(amd_tuning.AmdGemmRule(max_rows=max_rows, cfg=cfg))
    catchall_cfg = compressed[-1][2] if compressed else report.results[-1].winner
    if wide_k_results:
        wide_k_cfg = wide_k_results[-1].winner
        if wide_k_cfg != catchall_cfg:
            rules.append(amd_tuning.AmdGemmRule(wide_k_8192=True, cfg=wide_k_cfg))
    rules.append(amd_tuning.AmdGemmRule(cfg=catchall_cfg))
    return tuple(rules)


def _prepare_amd_gemm(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[tuple[int, bool], amd_tuning.AmdGemmConfig]:
    prod = amd_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported AMD target {target}")

    @cache
    def make_be(cfg: amd_tuning.AmdGemmConfig) -> amd_backend.AmdBackend:
        return amd_backend.make_backend(
            replace(prod, gemm=replace(prod.gemm, rules=(amd_tuning.AmdGemmRule(cfg=cfg),)))
        )

    def spill_groups(
        cfg: amd_tuning.AmdGemmConfig,
    ) -> tuple[Sequence[KernelProbeGroup], bool]:
        # Probe both short K (seed=0) and long K=4096 with >=64 tiles (accumulator_seed=0x155555 on
        # gfx1201), plus ragged N/K and biased/unbiased variants.
        probe_shapes = [(max(64, cfg.block_m), 512, 256), (max(64, cfg.block_m) + 1, 513, 272)]
        if prod.gemm.use_int8_accumulator_seed:
            probe_shapes.append((max(128, cfg.block_m) * 4, max(256, cfg.block_n) * 16, 4096))
        return ((shared_kernels.int8_gemm_kernel, probe_shapes),), True

    return build_gemm_harness(
        dev,
        target,
        make_backend_for_cfg=make_be,
        spill_probe_groups=spill_groups,
        workloads_for_shape=lambda s: _amd_gemm_workloads(s[0], s[1]),
        runner_seed_base=200,
        spill_seed_base=720,
    )


GEMM = register_stage(
    StageDefinition[tuple[int, bool], amd_tuning.AmdGemmConfig](
        stage_id="convrot_int8_linear.gemm",
        backends=("hip",),
        description=(
            "Tune AMD RDNA4 ConvRot INT8 gemm.rules across short/large batches and 8K-wide K "
            "with AMDGPU spill verification."
        ),
        tuning=amd_tuning,
        rules_field="gemm",
        shapes=_AMD_GEMM_SHAPES,
        space=(
            CandidateFamily(
                amd_tuning.AmdGemmConfig,
                axes={
                    "block_m": (16, 32, 64, 128),
                    "block_n": (32, 64, 128, 256),
                    "block_k": (32, 64, 128, 256),
                    "num_warps": (4, 8),
                    "num_stages": Refine((1, 2, 3), coarse=2),
                    "group_m": (0, 8),
                },
                where=(
                    Guard(
                        "fast-path short batches (rows <= 64) match exact row-tier block_m",
                        _matches_short_batch_row_tile,
                    ),
                ),
            ),
        ),
        spill_key=lambda _s, c: (
            c.block_m,
            c.block_n,
            c.block_k,
            c.num_warps,
            c.num_stages,
            c.group_m > 0,
        ),
        prod_cfg=_match_amd_gemm_prod,
        build_rules=build_amd_gemm_rules,
        candidate_rule=lambda s, c: (
            amd_tuning.AmdGemmRule(wide_k_8192=True, cfg=c)
            if s[1]
            else amd_tuning.AmdGemmRule(max_rows=s[0], cfg=c)
        ),
        prepare=_prepare_amd_gemm,
        coarse_anchor_only=False,
    )
)


# ---------------------------------------------------------------------------
# AMD RDNA4 Multi-Projection Small-Batch GEMM (writable -> multi_gemm)
# ---------------------------------------------------------------------------


def _prepare_amd_multi_gemm(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[str, amd_tuning.AmdMultiGemmTuning]:
    prod = amd_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported AMD target {target}")

    @cache
    def make_vendor(cfg: amd_tuning.AmdMultiGemmTuning) -> amd_backend.AmdBackend:
        return amd_backend.make_backend(replace(prod, multi_gemm=cfg))

    return build_multi_gemm_harness(dev, target, make_backend_for_cfg=make_vendor, seed_base=840)


MULTI_GEMM = register_stage(
    StageDefinition[str, amd_tuning.AmdMultiGemmTuning](
        stage_id="convrot_int8_linear.multi_gemm",
        backends=("hip",),
        description=(
            "Tune AMD RDNA4 2..4-projection INT8 small-batch multi_gemm tiles with spill checks."
        ),
        tuning=amd_tuning,
        patch_field="multi_gemm",
        shapes=("multi_gemm",),
        space=(
            CandidateFamily(
                amd_tuning.AmdMultiGemmTuning,
                axes={
                    "block_m": (16, 32),
                    "block_n": (32, 64, 128),
                    "block_k": (64, 128, 256),
                    "num_warps": (4, 8),
                    "num_stages": (1, 2, 3),
                    "explicit_bias_fma": False,
                },
            ),
        ),
        spill_key=lambda _s, c: c,
        prod_cfg=lambda arch, _s: arch.multi_gemm,
        build_patch=lambda rep: asdict(rep.results[0].winner),
        candidate_patch=lambda _s, cfg: asdict(cfg),
        prepare=_prepare_amd_multi_gemm,
        coarse_anchor_only=False,
    )
)

__all__ = [
    "GEMM",
    "MULTI_GEMM",
    "build_amd_gemm_rules",
]
