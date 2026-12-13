"""AMD RDNA4 HIP Model C autotuning stages for Hyper-Connections."""

from __future__ import annotations

from dataclasses import asdict, replace
from functools import cache

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops._hyper_connections._amd import backend as amd_backend
from piper_kernels.ops._hyper_connections._amd import tuning as amd_tuning
from piper_kernels.ops._hyper_connections._amd.kernels import (
    hc_down_int8_m1_amd_kernel,
    hc_up_mix_int8_m1_amd_kernel,
)
from piper_kernels.ops._hyper_connections._tuning import (
    MhcProjConfig,
    MhcProjRule,
    match_mhc_proj_config,
)
from piper_kernels.ops._hyper_connections.kernels import (
    hc_down_int8_tc_kernel,
    hc_down_m1_kernel,
    hc_down_tc_kernel,
    hc_up_mix_int8_tc_kernel,
    hc_up_mix_m1_kernel,
    hc_up_mix_packed_tc_kernel,
)

from ..engine import (
    CandidateFamily,
    Refine,
    StageDefinition,
    StageHarness,
    register_stage,
)
from ._harness import (
    MHC_PROJ_SHAPES,
    MHC_PROJ_SPACE,
    HcPrepareWorkloadSpec,
    build_dense_stage_harness,
    build_int8_stage_harness,
    build_mhc_proj_harness,
    build_mhc_proj_rules,
)

_AMD_DENSE_M1_WORKLOADS: tuple[HcPrepareWorkloadSpec, ...] = (
    HcPrepareWorkloadSpec(rows=1, num_streams=4, hidden_dim=4096, rank=128, has_inject=False),
    HcPrepareWorkloadSpec(rows=1, num_streams=4, hidden_dim=2048, rank=256, has_inject=True),
    HcPrepareWorkloadSpec(rows=1, num_streams=4, hidden_dim=4096, rank=768, has_inject=False),
)

_AMD_DENSE_M1_SPILL_SPECS: tuple[HcPrepareWorkloadSpec, ...] = (
    HcPrepareWorkloadSpec(rows=1, num_streams=4, hidden_dim=2048, rank=256, has_inject=True),
    HcPrepareWorkloadSpec(rows=1, num_streams=4, hidden_dim=4096, rank=768, has_inject=False),
)

_AMD_DENSE_TC_WORKLOADS: tuple[HcPrepareWorkloadSpec, ...] = (
    HcPrepareWorkloadSpec(rows=4, num_streams=4, hidden_dim=2048, rank=32, has_inject=False),
    HcPrepareWorkloadSpec(rows=16, num_streams=4, hidden_dim=2048, rank=256, has_inject=True),
    HcPrepareWorkloadSpec(rows=16, num_streams=4, hidden_dim=2048, rank=512, has_inject=False),
    HcPrepareWorkloadSpec(rows=16, num_streams=4, hidden_dim=2048, rank=1024, has_inject=False),
    HcPrepareWorkloadSpec(rows=16, num_streams=4, hidden_dim=2048, rank=1536, has_inject=False),
    HcPrepareWorkloadSpec(rows=16, num_streams=4, hidden_dim=2048, rank=2048, has_inject=False),
    HcPrepareWorkloadSpec(rows=24, num_streams=4, hidden_dim=2048, rank=256, has_inject=True),
    HcPrepareWorkloadSpec(rows=48, num_streams=4, hidden_dim=2048, rank=256, has_inject=True),
)

_AMD_DENSE_TC_SPILL_SPECS: tuple[HcPrepareWorkloadSpec, ...] = (
    HcPrepareWorkloadSpec(rows=16, num_streams=4, hidden_dim=2048, rank=256, has_inject=True),
    HcPrepareWorkloadSpec(rows=24, num_streams=4, hidden_dim=2048, rank=256, has_inject=True),
)

_AMD_INT8_M1_WORKLOADS: tuple[HcPrepareWorkloadSpec, ...] = (
    HcPrepareWorkloadSpec(rows=1, num_streams=4, hidden_dim=2048, rank=256, has_inject=True),
    HcPrepareWorkloadSpec(rows=1, num_streams=4, hidden_dim=2048, rank=512, has_inject=True),
)

_AMD_INT8_TC_WORKLOADS: tuple[HcPrepareWorkloadSpec, ...] = (
    HcPrepareWorkloadSpec(rows=16, num_streams=4, hidden_dim=2048, rank=64, has_inject=False),
    HcPrepareWorkloadSpec(rows=16, num_streams=4, hidden_dim=2048, rank=256, has_inject=True),
    HcPrepareWorkloadSpec(rows=16, num_streams=4, hidden_dim=2048, rank=512, has_inject=False),
    HcPrepareWorkloadSpec(rows=32, num_streams=4, hidden_dim=4096, rank=64, has_inject=False),
    HcPrepareWorkloadSpec(rows=32, num_streams=4, hidden_dim=2048, rank=256, has_inject=True),
    HcPrepareWorkloadSpec(rows=64, num_streams=4, hidden_dim=2048, rank=384, has_inject=False),
    HcPrepareWorkloadSpec(rows=64, num_streams=4, hidden_dim=2048, rank=640, has_inject=False),
    HcPrepareWorkloadSpec(rows=96, num_streams=4, hidden_dim=2048, rank=256, has_inject=True),
)

_AMD_INT8_TC_SPILL_SPECS: tuple[HcPrepareWorkloadSpec, ...] = (
    HcPrepareWorkloadSpec(rows=16, num_streams=4, hidden_dim=2048, rank=256, has_inject=True),
    HcPrepareWorkloadSpec(rows=32, num_streams=4, hidden_dim=2048, rank=256, has_inject=True),
)


def _prepare_amd_dense_m1(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[str, amd_tuning.AmdDenseM1Config]:
    prod = amd_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported AMD target {target}")
    make_be = cache(lambda cfg: amd_backend.make_backend(replace(prod, dense_m1=cfg)))
    return build_dense_stage_harness(
        dev,
        target,
        workloads=_AMD_DENSE_M1_WORKLOADS,
        spill_pairs=(
            (hc_down_m1_kernel, _AMD_DENSE_M1_SPILL_SPECS),
            (hc_up_mix_m1_kernel, _AMD_DENSE_M1_SPILL_SPECS),
        ),
        make_be=make_be,
        seed_base=150,
    )


def _prepare_amd_dense_tc(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[str, amd_tuning.AmdDenseTcConfig]:
    prod = amd_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported AMD target {target}")
    make_be = cache(lambda cfg: amd_backend.make_backend(replace(prod, dense_tc=cfg)))
    return build_dense_stage_harness(
        dev,
        target,
        workloads=_AMD_DENSE_TC_WORKLOADS,
        spill_pairs=(
            (hc_down_tc_kernel, _AMD_DENSE_TC_SPILL_SPECS),
            (hc_up_mix_packed_tc_kernel, _AMD_DENSE_TC_SPILL_SPECS),
        ),
        make_be=make_be,
        seed_base=250,
    )


def _prepare_amd_int8_m1(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[str, amd_tuning.AmdInt8M1Config]:
    prod = amd_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported AMD target {target}")
    make_be = cache(lambda cfg: amd_backend.make_backend(replace(prod, int8_m1=cfg)))
    return build_int8_stage_harness(
        dev,
        target,
        workloads=_AMD_INT8_M1_WORKLOADS,
        spill_pairs=(
            (hc_down_int8_m1_amd_kernel, _AMD_INT8_M1_WORKLOADS),
            (hc_up_mix_int8_m1_amd_kernel, _AMD_INT8_M1_WORKLOADS),
        ),
        make_be=make_be,
        seed_base=350,
    )


def _prepare_amd_int8_tc(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[str, amd_tuning.AmdInt8TcConfig]:
    prod = amd_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported AMD target {target}")
    make_be = cache(lambda cfg: amd_backend.make_backend(replace(prod, int8_tc=cfg)))
    return build_int8_stage_harness(
        dev,
        target,
        workloads=_AMD_INT8_TC_WORKLOADS,
        spill_pairs=(
            (hc_down_int8_tc_kernel, _AMD_INT8_TC_SPILL_SPECS),
            (hc_up_mix_int8_tc_kernel, _AMD_INT8_TC_SPILL_SPECS),
        ),
        make_be=make_be,
        seed_base=450,
    )


def _prepare_amd_mhc_proj(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[tuple[bool, bool, int], MhcProjConfig]:
    prod = amd_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported AMD target {target}")

    @cache
    def _make_be(
        shape: tuple[bool, bool, int], cfg: MhcProjConfig
    ) -> amd_backend.AmdHyperConnectionsBackend:
        patched_rules = (
            MhcProjRule(
                use_ieee_dot=shape[0],
                split_fp32_w=shape[1],
                max_block_n=shape[2],
                cfg=cfg,
            ),
            *prod.mhc_proj.rules,
        )
        return amd_backend.make_backend(
            replace(prod, mhc_proj=amd_tuning.MhcProjTuning(rules=patched_rules))
        )

    return build_mhc_proj_harness(dev, target, make_be=_make_be, seed_base=550)


DENSE_M1 = register_stage(
    StageDefinition[str, amd_tuning.AmdDenseM1Config](
        stage_id="hyper_connections.dense_m1",
        backends=("hip",),
        description=(
            "Tune AMD RDNA4 2-kernel dense M=1 hc_prepare block_k, warps, Split-K caps, "
            "up_block_h, and pipelining."
        ),
        tuning=amd_tuning,
        patch_field="dense_m1",
        shapes=("dense_m1",),
        space=(
            CandidateFamily(
                amd_tuning.AmdDenseM1Config,
                axes={
                    "large_k_block_k": (512, 1024),
                    "large_k_down_warps": (2, 4),
                    ("small_n_split_k", "large_n_split_k"): ((2, 1), (4, 2), (8, 4)),
                    "large_h_up_block_h": (4, 8),
                    "down_num_stages": Refine((1, 2), coarse=1),
                    "up_num_warps": Refine((2, 4), coarse=4),
                    "up_num_stages": Refine((1, 2), coarse=1),
                },
            ),
        ),
        spill_key=lambda _s, c: (
            c.large_k_block_k,
            c.large_k_down_warps,
            c.down_num_stages,
            c.large_h_up_block_h,
            c.up_num_warps,
            c.up_num_stages,
        ),
        prod_cfg=lambda arch, _s: arch.dense_m1,
        build_patch=lambda rep: asdict(rep.results[0].winner),
        candidate_patch=lambda _s, cfg: asdict(cfg),
        prepare=_prepare_amd_dense_m1,
        coarse_anchor_only=False,
    )
)

DENSE_TC = register_stage(
    StageDefinition[str, amd_tuning.AmdDenseTcConfig](
        stage_id="hyper_connections.dense_tc",
        backends=("hip",),
        description=(
            "Tune AMD RDNA4 3-kernel dense WMMA hc_prepare prefill cutoff, Split-K cap, "
            "CU occupancy, up_proj tile limits, and pipelining."
        ),
        tuning=amd_tuning,
        patch_field="dense_tc",
        shapes=("dense_tc",),
        space=(
            CandidateFamily(
                amd_tuning.AmdDenseTcConfig,
                axes={
                    "max_fused_rows": (16, 32, 64),
                    "max_split_k": (4, 8, 16),
                    "ctas_per_cu": (2, 4, 6),
                    "up_max_block_r": (64, 128),
                    "up_target_gh": (32, 64),
                    "down_num_stages": Refine((1, 2), coarse=1),
                    "up_num_stages": Refine((1, 2), coarse=1),
                },
            ),
        ),
        spill_key=lambda _s, c: (
            c.max_fused_rows > 16,
            c.down_num_stages,
            c.up_max_block_r,
            c.up_target_gh,
            c.up_num_stages,
        ),
        prod_cfg=lambda arch, _s: arch.dense_tc,
        build_patch=lambda rep: asdict(rep.results[0].winner),
        candidate_patch=lambda _s, cfg: asdict(cfg),
        prepare=_prepare_amd_dense_tc,
        coarse_anchor_only=False,
    )
)

INT8_M1 = register_stage(
    StageDefinition[str, amd_tuning.AmdInt8M1Config](
        stage_id="hyper_connections.int8_m1",
        backends=("hip",),
        description=(
            "Tune AMD RDNA4 2-kernel zero-LDS M=1 ConvRot INT8 v_dot4 block_k, block_n, "
            "and up_proj packed gh targets."
        ),
        tuning=amd_tuning,
        patch_field="int8_m1",
        shapes=("int8_m1",),
        space=(
            CandidateFamily(
                amd_tuning.AmdInt8M1Config,
                axes={
                    "large_k_block_k": (1024, 2048),
                    "large_down_block_n": (2, 4),
                    "up_r256_target_gh": (16, 32, 64),
                    "up_wide_r_target_gh": (16, 32),
                },
            ),
        ),
        spill_key=lambda _s, c: c,
        prod_cfg=lambda arch, _s: arch.int8_m1,
        build_patch=lambda rep: asdict(rep.results[0].winner),
        candidate_patch=lambda _s, cfg: asdict(cfg),
        prepare=_prepare_amd_int8_m1,
        coarse_anchor_only=False,
    )
)

INT8_TC = register_stage(
    StageDefinition[str, amd_tuning.AmdInt8TcConfig](
        stage_id="hyper_connections.int8_tc",
        backends=("hip",),
        description=(
            "Tune AMD RDNA4 4-kernel small-batch ConvRot INT8 WMMA hc_prepare cutoff, "
            "down_block_n, Split-K caps, CU occupancy, up_block_r caps, warps, and stages."
        ),
        tuning=amd_tuning,
        patch_field="int8_tc",
        shapes=("int8_tc",),
        space=(
            CandidateFamily(
                amd_tuning.AmdInt8TcConfig,
                axes={
                    "max_fused_rows": (64, 128),
                    "m16_down_block_n": (32, 64),
                    "m16_max_split_k": (16, 32),
                    "m32_max_split_k": (8, 16),
                    "ctas_per_cu": (2, 4, 6),
                    "up_m16_max_block_r": Refine((128, 256), coarse=256),
                    "up_m32_max_block_r": Refine((64, 128), coarse=128),
                    "down_num_warps": Refine((4, 8), coarse=4),
                    "down_num_stages": Refine((1, 2), coarse=1),
                    "up_num_warps": Refine((4, 8), coarse=4),
                    "up_num_stages": Refine((1, 2), coarse=1),
                },
            ),
        ),
        spill_key=lambda _s, c: (
            c.max_fused_rows >= 32,
            c.m16_down_block_n,
            c.down_num_warps,
            c.down_num_stages,
            c.up_m16_max_block_r,
            c.up_m32_max_block_r,
            c.up_num_warps,
            c.up_num_stages,
        ),
        prod_cfg=lambda arch, _s: arch.int8_tc,
        build_patch=lambda rep: asdict(rep.results[0].winner),
        candidate_patch=lambda _s, cfg: asdict(cfg),
        prepare=_prepare_amd_int8_tc,
        coarse_anchor_only=False,
    )
)

MHC_PROJ = register_stage(
    StageDefinition[tuple[bool, bool, int], MhcProjConfig](
        stage_id="hyper_connections.mhc_proj",
        backends=("hip",),
        description=(
            "Tune AMD RDNA4 mhc_rms_proj_kernel (block_m, block_k, num_warps, num_stages) "
            "rules across precision modes and block_n tiers."
        ),
        tuning=amd_tuning,
        rules_field="mhc_proj",
        shapes=MHC_PROJ_SHAPES,
        space=MHC_PROJ_SPACE,
        spill_key=lambda s, c: (s, c),
        prod_cfg=lambda arch, s: match_mhc_proj_config(
            arch.mhc_proj, use_ieee_dot=s[0], split_fp32_w=s[1], block_n=s[2]
        ),
        build_rules=build_mhc_proj_rules,
        candidate_rule=lambda s, c: MhcProjRule(
            use_ieee_dot=s[0], split_fp32_w=s[1], max_block_n=s[2], cfg=c
        ),
        prepare=_prepare_amd_mhc_proj,
        coarse_anchor_only=False,
    )
)

__all__ = [
    "DENSE_M1",
    "DENSE_TC",
    "INT8_M1",
    "INT8_TC",
    "MHC_PROJ",
]
