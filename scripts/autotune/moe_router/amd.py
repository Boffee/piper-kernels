"""AMD RDNA4 Model C autotuning stages for ``moe_router``."""

from __future__ import annotations

from dataclasses import asdict, replace
from functools import cache

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops._moe_router._amd import backend as amd_backend
from piper_kernels.ops._moe_router._amd import tuning as amd_tuning
from piper_kernels.ops._moe_router._tuning import TopKConfig
from piper_kernels.ops._moe_router.kernels import (
    moe_router_splitk_simt_kernel,
    moe_router_splitk_tc_kernel,
)

from ..engine import CandidateFamily, Refine, StageDefinition, StageHarness, register_stage
from ._harness import (
    TOPK_SPACE,
    RouterWorkloadSpec,
    build_router_stage_harness,
    build_topk_harness,
)

_AMD_TC_WORKLOADS: tuple[RouterWorkloadSpec, ...] = (
    RouterWorkloadSpec(
        rows=16,
        num_experts=256,
        hidden_size=4096,
        top_k=8,
        convrot_group_size=256,
    ),
    RouterWorkloadSpec(rows=16, num_experts=480, hidden_size=4096, top_k=8),
    RouterWorkloadSpec(rows=16, num_experts=1536, hidden_size=4096, top_k=8),
    RouterWorkloadSpec(rows=64, num_experts=256, hidden_size=4096, top_k=8, num_shared_gates=1),
)

_AMD_TC_SPILL_SPECS: tuple[RouterWorkloadSpec, ...] = (
    RouterWorkloadSpec(rows=16, num_experts=256, hidden_size=4096, top_k=8),
    RouterWorkloadSpec(rows=16, num_experts=256, hidden_size=4096, top_k=8, convrot_group_size=256),
)

_AMD_SIMT_WORKLOADS: tuple[RouterWorkloadSpec, ...] = (
    RouterWorkloadSpec(rows=1, num_experts=48, hidden_size=8192, top_k=8),
    RouterWorkloadSpec(rows=1, num_experts=96, hidden_size=8192, top_k=8),
    RouterWorkloadSpec(
        rows=1,
        num_experts=256,
        hidden_size=8192,
        top_k=8,
        num_shared_gates=1,
        convrot_group_size=256,
    ),
    RouterWorkloadSpec(
        rows=8,
        num_experts=256,
        hidden_size=2048,
        top_k=8,
        num_shared_gates=1,
        fp32_weight=True,
    ),
    RouterWorkloadSpec(
        rows=32,
        num_experts=256,
        hidden_size=2048,
        top_k=8,
        num_shared_gates=1,
        fp32_weight=True,
    ),
)

_AMD_SIMT_SPILL_SPECS: tuple[RouterWorkloadSpec, ...] = (
    RouterWorkloadSpec(
        rows=1,
        num_experts=256,
        hidden_size=4096,
        top_k=8,
        num_shared_gates=1,
        convrot_group_size=256,
    ),
    RouterWorkloadSpec(
        rows=8,
        num_experts=256,
        hidden_size=2048,
        top_k=8,
        num_shared_gates=1,
        fp32_weight=True,
        convrot_group_size=256,
    ),
)


def _prepare_amd_tc(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[str, amd_tuning.AmdTcConfig]:
    prod = amd_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported AMD target {target}")
    make_be = cache(lambda cfg: amd_backend.make_backend(replace(prod, tc=cfg)))
    return build_router_stage_harness(
        dev,
        target,
        workloads=_AMD_TC_WORKLOADS,
        spill_pairs=((moe_router_splitk_tc_kernel, _AMD_TC_SPILL_SPECS),),
        make_be=make_be,
        seed_base=150,
    )


def _prepare_amd_simt(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[str, amd_tuning.AmdSimtConfig]:
    prod = amd_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported AMD target {target}")
    make_be = cache(lambda cfg: amd_backend.make_backend(replace(prod, simt=cfg)))
    return build_router_stage_harness(
        dev,
        target,
        workloads=_AMD_SIMT_WORKLOADS,
        spill_pairs=((moe_router_splitk_simt_kernel, _AMD_SIMT_SPILL_SPECS),),
        make_be=make_be,
        seed_base=250,
    )


def _prepare_amd_topk(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[str, TopKConfig]:
    prod = amd_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported AMD target {target}")
    make_be = cache(lambda cfg: amd_backend.make_backend(replace(prod, topk=cfg)))
    return build_topk_harness(dev, target, make_be=make_be)


TC = register_stage(
    StageDefinition[str, amd_tuning.AmdTcConfig](
        stage_id="moe_router.tc",
        backends=("hip",),
        description=(
            "Tune AMD RDNA4 Stage-1 Split-K WMMA router tiles, WGP occupancy, warps, and "
            "pipelining across M=16..64 and E=256..1536."
        ),
        tuning=amd_tuning,
        patch_field="tc",
        shapes=("tc",),
        space=(
            CandidateFamily(
                amd_tuning.AmdTcConfig,
                axes={
                    "max_rows": (32, 64),
                    "block_m": (16, 32),
                    "block_n": (16, 32),
                    "block_k": (64, 128),
                    "ctas_per_wgp": (4, 8, 12),
                    "max_stages": (1, 2),
                    "num_warps": Refine((4, 8), coarse=4),
                },
            ),
        ),
        spill_key=lambda _s, c: (c.block_m, c.block_n, c.block_k, c.num_warps, c.max_stages),
        prod_cfg=lambda arch, _s: arch.tc,
        build_patch=lambda rep: asdict(rep.results[0].winner),
        candidate_patch=lambda _s, cfg: asdict(cfg),
        prepare=_prepare_amd_tc,
        coarse_anchor_only=False,
    )
)

SIMT = register_stage(
    StageDefinition[str, amd_tuning.AmdSimtConfig](
        stage_id="moe_router.simt",
        backends=("hip",),
        description=(
            "Tune AMD RDNA4 Stage-1 Split-K SIMT router cutoff, WGP occupancy, warps, and "
            "multi-row block_k cap across M=1 decode and FP32 multi-row workloads."
        ),
        tuning=amd_tuning,
        patch_field="simt",
        shapes=("simt",),
        space=(
            CandidateFamily(
                amd_tuning.AmdSimtConfig,
                axes={
                    "max_rows": (16, 32),
                    "ctas_per_wgp": (4, 8, 12),
                    "num_warps": (4, 8),
                    "multi_row_max_block_k": (256, 512),
                },
            ),
        ),
        spill_key=lambda _s, c: (c.num_warps, c.multi_row_max_block_k),
        prod_cfg=lambda arch, _s: arch.simt,
        build_patch=lambda rep: asdict(rep.results[0].winner),
        candidate_patch=lambda _s, cfg: asdict(cfg),
        prepare=_prepare_amd_simt,
        coarse_anchor_only=False,
    )
)

TOPK = register_stage(
    StageDefinition[str, TopKConfig](
        stage_id="moe_router.topk",
        backends=("hip",),
        description=(
            "Tune AMD RDNA4 Stage-2 register-resident reduce + tl.topk warps across E=256/2048."
        ),
        tuning=amd_tuning,
        patch_field="topk",
        shapes=("topk",),
        space=TOPK_SPACE,
        spill_key=lambda _s, c: c,
        prod_cfg=lambda arch, _s: arch.topk,
        build_patch=lambda rep: asdict(rep.results[0].winner),
        candidate_patch=lambda _s, cfg: asdict(cfg),
        prepare=_prepare_amd_topk,
        coarse_anchor_only=False,
    )
)

__all__ = ["SIMT", "TC", "TOPK"]
