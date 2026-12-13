"""NVIDIA Model C autotuning stages for ``moe_router``."""

from __future__ import annotations

from dataclasses import asdict, replace
from functools import cache

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops._moe_router._nvidia import backend as nv_backend
from piper_kernels.ops._moe_router._nvidia import tuning as nv_tuning
from piper_kernels.ops._moe_router._tuning import TopKConfig
from piper_kernels.ops._moe_router.kernels import (
    moe_router_reduce_topk_kernel,
    moe_router_splitk_simt_kernel,
    moe_router_splitk_tc_kernel,
)

from ..engine import (
    CandidateFamily,
    FixedCandidate,
    Guard,
    Refine,
    StageDefinition,
    StageHarness,
    register_stage,
)
from ._harness import (
    TOPK_SPACE,
    RouterWorkloadSpec,
    build_router_stage_harness,
    build_topk_harness,
)

_NV_TC_WORKLOADS: tuple[RouterWorkloadSpec, ...] = (
    RouterWorkloadSpec(rows=4, num_experts=256, hidden_size=2048, top_k=8, num_shared_gates=0),
    RouterWorkloadSpec(rows=8, num_experts=256, hidden_size=2048, top_k=8, num_shared_gates=1),
    RouterWorkloadSpec(
        rows=16,
        num_experts=512,
        hidden_size=4096,
        top_k=8,
        num_shared_gates=0,
        convrot_group_size=256,
    ),
    RouterWorkloadSpec(rows=32, num_experts=1024, hidden_size=4096, top_k=8, num_shared_gates=1),
    RouterWorkloadSpec(rows=64, num_experts=256, hidden_size=4096, top_k=8, num_shared_gates=1),
)

_NV_TC_SPILL_SPECS: tuple[RouterWorkloadSpec, ...] = (
    RouterWorkloadSpec(rows=16, num_experts=256, hidden_size=4096, top_k=8),
    RouterWorkloadSpec(rows=16, num_experts=512, hidden_size=4096, top_k=8, convrot_group_size=256),
)

_NV_SIMT_WORKLOADS: tuple[RouterWorkloadSpec, ...] = (
    RouterWorkloadSpec(rows=1, num_experts=64, hidden_size=8192, top_k=8),
    RouterWorkloadSpec(rows=1, num_experts=96, hidden_size=8192, top_k=8),
    RouterWorkloadSpec(rows=1, num_experts=128, hidden_size=8192, top_k=8),
    RouterWorkloadSpec(rows=1, num_experts=160, hidden_size=8192, top_k=8),
    RouterWorkloadSpec(rows=1, num_experts=192, hidden_size=8192, top_k=8),
    RouterWorkloadSpec(
        rows=1,
        num_experts=256,
        hidden_size=8192,
        top_k=8,
        num_shared_gates=1,
        convrot_group_size=256,
    ),
    RouterWorkloadSpec(rows=4, num_experts=256, hidden_size=2048, top_k=8, num_shared_gates=1),
    RouterWorkloadSpec(rows=8, num_experts=256, hidden_size=2048, top_k=8, num_shared_gates=1),
    RouterWorkloadSpec(
        rows=32,
        num_experts=256,
        hidden_size=2048,
        top_k=8,
        num_shared_gates=1,
        fp32_weight=True,
    ),
)

_NV_SIMT_SPILL_SPECS: tuple[RouterWorkloadSpec, ...] = (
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

_NV_PDL_WORKLOADS: tuple[RouterWorkloadSpec, ...] = (
    RouterWorkloadSpec(
        rows=1,
        num_experts=256,
        hidden_size=4096,
        top_k=8,
        num_shared_gates=1,
        has_bias=True,
        convrot_group_size=256,
    ),
    RouterWorkloadSpec(
        rows=16,
        num_experts=256,
        hidden_size=4096,
        top_k=8,
        num_shared_gates=1,
        has_bias=True,
        convrot_group_size=256,
    ),
)


def _prepare_nv_tc(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[str, nv_tuning.NvidiaTcConfig]:
    prod = nv_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported NVIDIA target {target}")
    make_be = cache(lambda cfg: nv_backend.make_backend(replace(prod, tc=cfg)))
    return build_router_stage_harness(
        dev,
        target,
        workloads=_NV_TC_WORKLOADS,
        spill_pairs=((moe_router_splitk_tc_kernel, _NV_TC_SPILL_SPECS),),
        make_be=make_be,
        seed_base=100,
    )


def _prepare_nv_simt(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[str, nv_tuning.NvidiaSimtConfig]:
    prod = nv_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported NVIDIA target {target}")
    make_be = cache(lambda cfg: nv_backend.make_backend(replace(prod, simt=cfg)))
    return build_router_stage_harness(
        dev,
        target,
        workloads=_NV_SIMT_WORKLOADS,
        spill_pairs=((moe_router_splitk_simt_kernel, _NV_SIMT_SPILL_SPECS),),
        make_be=make_be,
        seed_base=200,
    )


def _prepare_nv_topk(dev: torch.device, target: AcceleratorTarget) -> StageHarness[str, TopKConfig]:
    prod = nv_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported NVIDIA target {target}")
    make_be = cache(lambda cfg: nv_backend.make_backend(replace(prod, topk=cfg)))
    return build_topk_harness(dev, target, make_be=make_be)


def _prepare_nv_use_pdl(dev: torch.device, target: AcceleratorTarget) -> StageHarness[str, bool]:
    prod = nv_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported NVIDIA target {target}")
    make_be = cache(lambda on: nv_backend.make_backend(replace(prod, use_pdl=on)))
    simt_probe = (_NV_PDL_WORKLOADS[0],)
    tc_probe = (_NV_PDL_WORKLOADS[1],)
    return build_router_stage_harness(
        dev,
        target,
        workloads=_NV_PDL_WORKLOADS,
        spill_pairs=(
            (moe_router_splitk_simt_kernel, simt_probe),
            (moe_router_splitk_tc_kernel, tc_probe),
            (moe_router_reduce_topk_kernel, _NV_PDL_WORKLOADS),
        ),
        make_be=make_be,
        seed_base=400,
    )


TC = register_stage(
    StageDefinition[str, nv_tuning.NvidiaTcConfig](
        stage_id="moe_router.tc",
        backends=("cuda",),
        description=(
            "Tune NVIDIA Stage-1 Split-K Tensor Core router crossovers, block_m, occupancy, "
            "and pipelining across M=4..64 and E=256..1024."
        ),
        tuning=nv_tuning,
        patch_field="tc",
        shapes=("tc",),
        space=(
            CandidateFamily(
                nv_tuning.NvidiaTcConfig,
                axes={
                    ("min_rows_routed", "min_rows_shared_gate"): ((2, 2), (5, 5), (5, 9)),
                    "max_rows": (32, 64),
                    "block_m": (16, 32),
                    "ctas_per_sm": (2, 4),
                    "max_stages": (1, 2),
                    "num_warps": Refine((4, 8), coarse=4),
                },
            ),
        ),
        spill_key=lambda _s, c: (c.block_m, c.num_warps, c.max_stages),
        prod_cfg=lambda arch, _s: arch.tc,
        build_patch=lambda rep: asdict(rep.results[0].winner),
        candidate_patch=lambda _s, cfg: asdict(cfg),
        prepare=_prepare_nv_tc,
        coarse_anchor_only=False,
    )
)

SIMT = register_stage(
    StageDefinition[str, nv_tuning.NvidiaSimtConfig](
        stage_id="moe_router.simt",
        backends=("cuda",),
        description=(
            "Tune NVIDIA Stage-1 Split-K SIMT router cutoff, SM occupancy, warps, and multi-row "
            "block_k cap across M=1 decode and FP32/small-batch workloads."
        ),
        tuning=nv_tuning,
        patch_field="simt",
        shapes=("simt",),
        space=(
            CandidateFamily(
                nv_tuning.NvidiaSimtConfig,
                name="NvidiaSimtConfig[tma_tc_multi_row]",
                when=Guard(
                    "TMA GPUs enter TC for all multi-row 16-bit routing",
                    lambda t, _s: t.supports_tma,
                ),
                axes={
                    "max_rows": (16, 32),
                    "ctas_per_sm": (4, 6, 8),
                    "num_warps": (4, 8),
                    "multi_row_512_max_bm": 0,
                },
            ),
            CandidateFamily(
                nv_tuning.NvidiaSimtConfig,
                name="NvidiaSimtConfig[multi_row_16bit_simt]",
                when=Guard(
                    "non-TMA GPUs use multi-row 16-bit SIMT below tc.min_rows",
                    lambda t, _s: not t.supports_tma,
                ),
                axes={
                    "max_rows": (16, 32),
                    "ctas_per_sm": (4, 6, 8),
                    "num_warps": (4, 8),
                    "multi_row_512_max_bm": (0, 4, 8),
                },
            ),
        ),
        spill_key=lambda _s, c: (c.num_warps, c.multi_row_512_max_bm),
        prod_cfg=lambda arch, _s: arch.simt,
        build_patch=lambda rep: asdict(rep.results[0].winner),
        candidate_patch=lambda _s, cfg: asdict(cfg),
        prepare=_prepare_nv_simt,
        coarse_anchor_only=False,
    )
)

TOPK = register_stage(
    StageDefinition[str, TopKConfig](
        stage_id="moe_router.topk",
        backends=("cuda",),
        description=(
            "Tune NVIDIA Stage-2 register-resident reduce + tl.topk warps across E=256 and E=2048."
        ),
        tuning=nv_tuning,
        patch_field="topk",
        shapes=("topk",),
        space=TOPK_SPACE,
        spill_key=lambda _s, c: c,
        prod_cfg=lambda arch, _s: arch.topk,
        build_patch=lambda rep: asdict(rep.results[0].winner),
        candidate_patch=lambda _s, cfg: asdict(cfg),
        prepare=_prepare_nv_topk,
        coarse_anchor_only=False,
    )
)

USE_PDL = register_stage(
    StageDefinition[str, bool](
        stage_id="moe_router.use_pdl",
        backends=("cuda",),
        description="Tune NVIDIA Stage-1 -> Stage-2 Programmatic Dependent Launch (PDL) overlap.",
        tuning=nv_tuning,
        patch_field="use_pdl",
        shapes=("use_pdl",),
        space=(
            FixedCandidate(False, reason="standard launch (PDL disabled)"),
            FixedCandidate(
                True,
                reason="PDL Stage-1 -> Stage-2 overlap with cold weight/bias prefetch",
                when=Guard("requires hardware PDL support", lambda t, _s: t.supports_pdl),
            ),
        ),
        spill_key=lambda _s, on: on,
        prod_cfg=lambda arch, _s: arch.use_pdl,
        build_patch=lambda rep: rep.results[0].winner,
        candidate_patch=lambda _s, on: on,
        prepare=_prepare_nv_use_pdl,
        coarse_anchor_only=False,
    )
)

__all__ = ["SIMT", "TC", "TOPK", "USE_PDL"]
