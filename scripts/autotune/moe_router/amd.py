"""AMD RDNA4 Model C autotuning stages for ``moe_router``."""

from __future__ import annotations

from piper_kernels.ops._moe_router._amd import backend as amd_backend
from piper_kernels.ops._moe_router._amd import tuning as amd_tuning
from piper_kernels.ops._moe_router.kernels import (
    moe_router_splitk_simt_kernel,
    moe_router_splitk_tc_kernel,
)

from ..engine import CandidateFamily, Refine, VendorPlugin
from ._harness import RouterWorkloadSpec, build_router_stage_harness, register_topk_stage

_AMD = VendorPlugin(("hip",), amd_tuning, amd_tuning.resolve_arch_tuning, amd_backend.make_backend)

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

TC = _AMD.register_field_stage(
    stage_id="moe_router.tc",
    description=(
        "Tune AMD RDNA4 Stage-1 Split-K WMMA router tiles, WGP occupancy, warps, and "
        "pipelining across M=16..64 and E=256..1536."
    ),
    patch_field="tc",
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
    prepare=lambda dev, tgt: build_router_stage_harness(
        dev,
        tgt,
        workloads=_AMD_TC_WORKLOADS,
        spill_pairs=((moe_router_splitk_tc_kernel, _AMD_TC_SPILL_SPECS),),
        make_be=_AMD.field_backend(tgt, "tc"),
        seed_base=150,
    ),
)

SIMT = _AMD.register_field_stage(
    stage_id="moe_router.simt",
    description=(
        "Tune AMD RDNA4 Stage-1 Split-K SIMT router cutoff, WGP occupancy, warps, and "
        "multi-row block_k cap across M=1 decode and FP32 multi-row workloads."
    ),
    patch_field="simt",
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
    prepare=lambda dev, tgt: build_router_stage_harness(
        dev,
        tgt,
        workloads=_AMD_SIMT_WORKLOADS,
        spill_pairs=((moe_router_splitk_simt_kernel, _AMD_SIMT_SPILL_SPECS),),
        make_be=_AMD.field_backend(tgt, "simt"),
        seed_base=250,
    ),
)

TOPK = register_topk_stage(
    _AMD,
    description=(
        "Tune AMD RDNA4 Stage-2 register-resident reduce + tl.topk warps across E=256/2048."
    ),
)

__all__ = ["SIMT", "TC", "TOPK"]
