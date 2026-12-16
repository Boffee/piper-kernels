"""NVIDIA Model C autotuning stages for ``moe_router``."""

from __future__ import annotations

from piper_kernels.ops._moe_router._nvidia import backend as nv_backend
from piper_kernels.ops._moe_router._nvidia import tuning as nv_tuning
from piper_kernels.ops._moe_router.kernels import (
    moe_router_reduce_topk_kernel,
    moe_router_splitk_simt_kernel,
    moe_router_splitk_tc_kernel,
)

from ..engine import CandidateFamily, Guard, Refine, VendorPlugin
from ._harness import RouterWorkloadSpec, build_router_stage_harness, register_topk_stage

_NV = VendorPlugin(("cuda",), nv_tuning, nv_tuning.resolve_arch_tuning, nv_backend.make_backend)

_NV_TC_WORKLOADS: tuple[RouterWorkloadSpec, ...] = (
    RouterWorkloadSpec(rows=2, num_experts=256, hidden_size=4096, top_k=8, num_shared_gates=0),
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
    RouterWorkloadSpec(rows=128, num_experts=256, hidden_size=4096, top_k=8, num_shared_gates=0),
)

_NV_TC_SPILL_SPECS: tuple[RouterWorkloadSpec, ...] = (
    RouterWorkloadSpec(rows=16, num_experts=256, hidden_size=4096, top_k=8),
    RouterWorkloadSpec(rows=32, num_experts=256, hidden_size=4096, top_k=8),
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
    RouterWorkloadSpec(rows=2, num_experts=256, hidden_size=4096, top_k=8, num_shared_gates=0),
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

_NV_PDL_SPILL_PAIRS = (
    (moe_router_splitk_simt_kernel, (_NV_PDL_WORKLOADS[0],)),
    (moe_router_splitk_tc_kernel, (_NV_PDL_WORKLOADS[1],)),
    (moe_router_reduce_topk_kernel, (_NV_PDL_WORKLOADS[1],)),
)

TC = _NV.register_field_stage(
    stage_id="moe_router.tc",
    description=(
        "Tune NVIDIA Stage-1 Split-K Tensor Core router crossovers, block_m, occupancy, "
        "and pipelining across M=4..64 and E=256..1024."
    ),
    patch_field="tc",
    space=(
        CandidateFamily(
            nv_tuning.NvidiaTcConfig,
            axes={
                ("min_rows_routed", "min_rows_shared_gate"): ((2, 2), (3, 3), (5, 5), (5, 9)),
                "max_rows": (32, 64, 128),
                ("block_m", "large_block_m"): ((16, 16), (16, 32), (32, 32)),
                "ctas_per_sm": (2, 4),
                "max_stages": (1, 2),
                "num_warps": Refine((4, 8), coarse=4),
            },
        ),
    ),
    spill_key=lambda _s, c: (c.block_m, c.large_block_m, c.num_warps, c.max_stages),
    prepare=lambda dev, tgt: build_router_stage_harness(
        dev,
        tgt,
        workloads=_NV_TC_WORKLOADS,
        spill_pairs=((moe_router_splitk_tc_kernel, _NV_TC_SPILL_SPECS),),
        make_be=_NV.field_backend(tgt, "tc"),
        seed_base=100,
    ),
    use_cuda_graph=True,
)

SIMT = _NV.register_field_stage(
    stage_id="moe_router.simt",
    description=(
        "Tune NVIDIA Stage-1 Split-K SIMT router cutoff, SM occupancy, warps, and multi-row "
        "block_k cap across M=1 decode and FP32/small-batch workloads."
    ),
    patch_field="simt",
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
                "fused_max_rows": (1, 2),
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
                "fused_max_rows": 1,
            },
        ),
    ),
    spill_key=lambda _s, c: (c.num_warps, c.multi_row_512_max_bm, c.fused_max_rows),
    prepare=lambda dev, tgt: build_router_stage_harness(
        dev,
        tgt,
        workloads=_NV_SIMT_WORKLOADS,
        spill_pairs=((moe_router_splitk_simt_kernel, _NV_SIMT_SPILL_SPECS),),
        make_be=_NV.field_backend(tgt, "simt"),
        seed_base=200,
    ),
    use_cuda_graph=True,
)

TOPK = register_topk_stage(
    _NV,
    description=(
        "Tune NVIDIA Stage-2 register-resident reduce + tl.topk warps across E=256 and E=2048."
    ),
)

USE_PDL = _NV.register_pdl_stage(
    stage_id="moe_router.use_pdl",
    description="Tune NVIDIA Stage-1 -> Stage-2 Programmatic Dependent Launch (PDL) overlap.",
    enable_reason="PDL Stage-1 -> Stage-2 overlap with cold weight/bias prefetch",
    prepare=lambda dev, tgt: build_router_stage_harness(
        dev,
        tgt,
        workloads=_NV_PDL_WORKLOADS,
        spill_pairs=_NV_PDL_SPILL_PAIRS,
        make_be=_NV.field_backend(tgt, "use_pdl"),
        seed_base=400,
    ),
)

__all__ = ["SIMT", "TC", "TOPK", "USE_PDL"]
