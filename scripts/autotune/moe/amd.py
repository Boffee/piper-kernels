"""AMD gfx1200/gfx1201 V2 autotuning stage definitions for MoE FFN."""

from __future__ import annotations

from dataclasses import replace
from functools import cache, partial

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning import DispatchThreshold, TraitValue, WarpTileConfig
from piper_kernels.ops._moe._amd import backend as amd_backend
from piper_kernels.ops._moe._amd import kernels as amd_kernels
from piper_kernels.ops._moe._amd import launch as amd_launch
from piper_kernels.ops._moe._amd import tuning as amd_tuning
from piper_kernels.ops._moe.contracts import TrellisGluonLaunchFn

from .._v2 import register_fixed_stage, register_trait_stage
from ..engine import StageHarness, resolve_prod_tuning
from ._harness import (
    MoEWorkloadSpec,
    build_moe_shaped_harness,
    build_moe_workload_harness,
    prepare_fixed_field,
    prepare_trait_field,
    register_shared_moe_stages,
)

_AMD_TRELLIS_GEMM_SHAPES: tuple[tuple[int, int], ...] = (
    (16, 64),
    (32, 32),
    (32, 64),
    (64, 32),
    (64, 64),
    (128, 64),
    (256, 64),
    (256, 128),
)

_AMD_BATCHED_WORKLOADS: tuple[MoEWorkloadSpec, ...] = (
    MoEWorkloadSpec(
        rows=4,
        num_slots=8,
        hidden_size=4096,
        intermediate_size=1536,
        top_k=2,
        block_size=256,
        zipf_alpha=0.3,
        has_row_offsets=True,
    ),
    MoEWorkloadSpec(
        rows=16,
        num_slots=64,
        hidden_size=2048,
        intermediate_size=512,
        top_k=8,
        block_size=256,
    ),
    MoEWorkloadSpec(
        rows=32,
        num_slots=256,
        hidden_size=2048,
        intermediate_size=512,
        top_k=8,
        block_size=256,
        zipf_alpha=0.7,
        has_row_offsets=True,
    ),
)

_AMD_BATCHED_SPILLS: tuple[MoEWorkloadSpec, ...] = (
    MoEWorkloadSpec(8, 8, 2048, 1536, 4, block_size=256),
    MoEWorkloadSpec(8, 8, 4096, 1536, 4, block_size=256, has_row_offsets=True),
    MoEWorkloadSpec(4, 4, 4096, 1536, 4, block_size=256, has_row_offsets=True),
    MoEWorkloadSpec(2, 4, 4096, 1536, 4, block_size=256, has_row_offsets=True),
)

_AMD_UP_LDS_WORKLOADS: tuple[MoEWorkloadSpec, ...] = (
    MoEWorkloadSpec(
        rows=1,
        num_slots=16,
        hidden_size=2048,
        intermediate_size=512,
        top_k=8,
        block_size=256,
        activation_fn="relu2",
        has_row_offsets=True,
    ),
    MoEWorkloadSpec(
        rows=1,
        num_slots=16,
        hidden_size=3072,
        intermediate_size=768,
        top_k=8,
        block_size=256,
        activation_fn="relu2",
    ),
)

_AMD_UP_LDS_SPILLS: tuple[MoEWorkloadSpec, ...] = (
    *_AMD_UP_LDS_WORKLOADS,
    MoEWorkloadSpec(
        rows=1,
        num_slots=8,
        hidden_size=2048,
        intermediate_size=512,
        top_k=8,
        block_size=256,
        activation_fn="relu2",
        has_slot_map=True,
    ),
)


def _amd_trellis_gemv_workloads(key: tuple[TraitValue, ...]) -> tuple[MoEWorkloadSpec, ...]:
    bs = int(key[0])
    # Keep bpr_up >= 20 (> M1_UP_LDS_MAX_BPR=16) and top_k=2 (< FUSED_DOWN_COOP_WARPS_K=4)
    # so both up_proj and down_fused exercise 1-warp unroll_k across all block_size in 16..256.
    hidden = max(2048, 20 * bs)
    inter = max(1024, 10 * bs)
    group_size = 256 if (hidden % 256 == 0 and inter % 256 == 0) else 64
    return (
        MoEWorkloadSpec(
            rows=1,
            num_slots=8,
            hidden_size=hidden,
            intermediate_size=inter,
            top_k=2,
            block_size=bs,
            group_size=group_size,
            has_row_offsets=True,
        ),
    )


def _amd_trellis_gemv_spills(
    key: tuple[TraitValue, ...], _cfg: WarpTileConfig
) -> tuple[MoEWorkloadSpec, ...]:
    bs = int(key[0])
    hidden = max(2048, 20 * bs)
    fast_gs = 16 if bs < 64 else 64
    spills: list[MoEWorkloadSpec] = [
        *_amd_trellis_gemv_workloads(key),
        MoEWorkloadSpec(
            rows=1,
            num_slots=4,
            hidden_size=hidden,
            intermediate_size=2 * bs,
            top_k=2,
            block_size=bs,
            group_size=fast_gs,
            has_slot_map=True,
            accumulate=True,
        ),
        MoEWorkloadSpec(
            rows=1,
            num_slots=1,
            hidden_size=32768,
            intermediate_size=max(64, bs),
            top_k=1,
            block_size=bs,
            group_size=64,
            activation_fn="relu2",
        ),
    ]
    if bs in (16, 32):
        spills.append(
            MoEWorkloadSpec(
                rows=8,
                num_slots=16,
                hidden_size=2048,
                intermediate_size=1024,
                top_k=2,
                block_size=bs,
                group_size=64,
                has_row_offsets=True,
            )
        )
    return tuple(spills)


def _amd_gluon_launcher(cfg: WarpTileConfig, block_size: int) -> TrellisGluonLaunchFn:
    spec = amd_launch.AmdTrellisGluonLaunch(
        block_m=cfg.block_m,
        block_n=cfg.block_n,
        warps_m=cfg.warps_m,
        num_warps=cfg.num_warps,
        block_k=min(cfg.block_k, block_size),
        num_stages=cfg.num_stages,
        block_size=block_size,
    )
    return partial(amd_backend.launch_trellis_gluon, spec=spec)


def _prepare_amd_batched_trellis(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[str, WarpTileConfig]:
    prod = resolve_prod_tuning(amd_tuning.resolve_arch_tuning, target)
    base = replace(prod, trellis_gemv_max_avg_m=DispatchThreshold(limit=8))

    @cache
    def _make_be(cfg: WarpTileConfig) -> amd_backend.AmdMoEBackend:
        return amd_backend.make_backend(replace(base, trellis_gemv_batched=cfg))

    return build_moe_workload_harness(
        dev,
        target,
        workloads=_AMD_BATCHED_WORKLOADS,
        spill_workloads=_AMD_BATCHED_SPILLS,
        make_be=_make_be,
        seed_base=340,
        spill_kernels=(amd_kernels.moe_trellis_int8_batched_amd_kernel,),
    )


_SHARED = register_shared_moe_stages(
    backends=("hip",),
    tuning=amd_tuning,
    make_backend=amd_backend.make_backend,
    trellis_gemm_tile_shapes=_AMD_TRELLIS_GEMM_SHAPES,
    trellis_gemm_launcher=_amd_gluon_launcher,
)

INT8_GEMV = _SHARED["int8_gemv"]
INT8_DOWN_FUSED = _SHARED["int8_down_fused"]
INT8_GEMM = _SHARED["int8_gemm"]
INT8_GEMV_MAX_AVG_M = _SHARED["int8_gemv_max_avg_m"]
TRELLIS_GEMM = _SHARED["trellis_gemm"]
WEIGHTED_REDUCE = _SHARED["weighted_reduce"]
TRELLIS_GEMV_MAX_AVG_M = _SHARED["trellis_gemv_max_avg_m"]
TRELLIS_GEMM_MAX_AVG_M = _SHARED["trellis_gemm_max_avg_m"]

TRELLIS_GEMV = register_trait_stage(
    stage_id="moe.trellis_gemv",
    backends=("hip",),
    description="Tune AMD RDNA4 1-warp Trellis W8A8 MoE GEMV TraitTable[WarpTileConfig] unroll_k.",
    tuning=amd_tuning,
    stage_field="trellis_gemv",
    prepare=prepare_trait_field(
        tuning=amd_tuning,
        make_backend=amd_backend.make_backend,
        stage_field="trellis_gemv",
        build_harness=lambda dev, target, make_be: build_moe_shaped_harness(
            dev,
            target,
            workloads=_amd_trellis_gemv_workloads,
            spill_workloads=_amd_trellis_gemv_spills,
            make_be=make_be,
            seed_base=310,
            runner_seed=lambda key, _spec, idx: 310 + int(key[0]) + idx,
            spill_kernels=(
                amd_kernels.moe_trellis_int8_dot4_gemv_amd_kernel,
                amd_kernels.moe_trellis_int8_dot4_down_fused_amd_kernel,
            ),
        ),
    ),
    use_cuda_graph=True,
)

TRELLIS_GEMV_BATCHED = register_fixed_stage(
    stage_id="moe.trellis_gemv_batched",
    backends=("hip",),
    description="Tune AMD RDNA4 bs=256 batched LDS Trellis W8A8 MoE GEMV WarpTileConfig.",
    tuning=amd_tuning,
    stage_field="trellis_gemv_batched",
    prepare=_prepare_amd_batched_trellis,
    use_cuda_graph=True,
)

TRELLIS_UP_LDS = register_fixed_stage(
    stage_id="moe.trellis_up_lds",
    backends=("hip",),
    description="Tune AMD RDNA4 4-warp bs=256 LDS Trellis M=1 up_proj WarpTileConfig rpw.",
    tuning=amd_tuning,
    stage_field="trellis_up_lds",
    prepare=prepare_fixed_field(
        tuning=amd_tuning,
        make_backend=amd_backend.make_backend,
        stage_field="trellis_up_lds",
        build_harness=lambda dev, target, make_be: build_moe_workload_harness(
            dev,
            target,
            workloads=_AMD_UP_LDS_WORKLOADS,
            spill_workloads=_AMD_UP_LDS_SPILLS,
            make_be=make_be,
            seed_base=390,
            spill_kernels=(amd_kernels.moe_trellis_int8_dot4_up_lds_amd_kernel,),
        ),
    ),
    use_cuda_graph=True,
)

__all__ = [
    "INT8_DOWN_FUSED",
    "INT8_GEMM",
    "INT8_GEMV",
    "INT8_GEMV_MAX_AVG_M",
    "TRELLIS_GEMM",
    "TRELLIS_GEMM_MAX_AVG_M",
    "TRELLIS_GEMV",
    "TRELLIS_GEMV_BATCHED",
    "TRELLIS_GEMV_MAX_AVG_M",
    "TRELLIS_UP_LDS",
    "WEIGHTED_REDUCE",
]
