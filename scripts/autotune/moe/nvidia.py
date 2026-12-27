"""NVIDIA SM80..SM121 V2 autotuning stage definitions for MoE FFN."""

from __future__ import annotations

from dataclasses import replace
from functools import cache, partial

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning import DispatchThreshold, TraitValue, WarpTileConfig
from piper_kernels.ops._moe._nvidia import backend as nv_backend
from piper_kernels.ops._moe._nvidia import kernels as nv_kernels
from piper_kernels.ops._moe._nvidia import launch as nv_launch
from piper_kernels.ops._moe._nvidia import tuning as nv_tuning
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

_NV_TRELLIS_GEMM_SHAPES: tuple[tuple[int, int], ...] = (
    (16, 32),
    (16, 64),
    (32, 32),
    (32, 64),
    (64, 32),
    (64, 64),
    (128, 64),
)

_NV_UP_SWIGLU_WORKLOADS: tuple[MoEWorkloadSpec, ...] = (
    MoEWorkloadSpec(
        rows=1,
        num_slots=16,
        hidden_size=2048,
        intermediate_size=512,
        top_k=8,
        block_size=256,
        has_row_offsets=True,
    ),
    MoEWorkloadSpec(
        rows=1,
        num_slots=8,
        hidden_size=4096,
        intermediate_size=2048,
        top_k=4,
        block_size=128,
    ),
)

_NV_UP_SWIGLU_SPILLS: tuple[MoEWorkloadSpec, ...] = (
    MoEWorkloadSpec(
        rows=1,
        num_slots=16,
        hidden_size=2048,
        intermediate_size=512,
        top_k=8,
        block_size=256,
        has_row_offsets=True,
        has_slot_map=True,
    ),
    _NV_UP_SWIGLU_WORKLOADS[1],
    MoEWorkloadSpec(
        rows=1,
        num_slots=8,
        hidden_size=2048,
        intermediate_size=1024,
        top_k=4,
        block_size=64,
    ),
)


def _nv_trellis_gemv_workloads(key: tuple[TraitValue, ...]) -> tuple[MoEWorkloadSpec, ...]:
    bs = int(key[0])
    # Exercise both unfused M=1 up_proj (gelu_tanh) and unfused M=1 down_proj (top_k=1).
    return (
        MoEWorkloadSpec(
            rows=1,
            num_slots=16,
            hidden_size=2048,
            intermediate_size=1024,
            top_k=4,
            block_size=bs,
            activation_fn="gelu_tanh",
            has_row_offsets=True,
        ),
        MoEWorkloadSpec(
            rows=1,
            num_slots=8,
            hidden_size=4096,
            intermediate_size=2048,
            top_k=1,
            block_size=bs,
        ),
    )


def _nv_trellis_gemv_spills(
    key: tuple[TraitValue, ...], _cfg: WarpTileConfig
) -> tuple[MoEWorkloadSpec, ...]:
    bs = int(key[0])
    return (
        *_nv_trellis_gemv_workloads(key),
        MoEWorkloadSpec(
            rows=1,
            num_slots=4,
            hidden_size=2 * bs,
            intermediate_size=bs,
            top_k=2,
            block_size=bs,
            group_size=64,
            activation_fn="gelu_tanh",
            has_slot_map=True,
        ),
        MoEWorkloadSpec(
            rows=1,
            num_slots=1,
            hidden_size=8192,
            intermediate_size=256,
            top_k=1,
            block_size=bs,
            activation_fn="relu2",
        ),
    )


def _nv_batched_workloads(key: tuple[TraitValue, ...]) -> tuple[MoEWorkloadSpec, ...]:
    bs = int(key[0])
    return (
        MoEWorkloadSpec(
            rows=4,
            num_slots=8,
            hidden_size=4096,
            intermediate_size=1536,
            top_k=2,
            block_size=bs,
            zipf_alpha=0.3,
            has_row_offsets=True,
        ),
        MoEWorkloadSpec(
            rows=16,
            num_slots=64,
            hidden_size=2048,
            intermediate_size=512,
            top_k=8,
            block_size=bs,
        ),
        MoEWorkloadSpec(
            rows=32,
            num_slots=256,
            hidden_size=2048,
            intermediate_size=512,
            top_k=8,
            block_size=bs,
            zipf_alpha=0.7,
            has_row_offsets=True,
        ),
    )


def _nv_batched_spills(
    key: tuple[TraitValue, ...], _cfg: WarpTileConfig
) -> tuple[MoEWorkloadSpec, ...]:
    bs, epilogue = int(key[0]), str(key[1])
    splitk_k = max(8192, (2 * 1024 * 1024) // bs)
    splitk_spec = (
        MoEWorkloadSpec(
            rows=4,
            num_slots=1,
            hidden_size=bs,
            intermediate_size=splitk_k,
            top_k=1,
            block_size=bs,
            group_size=64,
        )
        if epilogue == "raw_int32"
        else MoEWorkloadSpec(
            rows=4,
            num_slots=1,
            hidden_size=splitk_k,
            intermediate_size=bs,
            top_k=1,
            block_size=bs,
            group_size=64,
            activation_fn="relu2",
        )
    )
    return (
        MoEWorkloadSpec(
            rows=4,
            num_slots=8,
            hidden_size=2048,
            intermediate_size=1024,
            top_k=4,
            block_size=bs,
        ),
        MoEWorkloadSpec(
            rows=4,
            num_slots=8,
            hidden_size=2048,
            intermediate_size=1024,
            top_k=4,
            block_size=bs,
            has_row_offsets=True,
        ),
        MoEWorkloadSpec(
            rows=2,
            num_slots=8,
            hidden_size=2048,
            intermediate_size=1024,
            top_k=4,
            block_size=bs,
        ),
        MoEWorkloadSpec(
            rows=2,
            num_slots=8,
            hidden_size=2048,
            intermediate_size=1024,
            top_k=4,
            block_size=bs,
            has_row_offsets=True,
        ),
        MoEWorkloadSpec(
            rows=4,
            num_slots=2,
            hidden_size=2 * bs,
            intermediate_size=bs,
            top_k=2,
            block_size=bs,
            group_size=64,
            has_row_offsets=True,
        ),
        splitk_spec,
    )


def _nv_down_fused_workloads(key: tuple[TraitValue, ...]) -> tuple[MoEWorkloadSpec, ...]:
    bs = int(key[0])
    # Cover tail_mode in (0, 1, 2) with has_full=True (top_k=6 is peak-register and reads maxnreg).
    return (
        MoEWorkloadSpec(
            rows=1,
            num_slots=16,
            hidden_size=2048,
            intermediate_size=512,
            top_k=8,
            block_size=bs,
            has_row_offsets=True,
        ),
        MoEWorkloadSpec(
            rows=1,
            num_slots=16,
            hidden_size=4096,
            intermediate_size=1536,
            top_k=9,
            block_size=bs,
        ),
        MoEWorkloadSpec(
            rows=1,
            num_slots=16,
            hidden_size=2048,
            intermediate_size=1024,
            top_k=6,
            block_size=bs,
            has_slot_map=True,
        ),
    )


def _nv_down_fused_spills(key: tuple[TraitValue, ...], _cfg: object) -> tuple[MoEWorkloadSpec, ...]:
    bs = int(key[0])
    return tuple(
        MoEWorkloadSpec(
            rows=1,
            num_slots=16,
            hidden_size=2048,
            intermediate_size=1024,
            top_k=tk,
            block_size=bs,
            has_row_offsets=hro,
            has_slot_map=True,
            accumulate=True,
        )
        for tk in (8, 9, 6)
        for hro in (False, True)
    )


def _nv_gluon_launcher(cfg: WarpTileConfig, block_size: int) -> TrellisGluonLaunchFn:
    spec = nv_launch.NvidiaTrellisGluonLaunch(
        block_m=cfg.block_m,
        block_n=cfg.block_n,
        block_k=min(cfg.block_k, block_size),
        warps_m=cfg.warps_m,
        warps_n=cfg.warps_n,
        block_size=block_size,
        maxnreg=cfg.maxnreg if block_size == 256 else None,
    )
    return partial(nv_backend.launch_trellis_gluon, spec=spec)


_SAFE_BATCHED_BYSTANDER = WarpTileConfig(block_m=4, block_n=4, block_k=128, warps_m=1, warps_n=4)


def _prepare_nv_batched_trellis(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[tuple[TraitValue, ...], WarpTileConfig]:
    prod = resolve_prod_tuning(nv_tuning.resolve_arch_tuning, target)
    base = replace(prod, trellis_gemv_max_avg_m=DispatchThreshold(limit=8))
    table = base.trellis_gemv_batched
    safe_entries = dict.fromkeys(table.entries, _SAFE_BATCHED_BYSTANDER)

    @cache
    def _make_be(key: tuple[TraitValue, ...], cfg: WarpTileConfig) -> nv_backend.NvidiaMoEBackend:
        return nv_backend.make_backend(
            replace(base, trellis_gemv_batched=replace(table, entries={**table.entries, key: cfg}))
        )

    @cache
    def _make_spill_be(
        key: tuple[TraitValue, ...], cfg: WarpTileConfig
    ) -> nv_backend.NvidiaMoEBackend:
        # Isolate spill checks from a stale/spilling sibling epilogue sharing the same kernel.
        return nv_backend.make_backend(
            replace(base, trellis_gemv_batched=replace(table, entries={**safe_entries, key: cfg}))
        )

    return build_moe_shaped_harness(
        dev,
        target,
        workloads=_nv_batched_workloads,
        spill_workloads=_nv_batched_spills,
        make_be=_make_be,
        make_spill_be=_make_spill_be,
        seed_base=340,
        runner_seed=lambda key, _spec, idx: (
            340 + int(key[0]) + (17 if key[1] == "raw_int32" else 0) + idx
        ),
        spill_kernels=(nv_kernels.moe_trellis_dp4a_w8a8_gemv_nvidia_kernel,),
    )


_SHARED = register_shared_moe_stages(
    backends=("cuda",),
    tuning=nv_tuning,
    make_backend=nv_backend.make_backend,
    trellis_gemm_tile_shapes=_NV_TRELLIS_GEMM_SHAPES,
    trellis_gemm_launcher=_nv_gluon_launcher,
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
    backends=("cuda",),
    description="Tune NVIDIA unbatched M=1 Trellis W8A8 MoE GEMV TraitTable[WarpTileConfig].",
    tuning=nv_tuning,
    stage_field="trellis_gemv",
    prepare=prepare_trait_field(
        tuning=nv_tuning,
        make_backend=nv_backend.make_backend,
        stage_field="trellis_gemv",
        build_harness=lambda dev, target, make_be: build_moe_shaped_harness(
            dev,
            target,
            workloads=_nv_trellis_gemv_workloads,
            spill_workloads=_nv_trellis_gemv_spills,
            make_be=make_be,
            seed_base=300,
            runner_seed=lambda key, _spec, idx: 300 + int(key[0]) + idx,
            spill_kernels=(nv_kernels.moe_trellis_dp4a_w8a8_gemv_nvidia_kernel,),
        ),
    ),
    use_cuda_graph=True,
)

TRELLIS_GEMV_BATCHED = register_trait_stage(
    stage_id="moe.trellis_gemv_batched",
    backends=("cuda",),
    description="Tune NVIDIA bucketed Trellis W8A8 MoE GEMV TraitTable[WarpTileConfig].",
    tuning=nv_tuning,
    stage_field="trellis_gemv_batched",
    prepare=_prepare_nv_batched_trellis,
    use_cuda_graph=True,
)

TRELLIS_UP_SWIGLU = register_fixed_stage(
    stage_id="moe.trellis_up_swiglu",
    backends=("cuda",),
    description="Tune NVIDIA fused M=1 Trellis W8A8 up_proj + SwiGLU BlockConfig maxnreg.",
    tuning=nv_tuning,
    stage_field="trellis_up_swiglu",
    prepare=prepare_fixed_field(
        tuning=nv_tuning,
        make_backend=nv_backend.make_backend,
        stage_field="trellis_up_swiglu",
        build_harness=lambda dev, target, make_be: build_moe_workload_harness(
            dev,
            target,
            workloads=_NV_UP_SWIGLU_WORKLOADS,
            spill_workloads=_NV_UP_SWIGLU_SPILLS,
            make_be=make_be,
            seed_base=380,
            spill_kernels=(nv_kernels.moe_trellis_dp4a_w8a8_up_swiglu_nvidia_kernel,),
        ),
    ),
    use_cuda_graph=True,
)

TRELLIS_DOWN_FUSED = register_trait_stage(
    stage_id="moe.trellis_down_fused",
    backends=("cuda",),
    description="Tune NVIDIA fused M=1 parallel-expert Trellis W8A8 down_proj TraitTable.",
    tuning=nv_tuning,
    stage_field="trellis_down_fused",
    prepare=prepare_trait_field(
        tuning=nv_tuning,
        make_backend=nv_backend.make_backend,
        stage_field="trellis_down_fused",
        build_harness=lambda dev, target, make_be: build_moe_shaped_harness(
            dev,
            target,
            workloads=_nv_down_fused_workloads,
            spill_workloads=_nv_down_fused_spills,
            make_be=make_be,
            seed_base=410,
            runner_seed=lambda key, _spec, idx: 410 + int(key[0]) + idx,
            spill_kernels=(nv_kernels.moe_trellis_dp4a_w8a8_down_fused_nvidia_kernel,),
        ),
    ),
    use_cuda_graph=True,
)

__all__ = [
    "INT8_DOWN_FUSED",
    "INT8_GEMM",
    "INT8_GEMV",
    "INT8_GEMV_MAX_AVG_M",
    "TRELLIS_DOWN_FUSED",
    "TRELLIS_GEMM",
    "TRELLIS_GEMM_MAX_AVG_M",
    "TRELLIS_GEMV",
    "TRELLIS_GEMV_BATCHED",
    "TRELLIS_GEMV_MAX_AVG_M",
    "TRELLIS_UP_SWIGLU",
    "WEIGHTED_REDUCE",
]
