"""AMD RDNA4 HIP Model C autotuning stages for Hyper-Connections."""

from __future__ import annotations

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops._hyper_connections._amd import backend as amd_backend
from piper_kernels.ops._hyper_connections._amd import tuning as amd_tuning
from piper_kernels.ops._hyper_connections._amd.kernels import (
    hc_down_int8_m1_amd_kernel,
    hc_up_mix_int8_m1_amd_kernel,
)
from piper_kernels.ops._hyper_connections.kernels import (
    hc_down_int8_tc_kernel,
    hc_down_m1_kernel,
    hc_down_tc_kernel,
    hc_up_mix_int8_tc_kernel,
    hc_up_mix_m1_kernel,
    hc_up_mix_packed_tc_kernel,
)

from ..engine import CandidateFamily, Refine, StageHarness, VendorPlugin
from ._harness import (
    HcPrepareWorkloadSpec,
    build_dense_stage_harness,
    build_int8_stage_harness,
    register_mhc_proj_stage,
)

_AMD = VendorPlugin(("hip",), amd_tuning, amd_tuning.resolve_arch_tuning, amd_backend.make_backend)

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
    return build_dense_stage_harness(
        dev,
        target,
        workloads=_AMD_DENSE_M1_WORKLOADS,
        spill_pairs=(
            (hc_down_m1_kernel, _AMD_DENSE_M1_SPILL_SPECS),
            (hc_up_mix_m1_kernel, _AMD_DENSE_M1_SPILL_SPECS),
        ),
        make_be=_AMD.field_backend(target, "dense_m1"),
        seed_base=150,
    )


def _prepare_amd_dense_tc(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[str, amd_tuning.AmdDenseTcConfig]:
    return build_dense_stage_harness(
        dev,
        target,
        workloads=_AMD_DENSE_TC_WORKLOADS,
        spill_pairs=(
            (hc_down_tc_kernel, _AMD_DENSE_TC_SPILL_SPECS),
            (hc_up_mix_packed_tc_kernel, _AMD_DENSE_TC_SPILL_SPECS),
        ),
        make_be=_AMD.field_backend(target, "dense_tc"),
        seed_base=250,
    )


def _prepare_amd_int8_m1(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[str, amd_tuning.AmdInt8M1Config]:
    return build_int8_stage_harness(
        dev,
        target,
        workloads=_AMD_INT8_M1_WORKLOADS,
        spill_pairs=(
            (hc_down_int8_m1_amd_kernel, _AMD_INT8_M1_WORKLOADS),
            (hc_up_mix_int8_m1_amd_kernel, _AMD_INT8_M1_WORKLOADS),
        ),
        make_be=_AMD.field_backend(target, "int8_m1"),
        seed_base=350,
    )


def _prepare_amd_int8_tc(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[str, amd_tuning.AmdInt8TcConfig]:
    return build_int8_stage_harness(
        dev,
        target,
        workloads=_AMD_INT8_TC_WORKLOADS,
        spill_pairs=(
            (hc_down_int8_tc_kernel, _AMD_INT8_TC_SPILL_SPECS),
            (hc_up_mix_int8_tc_kernel, _AMD_INT8_TC_SPILL_SPECS),
        ),
        make_be=_AMD.field_backend(target, "int8_tc"),
        seed_base=450,
    )


DENSE_M1 = _AMD.register_field_stage(
    stage_id="hyper_connections.dense_m1",
    description=(
        "Tune AMD RDNA4 2-kernel dense M=1 hc_prepare block_k, warps, Split-K caps, "
        "up_block_h, and pipelining."
    ),
    patch_field="dense_m1",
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
    prepare=_prepare_amd_dense_m1,
)

DENSE_TC = _AMD.register_field_stage(
    stage_id="hyper_connections.dense_tc",
    description=(
        "Tune AMD RDNA4 2-kernel BF16 / 3-kernel FP16 dense WMMA hc_prepare prefill cutoff, "
        "Split-K cap, CU occupancy, up_proj tile limits, and pipelining."
    ),
    patch_field="dense_tc",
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
    prepare=_prepare_amd_dense_tc,
)

INT8_M1 = _AMD.register_field_stage(
    stage_id="hyper_connections.int8_m1",
    description=(
        "Tune AMD RDNA4 2-kernel zero-LDS M=1 ConvRot INT8 v_dot4 block_k, block_n, "
        "and up_proj packed gh targets."
    ),
    patch_field="int8_m1",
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
    prepare=_prepare_amd_int8_m1,
)

INT8_TC = _AMD.register_field_stage(
    stage_id="hyper_connections.int8_tc",
    description=(
        "Tune AMD RDNA4 4-kernel small-batch ConvRot INT8 WMMA hc_prepare cutoff, "
        "down_block_n, Split-K caps, CU occupancy, up_block_r caps, warps, and stages."
    ),
    patch_field="int8_tc",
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
    prepare=_prepare_amd_int8_tc,
)

MHC_PROJ = register_mhc_proj_stage(
    _AMD,
    description=(
        "Tune AMD RDNA4 mhc_rms_proj_kernel (block_m, block_k, num_warps, num_stages) "
        "rules across precision modes and block_n tiers."
    ),
    seed_base=550,
)

__all__ = [
    "DENSE_M1",
    "DENSE_TC",
    "INT8_M1",
    "INT8_TC",
    "MHC_PROJ",
]
