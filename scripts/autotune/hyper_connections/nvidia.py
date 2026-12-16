"""NVIDIA CUDA Model C autotuning stages for Hyper-Connections."""

from __future__ import annotations

from collections.abc import Callable
from functools import cache, partial

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops._hyper_connections._nvidia import backend as nv_backend
from piper_kernels.ops._hyper_connections._nvidia import tuning as nv_tuning
from piper_kernels.ops._hyper_connections._nvidia.kernels import (
    hc_down_int8_m1_nvidia_kernel,
    hc_up_mix_int8_m1_nvidia_kernel,
)
from piper_kernels.ops._hyper_connections.kernels import (
    hc_down_int8_tc_kernel,
    hc_down_m1_kernel,
    hc_down_tc_kernel,
    hc_prep_int8_streams_kernel,
    hc_reduce_rot_quant_kernel,
    hc_up_mix_int8_tc_kernel,
    hc_up_mix_m1_kernel,
    hc_up_mix_packed_tc_kernel,
)

from ..engine import (
    CandidateFamily,
    Guard,
    Refine,
    StageDefinition,
    StageHarness,
    StageReport,
    VendorPlugin,
    collapse_runs,
    max_kernel_spills,
    register_stage,
)
from ._harness import (
    HcPrepareInt8Fixture,
    HcPrepareWorkloadSpec,
    build_hc_stage_harness,
    build_int8_stage_harness,
    make_hc_prepare_int8_fixture,
    register_mhc_proj_stage,
    run_hc_prepare_int8_fixture,
)

_NV = VendorPlugin(("cuda",), nv_tuning, nv_tuning.resolve_arch_tuning, nv_backend.make_backend)

_NV_M1_WORKLOADS: tuple[HcPrepareWorkloadSpec, ...] = (
    HcPrepareWorkloadSpec(rows=1, num_streams=4, hidden_dim=2048, rank=256, has_inject=True),
    HcPrepareWorkloadSpec(rows=1, num_streams=4, hidden_dim=4096, rank=256, has_inject=True),
    HcPrepareWorkloadSpec(rows=1, num_streams=4, hidden_dim=4096, rank=512, has_inject=True),
)

_NV_M1_SPILL_SPECS: tuple[HcPrepareWorkloadSpec, ...] = (
    HcPrepareWorkloadSpec(rows=1, num_streams=4, hidden_dim=2048, rank=256, has_inject=True),
    HcPrepareWorkloadSpec(rows=1, num_streams=4, hidden_dim=4096, rank=512, has_inject=True),
)

_NV_TC_WORKLOADS: tuple[HcPrepareWorkloadSpec, ...] = (
    HcPrepareWorkloadSpec(rows=4, num_streams=4, hidden_dim=2048, rank=32, has_inject=False),
    HcPrepareWorkloadSpec(rows=16, num_streams=4, hidden_dim=2048, rank=256, has_inject=True),
    HcPrepareWorkloadSpec(rows=16, num_streams=4, hidden_dim=2048, rank=512, has_inject=False),
    HcPrepareWorkloadSpec(rows=16, num_streams=4, hidden_dim=2048, rank=768, has_inject=False),
    HcPrepareWorkloadSpec(rows=16, num_streams=4, hidden_dim=2048, rank=1024, has_inject=False),
    HcPrepareWorkloadSpec(rows=16, num_streams=4, hidden_dim=2048, rank=1536, has_inject=False),
    HcPrepareWorkloadSpec(rows=16, num_streams=4, hidden_dim=2048, rank=2048, has_inject=False),
    HcPrepareWorkloadSpec(rows=24, num_streams=4, hidden_dim=2048, rank=256, has_inject=True),
    HcPrepareWorkloadSpec(rows=48, num_streams=4, hidden_dim=2048, rank=256, has_inject=True),
    HcPrepareWorkloadSpec(rows=96, num_streams=4, hidden_dim=2048, rank=256, has_inject=True),
    HcPrepareWorkloadSpec(rows=192, num_streams=4, hidden_dim=2048, rank=256, has_inject=True),
)

_NV_TC_SPILL_SPECS: tuple[HcPrepareWorkloadSpec, ...] = (
    HcPrepareWorkloadSpec(rows=4, num_streams=4, hidden_dim=2048, rank=32, has_inject=False),
    HcPrepareWorkloadSpec(rows=16, num_streams=4, hidden_dim=2048, rank=256, has_inject=True),
    HcPrepareWorkloadSpec(rows=24, num_streams=4, hidden_dim=2048, rank=256, has_inject=True),
)

_NV_INT8_M1_SHAPES: tuple[int, ...] = (8192, 16384, 20480)

_NV_INT8_TC_WORKLOADS: tuple[HcPrepareWorkloadSpec, ...] = (
    HcPrepareWorkloadSpec(rows=16, num_streams=4, hidden_dim=2048, rank=256, has_inject=True),
    HcPrepareWorkloadSpec(rows=32, num_streams=4, hidden_dim=2048, rank=256, has_inject=True),
    HcPrepareWorkloadSpec(rows=16, num_streams=4, hidden_dim=4096, rank=32, has_inject=False),
    HcPrepareWorkloadSpec(rows=64, num_streams=4, hidden_dim=2048, rank=128, has_inject=False),
    HcPrepareWorkloadSpec(rows=64, num_streams=4, hidden_dim=2048, rank=192, has_inject=False),
    HcPrepareWorkloadSpec(rows=64, num_streams=4, hidden_dim=2048, rank=256, has_inject=False),
    HcPrepareWorkloadSpec(rows=64, num_streams=4, hidden_dim=2048, rank=320, has_inject=False),
    HcPrepareWorkloadSpec(rows=64, num_streams=4, hidden_dim=2048, rank=512, has_inject=False),
    HcPrepareWorkloadSpec(rows=64, num_streams=4, hidden_dim=2048, rank=640, has_inject=False),
    HcPrepareWorkloadSpec(rows=64, num_streams=4, hidden_dim=2048, rank=896, has_inject=False),
    HcPrepareWorkloadSpec(rows=96, num_streams=4, hidden_dim=2048, rank=256, has_inject=True),
    HcPrepareWorkloadSpec(rows=192, num_streams=4, hidden_dim=2048, rank=256, has_inject=True),
)

_NV_INT8_TC_SPILL_SPECS: tuple[HcPrepareWorkloadSpec, ...] = (
    HcPrepareWorkloadSpec(rows=16, num_streams=4, hidden_dim=2048, rank=256, has_inject=True),
    HcPrepareWorkloadSpec(rows=32, num_streams=4, hidden_dim=2048, rank=256, has_inject=True),
)

_NV_PDL_WORKLOADS: tuple[HcPrepareWorkloadSpec, ...] = (
    HcPrepareWorkloadSpec(rows=1, num_streams=4, hidden_dim=2048, rank=256, has_inject=True),
    HcPrepareWorkloadSpec(
        rows=16,
        num_streams=4,
        hidden_dim=2048,
        rank=256,
        has_inject=True,
        with_norm_prologue=True,
    ),
)


def _int8_m1_spec_for_flat_dim(flat_dim: int) -> HcPrepareWorkloadSpec:
    num_streams = 4
    return HcPrepareWorkloadSpec(
        rows=1,
        num_streams=num_streams,
        hidden_dim=flat_dim // num_streams,
        rank=256,
        has_inject=True,
    )


def _build_nv_int8_m1_rules(
    report: StageReport[int, nv_tuning.NvidiaInt8M1Config],
) -> tuple[nv_tuning.NvidiaInt8M1Rule, ...]:
    if not report.results:
        raise ValueError("_build_nv_int8_m1_rules received empty results")
    runs = collapse_runs((res.shape, res.winner) for res in report.results)
    return tuple(nv_tuning.NvidiaInt8M1Rule(max_flat_dim=bound, cfg=cfg) for bound, cfg in runs)


def _prepare_nv_m1(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[str, nv_tuning.NvidiaM1Config]:
    return build_hc_stage_harness(
        dev,
        target,
        workloads=_NV_M1_WORKLOADS,
        spill_pairs=(
            (hc_down_m1_kernel, _NV_M1_SPILL_SPECS),
            (hc_up_mix_m1_kernel, _NV_M1_SPILL_SPECS),
        ),
        make_be=_NV.field_backend(target, "m1"),
        seed_base=100,
    )


def _prepare_nv_tc(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[str, nv_tuning.NvidiaTcConfig]:
    return build_hc_stage_harness(
        dev,
        target,
        workloads=_NV_TC_WORKLOADS,
        spill_pairs=(
            (hc_down_tc_kernel, _NV_TC_SPILL_SPECS),
            (hc_up_mix_packed_tc_kernel, _NV_TC_SPILL_SPECS),
        ),
        make_be=_NV.field_backend(target, "tc"),
        seed_base=200,
    )


def _prepare_nv_int8_m1(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[int, nv_tuning.NvidiaInt8M1Config]:
    make_be = _NV.rules_backend(
        target,
        "int8_m1",
        lambda flat_dim, cfg: nv_tuning.NvidiaInt8M1Rule(max_flat_dim=flat_dim, cfg=cfg),
        prepend=True,
    )

    @cache
    def _fixture(flat_dim: int) -> HcPrepareInt8Fixture:
        return make_hc_prepare_int8_fixture(
            dev, _int8_m1_spec_for_flat_dim(flat_dim), seed=300 + flat_dim
        )

    def spills(flat_dim: int, cfg: nv_tuning.NvidiaInt8M1Config) -> int:
        probe = partial(run_hc_prepare_int8_fixture, _fixture(flat_dim), make_be(flat_dim, cfg))
        return max_kernel_spills(
            target,
            [
                (hc_down_int8_m1_nvidia_kernel, probe),
                (hc_up_mix_int8_m1_nvidia_kernel, probe),
            ],
        )

    def _run(
        fix: HcPrepareInt8Fixture, flat_dim: int, cfg: nv_tuning.NvidiaInt8M1Config
    ) -> torch.Tensor:
        return run_hc_prepare_int8_fixture(fix, make_be(flat_dim, cfg))

    def runners(flat_dim: int) -> list[Callable[[nv_tuning.NvidiaInt8M1Config], torch.Tensor]]:
        return [partial(_run, _fixture(flat_dim), flat_dim)]

    return StageHarness(runners=runners, spills=spills)


def _prepare_nv_int8_tc(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[str, nv_tuning.NvidiaInt8TcConfig]:
    return build_int8_stage_harness(
        dev,
        target,
        workloads=_NV_INT8_TC_WORKLOADS,
        spill_pairs=(
            (hc_down_int8_tc_kernel, _NV_INT8_TC_SPILL_SPECS),
            (hc_up_mix_int8_tc_kernel, _NV_INT8_TC_SPILL_SPECS),
        ),
        make_be=_NV.field_backend(target, "int8_tc"),
        seed_base=400,
    )


def _prepare_nv_use_pdl(dev: torch.device, target: AcceleratorTarget) -> StageHarness[str, bool]:
    m1_probe = (_NV_PDL_WORKLOADS[0],)
    tc_probe = (_NV_PDL_WORKLOADS[1],)
    return build_int8_stage_harness(
        dev,
        target,
        workloads=_NV_PDL_WORKLOADS,
        spill_pairs=(
            (hc_down_int8_m1_nvidia_kernel, m1_probe),
            (hc_up_mix_int8_m1_nvidia_kernel, m1_probe),
            (hc_prep_int8_streams_kernel, tc_probe),
            (hc_down_int8_tc_kernel, tc_probe),
            (hc_reduce_rot_quant_kernel, _NV_PDL_WORKLOADS),
            (hc_up_mix_int8_tc_kernel, tc_probe),
        ),
        make_be=_NV.field_backend(target, "use_pdl"),
        seed_base=600,
    )


M1 = _NV.register_field_stage(
    stage_id="hyper_connections.m1",
    description=(
        "Tune NVIDIA 2-kernel M=1 hc_prepare Split-K caps, block_k, up_block_h, "
        "warps, and pipelining across small and wide rank/hidden workloads."
    ),
    patch_field="m1",
    space=(
        CandidateFamily(
            nv_tuning.NvidiaM1Config,
            axes={
                ("small_n_split_k", "large_n_split_k"): ((4, 2), (8, 4), (16, 8)),
                "down_block_n": (1, 2, 4),
                "down_block_k": (256, 512),
                "down_num_warps": Refine((1, 2, 4), coarse=1),
                "down_num_stages": Refine((1, 2), coarse=2),
                "up_block_h": (2, 4, 8),
                "up_num_warps": Refine((2, 4), coarse=4),
                "up_num_stages": Refine((1, 2), coarse=2),
            },
        ),
    ),
    spill_key=lambda _s, c: (
        c.down_block_n,
        c.down_block_k,
        c.down_num_warps,
        c.down_num_stages,
        c.up_block_h,
        c.up_num_warps,
        c.up_num_stages,
    ),
    prepare=_prepare_nv_m1,
    use_cuda_graph=True,
)

TC = _NV.register_field_stage(
    stage_id="hyper_connections.tc",
    description=(
        "Tune NVIDIA 2-kernel Tensor-Core hc_prepare prefill cutoff, "
        "Split-K cap, SM occupancy, small-tile warps, and pipelining."
    ),
    patch_field="tc",
    space=(
        CandidateFamily(
            nv_tuning.NvidiaTcConfig,
            axes={
                "max_fused_rows": (16, 32, 64, 128, 256),
                "max_split_k": (8, 16, 32),
                "ctas_per_sm": (2, 3, 4),
                "down_small_warps": Refine((2, 4), coarse=4),
                "down_num_stages": Refine((1, 2), coarse=2),
                "up_max_block_r": (128, 256),
                "up_target_gh": (16, 32, 64),
                "up_num_stages": Refine((1, 2), coarse=2),
            },
            derive={
                "default_target_ctas": lambda t, _s, _f: 512 if t.supports_tma else 256,
            },
            where=(
                Guard(
                    "down_small_warps only activates when max_split_k >= 16",
                    lambda _t, _s, c: c.max_split_k >= 16 or c.down_small_warps == 4,
                ),
            ),
        ),
    ),
    spill_key=lambda _s, c: (
        c.max_fused_rows > 16,
        c.down_small_warps,
        c.down_num_stages,
        c.up_max_block_r,
        c.up_target_gh,
        c.up_num_stages,
    ),
    prepare=_prepare_nv_tc,
)

INT8_M1 = register_stage(
    StageDefinition[int, nv_tuning.NvidiaInt8M1Config](
        stage_id="hyper_connections.int8_m1",
        backends=_NV.backends,
        description=(
            "Tune NVIDIA 3-kernel M=1 ConvRot INT8 dp4a down_block_n/down_block_k, "
            "max_split_k, up_block_h, and up_num_warps rules across flat_dim tiers."
        ),
        tuning=_NV.tuning,
        rules_field="int8_m1",
        shapes=_NV_INT8_M1_SHAPES,
        space=(
            CandidateFamily(
                nv_tuning.NvidiaInt8M1Config,
                axes={
                    "down_block_n": (2, 4, 8),
                    "down_block_k": (256, 512, 1024),
                    "max_split_k": (8, 16, 32),
                    "up_block_h": (2, 4),
                    "up_num_warps": Refine((2, 4), coarse=4),
                },
                where=(
                    Guard(
                        "avoid redundant max_split_k values that clamp to identical active_split_k",
                        lambda _t, s, c: c.max_split_k == 32 or c.max_split_k < s // c.down_block_k,
                    ),
                ),
            ),
        ),
        spill_key=lambda s, c: (s, c.down_block_n, c.down_block_k, c.up_block_h, c.up_num_warps),
        prod_cfg=lambda arch, s: nv_tuning.match_int8_m1_config(arch.int8_m1, flat_dim=s),
        build_rules=_build_nv_int8_m1_rules,
        candidate_rule=lambda s, c: nv_tuning.NvidiaInt8M1Rule(max_flat_dim=s, cfg=c),
        prepare=_prepare_nv_int8_m1,
        coarse_anchor_only=False,
        use_cuda_graph=True,
    )
)

INT8_TC = _NV.register_field_stage(
    stage_id="hyper_connections.int8_tc",
    description=(
        "Tune NVIDIA 4-kernel small-batch ConvRot INT8 Tensor-Core hc_prepare cutoff, "
        "Split-K cap, SM occupancy, one-shot K=256/wide-N options, warps, and stages."
    ),
    patch_field="int8_tc",
    space=(
        CandidateFamily(
            nv_tuning.NvidiaInt8TcConfig,
            axes={
                "max_fused_rows": (64, 128, 256),
                "max_split_k": (16, 32),
                "ctas_per_sm": (2, 3, 4),
                "m32_one_shot_k256": (False, True),
                "one_shot_wide_block_n": (16, 32),
                "m32_down_block_n": (16, 32),
                "down_small_warps": Refine((2, 4), coarse=4),
                "down_num_stages": Refine((1, 2), coarse=2),
                "up_target_gh": (16, 32, 64),
                "up_m32_max_block_r": (128, 256),
                "up_num_stages": Refine((1, 2), coarse=2),
            },
            derive={
                "default_target_ctas": lambda t, _s, _f: 512 if t.supports_tma else 256,
            },
        ),
    ),
    spill_key=lambda _s, c: (
        c.max_fused_rows >= 32,
        c.m32_one_shot_k256,
        c.one_shot_wide_block_n,
        c.m32_down_block_n,
        c.down_small_warps,
        c.down_num_stages,
        c.up_target_gh,
        c.up_m32_max_block_r,
        c.up_num_stages,
    ),
    prepare=_prepare_nv_int8_tc,
)

MHC_PROJ = register_mhc_proj_stage(
    _NV,
    description=(
        "Tune NVIDIA mhc_rms_proj_kernel (block_m, block_k, num_warps, num_stages) rules "
        "across precision modes and block_n tiers."
    ),
    seed_base=500,
)

USE_PDL = _NV.register_pdl_stage(
    stage_id="hyper_connections.use_pdl",
    description=(
        "Tune NVIDIA Programmatic Dependent Launch (PDL) overlap across M=1 and small-batch "
        "ConvRot INT8 hc_prepare pipelines."
    ),
    enable_reason="PDL overlap across INT8 reduce and cold up_weight prefetch",
    prepare=_prepare_nv_use_pdl,
)

__all__ = [
    "INT8_M1",
    "INT8_TC",
    "M1",
    "MHC_PROJ",
    "TC",
    "USE_PDL",
]
