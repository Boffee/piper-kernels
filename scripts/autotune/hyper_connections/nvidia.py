"""NVIDIA CUDA Model C autotuning stages for Hyper-Connections."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, replace
from functools import cache

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops._hyper_connections._nvidia import backend as nv_backend
from piper_kernels.ops._hyper_connections._nvidia import tuning as nv_tuning
from piper_kernels.ops._hyper_connections._nvidia.kernels import (
    hc_down_int8_m1_nvidia_kernel,
    hc_up_mix_int8_m1_nvidia_kernel,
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
    hc_prep_int8_streams_kernel,
    hc_reduce_rot_quant_kernel,
    hc_up_mix_int8_tc_kernel,
    hc_up_mix_m1_kernel,
    hc_up_mix_packed_tc_kernel,
)

from ..engine import (
    CandidateFamily,
    FixedCandidate,
    Guard,
    Refine,
    StageDefinition,
    StageHarness,
    StageReport,
    collapse_runs,
    register_stage,
    triton_spills,
)
from ._harness import (
    MHC_PROJ_SHAPES,
    MHC_PROJ_SPACE,
    HcPrepareInt8Fixture,
    HcPrepareWorkloadSpec,
    build_dense_stage_harness,
    build_int8_stage_harness,
    build_mhc_proj_harness,
    build_mhc_proj_rules,
    make_hc_prepare_int8_fixture,
    run_hc_prepare_int8_fixture,
)

_NV_DENSE_M1_WORKLOADS: tuple[HcPrepareWorkloadSpec, ...] = (
    HcPrepareWorkloadSpec(rows=1, num_streams=4, hidden_dim=2048, rank=256, has_inject=True),
    HcPrepareWorkloadSpec(rows=1, num_streams=4, hidden_dim=4096, rank=256, has_inject=True),
    HcPrepareWorkloadSpec(rows=1, num_streams=4, hidden_dim=4096, rank=512, has_inject=True),
)

_NV_DENSE_M1_SPILL_SPECS: tuple[HcPrepareWorkloadSpec, ...] = (
    HcPrepareWorkloadSpec(rows=1, num_streams=4, hidden_dim=2048, rank=256, has_inject=True),
    HcPrepareWorkloadSpec(rows=1, num_streams=4, hidden_dim=4096, rank=512, has_inject=True),
)

_NV_DENSE_TC_WORKLOADS: tuple[HcPrepareWorkloadSpec, ...] = (
    HcPrepareWorkloadSpec(rows=4, num_streams=4, hidden_dim=2048, rank=32, has_inject=False),
    HcPrepareWorkloadSpec(rows=16, num_streams=4, hidden_dim=2048, rank=256, has_inject=True),
    HcPrepareWorkloadSpec(rows=16, num_streams=4, hidden_dim=2048, rank=512, has_inject=False),
    HcPrepareWorkloadSpec(rows=16, num_streams=4, hidden_dim=2048, rank=768, has_inject=False),
    HcPrepareWorkloadSpec(rows=16, num_streams=4, hidden_dim=2048, rank=1024, has_inject=False),
    HcPrepareWorkloadSpec(rows=16, num_streams=4, hidden_dim=2048, rank=1536, has_inject=False),
    HcPrepareWorkloadSpec(rows=16, num_streams=4, hidden_dim=2048, rank=2048, has_inject=False),
    HcPrepareWorkloadSpec(rows=24, num_streams=4, hidden_dim=2048, rank=256, has_inject=True),
    HcPrepareWorkloadSpec(rows=48, num_streams=4, hidden_dim=2048, rank=256, has_inject=True),
)

_NV_DENSE_TC_SPILL_SPECS: tuple[HcPrepareWorkloadSpec, ...] = (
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
    HcPrepareWorkloadSpec(rows=96, num_streams=4, hidden_dim=2048, rank=256, has_inject=True),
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


def _prepare_nv_dense_m1(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[str, nv_tuning.NvidiaDenseM1Config]:
    prod = nv_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported NVIDIA target {target}")
    make_be = cache(lambda cfg: nv_backend.make_backend(replace(prod, dense_m1=cfg)))
    return build_dense_stage_harness(
        dev,
        target,
        workloads=_NV_DENSE_M1_WORKLOADS,
        spill_pairs=(
            (hc_down_m1_kernel, _NV_DENSE_M1_SPILL_SPECS),
            (hc_up_mix_m1_kernel, _NV_DENSE_M1_SPILL_SPECS),
        ),
        make_be=make_be,
        seed_base=100,
    )


def _prepare_nv_dense_tc(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[str, nv_tuning.NvidiaDenseTcConfig]:
    prod = nv_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported NVIDIA target {target}")
    make_be = cache(lambda cfg: nv_backend.make_backend(replace(prod, dense_tc=cfg)))
    return build_dense_stage_harness(
        dev,
        target,
        workloads=_NV_DENSE_TC_WORKLOADS,
        spill_pairs=(
            (hc_down_tc_kernel, _NV_DENSE_TC_SPILL_SPECS),
            (hc_up_mix_packed_tc_kernel, _NV_DENSE_TC_SPILL_SPECS),
        ),
        make_be=make_be,
        seed_base=200,
    )


def _prepare_nv_int8_m1(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[int, nv_tuning.NvidiaInt8M1Config]:
    prod = nv_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported NVIDIA target {target}")

    @cache
    def _make_be(
        flat_dim: int, cfg: nv_tuning.NvidiaInt8M1Config
    ) -> nv_backend.NvidiaHyperConnectionsBackend:
        patched_rules = (
            nv_tuning.NvidiaInt8M1Rule(max_flat_dim=flat_dim, cfg=cfg),
            *prod.int8_m1.rules,
        )
        return nv_backend.make_backend(
            replace(prod, int8_m1=nv_tuning.NvidiaInt8M1Tuning(rules=patched_rules))
        )

    @cache
    def _fixture(flat_dim: int) -> HcPrepareInt8Fixture:
        spec = _int8_m1_spec_for_flat_dim(flat_dim)
        return make_hc_prepare_int8_fixture(dev, spec, seed=300 + flat_dim)

    def spills(flat_dim: int, cfg: nv_tuning.NvidiaInt8M1Config) -> int:
        be = _make_be(flat_dim, cfg)
        fix = _fixture(flat_dim)
        probes: list[Callable[[], object]] = [
            lambda _f=fix, _be=be: run_hc_prepare_int8_fixture(_f, _be)
        ]
        return max(
            triton_spills(hc_down_int8_m1_nvidia_kernel, probes),
            triton_spills(hc_up_mix_int8_m1_nvidia_kernel, probes),
        )

    def runners(flat_dim: int) -> list[Callable[[nv_tuning.NvidiaInt8M1Config], torch.Tensor]]:
        fix = _fixture(flat_dim)
        return [
            lambda cfg, _f=fix, _fd=flat_dim: run_hc_prepare_int8_fixture(_f, _make_be(_fd, cfg))
        ]

    return StageHarness(runners=runners, spills=spills)


def _prepare_nv_int8_tc(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[str, nv_tuning.NvidiaInt8TcConfig]:
    prod = nv_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported NVIDIA target {target}")
    make_be = cache(lambda cfg: nv_backend.make_backend(replace(prod, int8_tc=cfg)))
    return build_int8_stage_harness(
        dev,
        target,
        workloads=_NV_INT8_TC_WORKLOADS,
        spill_pairs=(
            (hc_down_int8_tc_kernel, _NV_INT8_TC_SPILL_SPECS),
            (hc_up_mix_int8_tc_kernel, _NV_INT8_TC_SPILL_SPECS),
        ),
        make_be=make_be,
        seed_base=400,
    )


def _prepare_nv_mhc_proj(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[tuple[bool, bool, int], MhcProjConfig]:
    prod = nv_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported NVIDIA target {target}")

    @cache
    def _make_be(
        shape: tuple[bool, bool, int], cfg: MhcProjConfig
    ) -> nv_backend.NvidiaHyperConnectionsBackend:
        patched_rules = (
            MhcProjRule(
                use_ieee_dot=shape[0],
                split_fp32_w=shape[1],
                max_block_n=shape[2],
                cfg=cfg,
            ),
            *prod.mhc_proj.rules,
        )
        return nv_backend.make_backend(
            replace(prod, mhc_proj=nv_tuning.MhcProjTuning(rules=patched_rules))
        )

    return build_mhc_proj_harness(dev, target, make_be=_make_be, seed_base=500)


def _prepare_nv_use_pdl(dev: torch.device, target: AcceleratorTarget) -> StageHarness[str, bool]:
    prod = nv_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported NVIDIA target {target}")
    make_be = cache(lambda on: nv_backend.make_backend(replace(prod, use_pdl=on)))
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
        make_be=make_be,
        seed_base=600,
    )


DENSE_M1 = register_stage(
    StageDefinition[str, nv_tuning.NvidiaDenseM1Config](
        stage_id="hyper_connections.dense_m1",
        backends=("cuda",),
        description=(
            "Tune NVIDIA 2-kernel dense M=1 hc_prepare Split-K caps, block_k, up_block_h, "
            "warps, and pipelining across small and wide rank/hidden workloads."
        ),
        tuning=nv_tuning,
        patch_field="dense_m1",
        shapes=("dense_m1",),
        space=(
            CandidateFamily(
                nv_tuning.NvidiaDenseM1Config,
                axes={
                    ("small_n_split_k", "large_n_split_k"): ((4, 2), (8, 4), (16, 8)),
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
            c.down_block_k,
            c.down_num_warps,
            c.down_num_stages,
            c.up_block_h,
            c.up_num_warps,
            c.up_num_stages,
        ),
        prod_cfg=lambda arch, _s: arch.dense_m1,
        build_patch=lambda rep: asdict(rep.results[0].winner),
        candidate_patch=lambda _s, cfg: asdict(cfg),
        prepare=_prepare_nv_dense_m1,
        coarse_anchor_only=False,
    )
)

DENSE_TC = register_stage(
    StageDefinition[str, nv_tuning.NvidiaDenseTcConfig](
        stage_id="hyper_connections.dense_tc",
        backends=("cuda",),
        description=(
            "Tune NVIDIA 3-kernel dense Tensor-Core hc_prepare prefill cutoff, Split-K cap, "
            "SM occupancy, small-tile warps, and pipelining."
        ),
        tuning=nv_tuning,
        patch_field="dense_tc",
        shapes=("dense_tc",),
        space=(
            CandidateFamily(
                nv_tuning.NvidiaDenseTcConfig,
                axes={
                    "max_fused_rows": (16, 32, 64),
                    "max_split_k": (8, 16, 32),
                    "ctas_per_sm": (2, 3, 4),
                    "down_small_warps": Refine(
                        (2, 4), coarse=lambda t, _s, _v: 2 if t.supports_tma else 4
                    ),
                    "down_num_stages": Refine((1, 2), coarse=2),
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
            c.up_num_stages,
        ),
        prod_cfg=lambda arch, _s: arch.dense_tc,
        build_patch=lambda rep: asdict(rep.results[0].winner),
        candidate_patch=lambda _s, cfg: asdict(cfg),
        prepare=_prepare_nv_dense_tc,
        coarse_anchor_only=False,
    )
)

INT8_M1 = register_stage(
    StageDefinition[int, nv_tuning.NvidiaInt8M1Config](
        stage_id="hyper_connections.int8_m1",
        backends=("cuda",),
        description=(
            "Tune NVIDIA 3-kernel M=1 ConvRot INT8 dp4a down_block_n/down_block_k, "
            "max_split_k, up_block_h, and up_num_warps rules across flat_dim tiers."
        ),
        tuning=nv_tuning,
        rules_field="int8_m1",
        shapes=_NV_INT8_M1_SHAPES,
        space=(
            CandidateFamily(
                nv_tuning.NvidiaInt8M1Config,
                axes={
                    "down_block_n": (2, 4),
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
    )
)

INT8_TC = register_stage(
    StageDefinition[str, nv_tuning.NvidiaInt8TcConfig](
        stage_id="hyper_connections.int8_tc",
        backends=("cuda",),
        description=(
            "Tune NVIDIA 4-kernel small-batch ConvRot INT8 Tensor-Core hc_prepare cutoff, "
            "Split-K cap, SM occupancy, one-shot K=256/wide-N options, warps, and stages."
        ),
        tuning=nv_tuning,
        patch_field="int8_tc",
        shapes=("int8_tc",),
        space=(
            CandidateFamily(
                nv_tuning.NvidiaInt8TcConfig,
                axes={
                    "max_fused_rows": (64, 128),
                    "max_split_k": (16, 32),
                    "ctas_per_sm": (2, 3, 4),
                    "m32_one_shot_k256": (False, True),
                    "one_shot_wide_block_n": (16, 32),
                    "down_small_warps": Refine(
                        (2, 4), coarse=lambda t, _s, _v: 2 if t.supports_tma else 4
                    ),
                    "down_num_stages": Refine((1, 2), coarse=2),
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
            c.down_small_warps,
            c.down_num_stages,
            c.up_num_stages,
        ),
        prod_cfg=lambda arch, _s: arch.int8_tc,
        build_patch=lambda rep: asdict(rep.results[0].winner),
        candidate_patch=lambda _s, cfg: asdict(cfg),
        prepare=_prepare_nv_int8_tc,
        coarse_anchor_only=False,
    )
)

MHC_PROJ = register_stage(
    StageDefinition[tuple[bool, bool, int], MhcProjConfig](
        stage_id="hyper_connections.mhc_proj",
        backends=("cuda",),
        description=(
            "Tune NVIDIA mhc_rms_proj_kernel (block_m, block_k, num_warps, num_stages) rules "
            "across precision modes and block_n tiers."
        ),
        tuning=nv_tuning,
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
        prepare=_prepare_nv_mhc_proj,
        coarse_anchor_only=False,
    )
)

USE_PDL = register_stage(
    StageDefinition[str, bool](
        stage_id="hyper_connections.use_pdl",
        backends=("cuda",),
        description=(
            "Tune NVIDIA Programmatic Dependent Launch (PDL) overlap across M=1 and small-batch "
            "ConvRot INT8 hc_prepare pipelines."
        ),
        tuning=nv_tuning,
        patch_field="use_pdl",
        shapes=("use_pdl",),
        space=(
            FixedCandidate(False, reason="standard launch (PDL disabled)"),
            FixedCandidate(
                True,
                reason="PDL overlap across INT8 reduce and cold up_weight prefetch",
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

__all__ = [
    "DENSE_M1",
    "DENSE_TC",
    "INT8_M1",
    "INT8_TC",
    "MHC_PROJ",
    "USE_PDL",
]
