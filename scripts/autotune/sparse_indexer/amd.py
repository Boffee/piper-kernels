"""AMD RDNA4 Model C autotuning stages for ``sparse_indexer``."""

from __future__ import annotations

from dataclasses import asdict, replace
from functools import cache

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._sparse_indexer._amd import backend as amd_backend
from piper_kernels.attention._sparse_indexer._amd import tuning as amd_tuning
from piper_kernels.attention._sparse_indexer.kernels import (
    sparse_indexer_radix_1cta_kernel,
    sparse_indexer_radix_filter_kernel,
    sparse_indexer_radix_finalize_kernel,
    sparse_indexer_radix_hist_kernel,
    sparse_indexer_score_hist_kernel,
    sparse_indexer_score_kernel,
)

from ..engine import CandidateFamily, Refine, StageDefinition, StageHarness, register_stage
from ._harness import (
    SparseIndexerWorkloadSpec,
    build_sparse_indexer_stage_harness,
)

_AMD_SCORE_WORKLOADS: tuple[SparseIndexerWorkloadSpec, ...] = (
    SparseIndexerWorkloadSpec(batch=1, seq_q=16, k_blocks=4096, h_idx=4, d_idx=128, top_k=64),
    SparseIndexerWorkloadSpec(batch=1, seq_q=16, k_blocks=24576, h_idx=4, d_idx=128, top_k=64),
    SparseIndexerWorkloadSpec(batch=1, seq_q=16, k_blocks=49152, h_idx=4, d_idx=128, top_k=64),
    SparseIndexerWorkloadSpec(
        batch=1, seq_q=16, k_blocks=4096, h_idx=16, d_idx=128, top_k=64, is_int8=True
    ),
    SparseIndexerWorkloadSpec(
        batch=1, seq_q=16, k_blocks=1024, h_idx=4, d_idx=64, top_k=64, is_fp32=True
    ),
)

_AMD_RADIX_WORKLOADS: tuple[SparseIndexerWorkloadSpec, ...] = (
    SparseIndexerWorkloadSpec(
        batch=1, seq_q=1, k_blocks=4096, h_idx=4, d_idx=64, top_k=128, is_int8=True
    ),
    SparseIndexerWorkloadSpec(
        batch=1, seq_q=1, k_blocks=32768, h_idx=4, d_idx=64, top_k=256, is_int8=True
    ),
    SparseIndexerWorkloadSpec(
        batch=1, seq_q=1, k_blocks=131072, h_idx=4, d_idx=64, top_k=256, is_int8=True
    ),
    SparseIndexerWorkloadSpec(
        batch=1, seq_q=16, k_blocks=16384, h_idx=4, d_idx=64, top_k=256, is_int8=False
    ),
)

_AMD_RADIX_HIST_SPILL_SPEC = SparseIndexerWorkloadSpec(
    batch=1, seq_q=1, k_blocks=16384, h_idx=4, d_idx=64, top_k=256, is_int8=False
)


def _prepare_amd_score(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[str, amd_tuning.AmdScoreConfig]:
    prod = amd_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported AMD target {target}")
    make_be = cache(lambda cfg: amd_backend.make_backend(replace(prod, score=cfg)))
    w_bf16, _, _, w_int8, w_fp32 = _AMD_SCORE_WORKLOADS
    return build_sparse_indexer_stage_harness(
        dev,
        target,
        workloads=_AMD_SCORE_WORKLOADS,
        spill_pairs=((sparse_indexer_score_kernel, (w_bf16, w_int8, w_fp32)),),
        make_be=make_be,
        seed_base=150,
    )


def _prepare_amd_radix(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[str, amd_tuning.AmdRadixConfig]:
    prod = amd_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported AMD target {target}")
    make_be = cache(lambda cfg: amd_backend.make_backend(replace(prod, radix=cfg)))
    w_1cta, w_med, _, _ = _AMD_RADIX_WORKLOADS
    return build_sparse_indexer_stage_harness(
        dev,
        target,
        workloads=_AMD_RADIX_WORKLOADS,
        spill_pairs=(
            (sparse_indexer_radix_1cta_kernel, (w_1cta,)),
            (sparse_indexer_score_hist_kernel, (w_med,)),
            (sparse_indexer_radix_hist_kernel, (_AMD_RADIX_HIST_SPILL_SPEC,)),
            (sparse_indexer_radix_filter_kernel, (w_med,)),
            (sparse_indexer_radix_finalize_kernel, (w_med,)),
        ),
        make_be=make_be,
        seed_base=250,
    )


SCORE = register_stage(
    StageDefinition[str, amd_tuning.AmdScoreConfig](
        stage_id="sparse_indexer.score",
        backends=("hip",),
        description=(
            "Tune AMD RDNA4 score kernel tiling, warps, pipelining, and L2/Infinity-Cache "
            "swap_grid byte threshold across BF16, INT8, and FP32 workloads."
        ),
        tuning=amd_tuning,
        patch_field="score",
        shapes=("score",),
        space=(
            CandidateFamily(
                amd_tuning.AmdScoreConfig,
                axes={
                    "block_k": (64, 128),
                    "num_warps": (4, 8),
                    "num_stages": (1, 2),
                    "swap_grid_key_bytes_threshold": (0, 4_194_304, 8_388_608, 16_777_216),
                    "fp32_num_warps": Refine((4, 8), coarse=8),
                },
            ),
        ),
        spill_key=lambda _s, c: (c.block_k, c.num_warps, c.fp32_num_warps, c.num_stages),
        prod_cfg=lambda arch, _s: arch.score,
        build_patch=lambda rep: asdict(rep.results[0].winner),
        candidate_patch=lambda _s, cfg: asdict(cfg),
        prepare=_prepare_amd_score,
        coarse_anchor_only=False,
    )
)

RADIX = register_stage(
    StageDefinition[str, amd_tuning.AmdRadixConfig](
        stage_id="sparse_indexer.radix",
        backends=("hip",),
        description=(
            "Tune AMD RDNA4 radix parallel cutoff, CU-scaled split caps, fused score+hist "
            "block size, and per-stage warp schedules."
        ),
        tuning=amd_tuning,
        patch_field="radix",
        shapes=("radix",),
        space=(
            CandidateFamily(
                amd_tuning.AmdRadixConfig,
                axes={
                    "parallel_max_rows": (8, 16),
                    "block_n": (1024, 2048),
                    "row1_max_splits": (32, 64),
                    "fused_med_max_splits": (16, 32, 64),
                    "fused_max_cu_splits": (32, 64),
                    "fused_long_block_k": Refine((64, 128), coarse=128),
                    (
                        "hist_warps",
                        "filter_warps",
                        "finalize_warps",
                        "single_cta_warps",
                    ): Refine(
                        ((4, 4, 8, 8), (4, 4, 4, 8), (8, 8, 8, 8), (4, 4, 8, 4)),
                        coarse=(4, 4, 8, 8),
                    ),
                },
            ),
        ),
        spill_key=lambda _s, c: (
            c.block_n,
            c.fused_long_block_k,
            c.hist_warps,
            c.filter_warps,
            c.finalize_warps,
            c.single_cta_warps,
        ),
        prod_cfg=lambda arch, _s: arch.radix,
        build_patch=lambda rep: asdict(rep.results[0].winner),
        candidate_patch=lambda _s, cfg: asdict(cfg),
        prepare=_prepare_amd_radix,
        coarse_anchor_only=False,
    )
)

__all__ = ["RADIX", "SCORE"]
