"""NVIDIA Model C autotuning stages for ``sparse_indexer``."""

from __future__ import annotations

from dataclasses import asdict, replace
from functools import cache

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._sparse_indexer._nvidia import backend as nv_backend
from piper_kernels.attention._sparse_indexer._nvidia import tuning as nv_tuning
from piper_kernels.attention._sparse_indexer.kernels import (
    sparse_indexer_quantize_q_int8_kernel,
    sparse_indexer_radix_1cta_kernel,
    sparse_indexer_radix_filter_kernel,
    sparse_indexer_radix_finalize_kernel,
    sparse_indexer_radix_hist_kernel,
    sparse_indexer_score_hist_kernel,
    sparse_indexer_score_kernel,
    sparse_indexer_zero_hist_kernel,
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
    SparseIndexerWorkloadSpec,
    build_sparse_indexer_stage_harness,
)

_NV_SCORE_WORKLOADS: tuple[SparseIndexerWorkloadSpec, ...] = (
    SparseIndexerWorkloadSpec(batch=1, seq_q=64, k_blocks=1024, h_idx=4, d_idx=128, top_k=64),
    SparseIndexerWorkloadSpec(batch=1, seq_q=16, k_blocks=1024, h_idx=32, d_idx=128, top_k=64),
    SparseIndexerWorkloadSpec(
        batch=1, seq_q=16, k_blocks=1024, h_idx=16, d_idx=128, top_k=64, is_int8=True
    ),
    SparseIndexerWorkloadSpec(
        batch=1, seq_q=32, k_blocks=1024, h_idx=64, d_idx=128, top_k=64, is_int8=True
    ),
    SparseIndexerWorkloadSpec(
        batch=1, seq_q=64, k_blocks=1024, h_idx=4, d_idx=128, top_k=64, is_int8=True
    ),
)

_NV_RADIX_WORKLOADS: tuple[SparseIndexerWorkloadSpec, ...] = (
    SparseIndexerWorkloadSpec(
        batch=1, seq_q=1, k_blocks=8192, h_idx=4, d_idx=64, top_k=128, is_int8=True
    ),
    SparseIndexerWorkloadSpec(
        batch=1, seq_q=1, k_blocks=32768, h_idx=4, d_idx=64, top_k=256, is_int8=True
    ),
    SparseIndexerWorkloadSpec(
        batch=1, seq_q=1, k_blocks=131072, h_idx=16, d_idx=64, top_k=2048, is_int8=True
    ),
    SparseIndexerWorkloadSpec(
        batch=1, seq_q=32, k_blocks=131072, h_idx=4, d_idx=64, top_k=256, is_int8=False
    ),
    SparseIndexerWorkloadSpec(
        batch=1, seq_q=128, k_blocks=131072, h_idx=4, d_idx=64, top_k=256, is_int8=False
    ),
)

_NV_PDL_WORKLOADS: tuple[SparseIndexerWorkloadSpec, ...] = (
    SparseIndexerWorkloadSpec(
        batch=1, seq_q=1, k_blocks=32768, h_idx=4, d_idx=64, top_k=256, is_int8=True
    ),
    SparseIndexerWorkloadSpec(
        batch=1, seq_q=4, k_blocks=8192, h_idx=4, d_idx=64, top_k=256, is_int8=True
    ),
)


def _prepare_nv_score(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[str, nv_tuning.NvidiaScoreConfig]:
    prod = nv_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported NVIDIA target {target}")
    make_be = cache(lambda cfg: nv_backend.make_backend(replace(prod, score=cfg)))
    return build_sparse_indexer_stage_harness(
        dev,
        target,
        workloads=_NV_SCORE_WORKLOADS,
        spill_pairs=((sparse_indexer_score_kernel, _NV_SCORE_WORKLOADS),),
        make_be=make_be,
        seed_base=100,
    )


def _prepare_nv_radix(
    dev: torch.device, target: AcceleratorTarget
) -> StageHarness[str, nv_tuning.NvidiaRadixConfig]:
    prod = nv_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported NVIDIA target {target}")
    make_be = cache(lambda cfg: nv_backend.make_backend(replace(prod, radix=cfg)))
    w_1cta, w_med, w_long, w_bf16_32, _ = _NV_RADIX_WORKLOADS
    return build_sparse_indexer_stage_harness(
        dev,
        target,
        workloads=_NV_RADIX_WORKLOADS,
        spill_pairs=(
            (sparse_indexer_radix_1cta_kernel, (w_1cta,)),
            (sparse_indexer_score_hist_kernel, (w_med, w_long)),
            (sparse_indexer_radix_hist_kernel, (w_bf16_32,)),
            (sparse_indexer_radix_filter_kernel, (w_med, w_long)),
            (sparse_indexer_radix_finalize_kernel, (w_med, w_long)),
        ),
        make_be=make_be,
        seed_base=200,
    )


def _prepare_nv_use_pdl(dev: torch.device, target: AcceleratorTarget) -> StageHarness[str, bool]:
    prod = nv_tuning.resolve_arch_tuning(target)
    if prod is None:
        raise ValueError(f"Unsupported NVIDIA target {target}")
    make_be = cache(lambda on: nv_backend.make_backend(replace(prod, use_pdl=on)))
    w_parallel, w_mtp = _NV_PDL_WORKLOADS

    def _pdl_spill_pairs(
        on: bool,
    ) -> tuple[tuple[object, tuple[SparseIndexerWorkloadSpec, ...]], ...]:
        base = (
            (sparse_indexer_score_hist_kernel, (w_parallel,)),
            (sparse_indexer_radix_filter_kernel, (w_parallel,)),
            (sparse_indexer_radix_finalize_kernel, (w_parallel,)),
            (sparse_indexer_quantize_q_int8_kernel, (w_mtp,)),
            (sparse_indexer_score_kernel, (w_mtp,)),
            (sparse_indexer_radix_1cta_kernel, (w_mtp,)),
        )
        if on:
            return ((sparse_indexer_zero_hist_kernel, (w_parallel,)), *base)
        return base

    return build_sparse_indexer_stage_harness(
        dev,
        target,
        workloads=_NV_PDL_WORKLOADS,
        spill_pairs=_pdl_spill_pairs,
        make_be=make_be,
        seed_base=300,
    )


SCORE = register_stage(
    StageDefinition[str, nv_tuning.NvidiaScoreConfig](
        stage_id="sparse_indexer.score",
        backends=("cuda",),
        description=(
            "Tune NVIDIA score kernel tiling, pipelining, H=32 prefill warps, and INT8 K-reuse "
            "across BF16 and INT8 Qwen4/DSA prefill workloads."
        ),
        tuning=nv_tuning,
        patch_field="score",
        shapes=("score",),
        space=(
            CandidateFamily(
                nv_tuning.NvidiaScoreConfig,
                axes={
                    "single_h_block_k": (64, 128),
                    "single_h_num_stages": (2, 3),
                    "h32_prefill_warps": (4, 8),
                    "int8_h16_prefill_block_q": (4, 8),
                    "int8_h64_max_q_subs": Refine((1, 8, 16), coarse=16),
                    "int8_h4_q_subs": Refine((1, 2), coarse=2),
                },
            ),
        ),
        spill_key=lambda _s, c: c,
        prod_cfg=lambda arch, _s: arch.score,
        build_patch=lambda rep: asdict(rep.results[0].winner),
        candidate_patch=lambda _s, cfg: asdict(cfg),
        prepare=_prepare_nv_score,
        coarse_anchor_only=False,
    )
)

RADIX = register_stage(
    StageDefinition[str, nv_tuning.NvidiaRadixConfig](
        stage_id="sparse_indexer.radix",
        backends=("cuda",),
        description=(
            "Tune NVIDIA radix top-k cutoffs, SM split multipliers, fused decode score+hist "
            "block size/waves, histogram bits, and parallel stage warps."
        ),
        tuning=nv_tuning,
        patch_field="radix",
        shapes=("radix",),
        space=(
            CandidateFamily(
                nv_tuning.NvidiaRadixConfig,
                axes={
                    "small_rows_single_tile_max_k": (4096, 8192),
                    "small_rows_block_n": (1024, 2048),
                    "split_ctas_per_sm": (4, 6, 8),
                    "fused_wave_mult": (1, 2, 4),
                    "fused_score_hist_block_k": Refine((64, 128), coarse=128),
                    (
                        "hist_warps",
                        "small_rows_filter_warps",
                        "finalize_warps_large",
                    ): Refine(
                        ((4, 4, 4), (4, 8, 8), (8, 4, 8), (8, 8, 8)),
                        coarse=(8, 8, 8),
                    ),
                    "hist_bits_large_topk": Refine((10, 11), coarse=11),
                },
            ),
        ),
        spill_key=lambda _s, c: (
            c.small_rows_single_tile_max_k,
            c.small_rows_block_n,
            c.fused_score_hist_block_k,
            c.hist_warps,
            c.small_rows_filter_warps,
            c.finalize_warps_large,
            c.hist_bits_large_topk,
        ),
        prod_cfg=lambda arch, _s: arch.radix,
        build_patch=lambda rep: asdict(rep.results[0].winner),
        candidate_patch=lambda _s, cfg: asdict(cfg),
        prepare=_prepare_nv_radix,
        coarse_anchor_only=False,
    )
)

USE_PDL = register_stage(
    StageDefinition[str, bool](
        stage_id="sparse_indexer.use_pdl",
        backends=("cuda",),
        description=(
            "Tune NVIDIA Programmatic Dependent Launch (PDL) overlap across "
            "small-row decode and MTP sparse indexer pipelines."
        ),
        tuning=nv_tuning,
        patch_field="use_pdl",
        shapes=("use_pdl",),
        space=(
            FixedCandidate(False, reason="standard launch (PDL disabled)"),
            FixedCandidate(
                True,
                reason="PDL overlap across quantize/zero_hist -> score -> radix stages",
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

__all__ = ["RADIX", "SCORE", "USE_PDL"]
