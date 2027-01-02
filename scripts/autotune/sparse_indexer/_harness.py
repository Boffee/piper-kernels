"""Shared V2 GPU workload harnesses, exact top-k parity checks, and spill probes."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache, partial
from types import ModuleType
from typing import Any

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning import BlockConfig, TileConfig, TraitValue
from piper_kernels.attention._sparse_indexer.contracts import SparseIndexerBackend
from piper_kernels.attention._sparse_indexer.dispatch import sparse_indexer_topk_dispatch
from piper_kernels.attention._sparse_indexer.kernels import (
    sparse_indexer_radix_filter_kernel,
    sparse_indexer_radix_finalize_kernel,
    sparse_indexer_radix_hist_kernel,
    sparse_indexer_score_hist_kernel,
    sparse_indexer_score_kernel,
)

from .._v2 import (
    prepare_fixed_field,
    prepare_trait_field,
    register_fixed_stage,
    register_trait_stage,
)
from ..engine import (
    StageDefinition,
    StageHarness,
    all_launched_spills,
    build_workload_stage_harness,
)


@dataclass(frozen=True, slots=True)
class SparseIndexerWorkloadSpec:
    """Declarative shape and dtype spec for one ``sparse_indexer_topk`` benchmark workload."""

    batch: int
    seq_q: int
    k_blocks: int
    h_idx: int
    d_idx: int
    top_k: int
    block_tokens: int = 4
    is_int8: bool = False
    is_fp32: bool = False
    has_weights: bool = True


@dataclass(frozen=True, slots=True)
class SparseIndexerFixture:
    """Deterministic synthetic tensors for ``sparse_indexer_topk_dispatch`` benchmarking."""

    query: torch.Tensor
    key: torch.Tensor
    key_scales: torch.Tensor | None
    head_weights: torch.Tensor | None
    top_k: int
    block_tokens: int
    scale: float
    query_offset_scalar: int


SCORE_WORKLOADS_BY_DTYPE: dict[str, tuple[SparseIndexerWorkloadSpec, ...]] = {
    "int8": (
        SparseIndexerWorkloadSpec(
            batch=1, seq_q=16, k_blocks=4096, h_idx=16, d_idx=128, top_k=64, is_int8=True
        ),
        SparseIndexerWorkloadSpec(
            batch=1, seq_q=16, k_blocks=4096, h_idx=16, d_idx=256, top_k=64, is_int8=True
        ),
        SparseIndexerWorkloadSpec(
            batch=1, seq_q=32, k_blocks=1024, h_idx=64, d_idx=128, top_k=64, is_int8=True
        ),
        SparseIndexerWorkloadSpec(
            batch=1, seq_q=64, k_blocks=16384, h_idx=4, d_idx=128, top_k=256, is_int8=True
        ),
        SparseIndexerWorkloadSpec(
            batch=1, seq_q=64, k_blocks=16384, h_idx=64, d_idx=128, top_k=256, is_int8=True
        ),
        SparseIndexerWorkloadSpec(
            batch=64, seq_q=4, k_blocks=4096, h_idx=4, d_idx=128, top_k=512, is_int8=True
        ),
        SparseIndexerWorkloadSpec(
            batch=16, seq_q=6, k_blocks=16384, h_idx=16, d_idx=128, top_k=2048, is_int8=True
        ),
    ),
    "bfloat16": (
        SparseIndexerWorkloadSpec(batch=1, seq_q=16, k_blocks=4096, h_idx=4, d_idx=128, top_k=64),
        SparseIndexerWorkloadSpec(batch=1, seq_q=64, k_blocks=16384, h_idx=4, d_idx=128, top_k=256),
        SparseIndexerWorkloadSpec(batch=1, seq_q=16, k_blocks=4096, h_idx=32, d_idx=128, top_k=64),
        SparseIndexerWorkloadSpec(batch=16, seq_q=4, k_blocks=4096, h_idx=4, d_idx=128, top_k=256),
    ),
    "float32": (
        SparseIndexerWorkloadSpec(
            batch=1, seq_q=16, k_blocks=1024, h_idx=4, d_idx=64, top_k=64, is_fp32=True
        ),
        SparseIndexerWorkloadSpec(
            batch=1, seq_q=16, k_blocks=4096, h_idx=4, d_idx=128, top_k=64, is_fp32=True
        ),
    ),
}

SCORE_HIST_WORKLOADS_BY_HEAD_DIM: dict[int, tuple[SparseIndexerWorkloadSpec, ...]] = {
    128: (
        SparseIndexerWorkloadSpec(
            batch=1, seq_q=1, k_blocks=32768, h_idx=4, d_idx=128, top_k=256, is_int8=True
        ),
        SparseIndexerWorkloadSpec(
            batch=1, seq_q=1, k_blocks=131072, h_idx=16, d_idx=64, top_k=2048, is_int8=True
        ),
        SparseIndexerWorkloadSpec(
            batch=1, seq_q=1, k_blocks=32768, h_idx=64, d_idx=128, top_k=512, is_int8=True
        ),
        SparseIndexerWorkloadSpec(
            batch=64, seq_q=1, k_blocks=4096, h_idx=4, d_idx=128, top_k=512, is_int8=True
        ),
    ),
    256: (
        SparseIndexerWorkloadSpec(
            batch=1, seq_q=1, k_blocks=32768, h_idx=4, d_idx=256, top_k=256, is_int8=True
        ),
        SparseIndexerWorkloadSpec(
            batch=1, seq_q=1, k_blocks=131072, h_idx=16, d_idx=256, top_k=2048, is_int8=True
        ),
        SparseIndexerWorkloadSpec(
            batch=1, seq_q=1, k_blocks=32768, h_idx=64, d_idx=256, top_k=512, is_int8=True
        ),
        SparseIndexerWorkloadSpec(
            batch=16, seq_q=1, k_blocks=32768, h_idx=4, d_idx=256, top_k=512, is_int8=True
        ),
    ),
}

RADIX_SCAN_WORKLOADS: tuple[SparseIndexerWorkloadSpec, ...] = (
    SparseIndexerWorkloadSpec(
        batch=1, seq_q=1, k_blocks=32768, h_idx=4, d_idx=128, top_k=256, is_int8=True
    ),
    SparseIndexerWorkloadSpec(
        batch=1, seq_q=1, k_blocks=131072, h_idx=16, d_idx=64, top_k=2048, is_int8=True
    ),
    SparseIndexerWorkloadSpec(
        batch=1, seq_q=32, k_blocks=131072, h_idx=4, d_idx=128, top_k=256, is_int8=False
    ),
    SparseIndexerWorkloadSpec(
        batch=1, seq_q=64, k_blocks=131072, h_idx=4, d_idx=128, top_k=2048, is_int8=True
    ),
    SparseIndexerWorkloadSpec(
        batch=16, seq_q=4, k_blocks=32768, h_idx=4, d_idx=128, top_k=512, is_int8=True
    ),
    SparseIndexerWorkloadSpec(
        batch=16, seq_q=4, k_blocks=32768, h_idx=16, d_idx=128, top_k=2048, is_int8=True
    ),
)

RADIX_FINALIZE_WORKLOADS_BY_REG_CAP: dict[int, tuple[SparseIndexerWorkloadSpec, ...]] = {
    2048: (
        SparseIndexerWorkloadSpec(
            batch=1, seq_q=1, k_blocks=32768, h_idx=4, d_idx=128, top_k=256, is_int8=True
        ),
        SparseIndexerWorkloadSpec(
            batch=1, seq_q=32, k_blocks=131072, h_idx=4, d_idx=128, top_k=256, is_int8=False
        ),
        SparseIndexerWorkloadSpec(
            batch=16, seq_q=4, k_blocks=32768, h_idx=4, d_idx=128, top_k=512, is_int8=True
        ),
    ),
    4096: (
        SparseIndexerWorkloadSpec(
            batch=1, seq_q=1, k_blocks=131072, h_idx=16, d_idx=64, top_k=2048, is_int8=True
        ),
        SparseIndexerWorkloadSpec(
            batch=1, seq_q=64, k_blocks=131072, h_idx=4, d_idx=128, top_k=2048, is_int8=True
        ),
        SparseIndexerWorkloadSpec(
            batch=16, seq_q=4, k_blocks=32768, h_idx=16, d_idx=128, top_k=2048, is_int8=True
        ),
    ),
}


def exact_topk_parity(ref: torch.Tensor, out: torch.Tensor) -> bool:
    """Verify bit-exact top-k block IDs, counts, ascending order, and tie-determinism."""
    return out.dtype == ref.dtype and out.shape == ref.shape and bool(torch.equal(ref, out))


def make_sparse_indexer_fixture(
    dev: torch.device,
    spec: SparseIndexerWorkloadSpec,
    *,
    seed: int,
) -> SparseIndexerFixture:
    """Allocate deterministic synthetic sparse indexer tensors (with exact ties) on ``dev``."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    q_dtype = torch.float32 if spec.is_fp32 else torch.bfloat16
    query = torch.randn(
        (spec.batch, spec.seq_q, spec.h_idx, spec.d_idx),
        generator=gen,
        dtype=q_dtype,
    ).to(dev)
    if spec.is_int8:
        key_cpu = torch.randint(
            -127,
            128,
            (spec.batch, spec.k_blocks, spec.d_idx),
            generator=gen,
            dtype=torch.int8,
        )
        scales_cpu = (
            torch.rand((spec.batch, spec.k_blocks), generator=gen, dtype=torch.float32) * 0.05
            + 0.005
        )
        if spec.k_blocks >= 4:
            # Duplicate two adjacent key blocks & scales to exercise exact tie-break determinism.
            key_cpu[:, 1, :].copy_(key_cpu[:, 0, :])
            scales_cpu[:, 1].copy_(scales_cpu[:, 0])
        key = key_cpu.to(dev)
        key_scales: torch.Tensor | None = scales_cpu.to(dev)
    else:
        key_cpu = torch.randn(
            (spec.batch, spec.k_blocks, spec.d_idx),
            generator=gen,
            dtype=q_dtype,
        )
        if spec.k_blocks >= 4:
            key_cpu[:, 1, :].copy_(key_cpu[:, 0, :])
        key = key_cpu.to(dev)
        key_scales = None

    head_weights = (
        torch.randn(
            (spec.batch, spec.seq_q, spec.h_idx),
            generator=gen,
            dtype=torch.float32,
        ).to(dev)
        if spec.has_weights
        else None
    )
    return SparseIndexerFixture(
        query=query,
        key=key,
        key_scales=key_scales,
        head_weights=head_weights,
        top_k=spec.top_k,
        block_tokens=spec.block_tokens,
        scale=float(spec.d_idx) ** -0.5,
        query_offset_scalar=spec.k_blocks * spec.block_tokens,
    )


def run_sparse_indexer_fixture(
    fix: SparseIndexerFixture,
    backend: SparseIndexerBackend,
) -> torch.Tensor:
    """Execute ``sparse_indexer_topk_dispatch`` with ``backend`` and pack ``(ids, counts)``."""
    ids, counts, _, _ = sparse_indexer_topk_dispatch(
        fix.query,
        fix.key,
        fix.top_k,
        head_weights=fix.head_weights,
        block_tokens=fix.block_tokens,
        scale=fix.scale,
        window_left=-1,
        eff_right=0,
        query_offsets=None,
        query_offset_scalar=fix.query_offset_scalar,
        num_key_blocks=None,
        return_open_tail=False,
        key_scales=fix.key_scales,
        backend=backend,
    )
    return torch.cat((ids.reshape(-1), counts.reshape(-1)))


def _build_trait_harness[CfgT: (BlockConfig, TileConfig)](
    dev: torch.device,
    target: AcceleratorTarget,
    make_be: Callable[[tuple[TraitValue, ...], CfgT], SparseIndexerBackend],
    *,
    specs_for_key: Callable[[tuple[TraitValue, ...]], Sequence[SparseIndexerWorkloadSpec]],
    spill_kernels: tuple[object, ...],
    seed_base: int,
) -> StageHarness[tuple[TraitValue, ...], CfgT]:
    @cache
    def _fixtures(key: tuple[TraitValue, ...]) -> tuple[SparseIndexerFixture, ...]:
        return tuple(
            make_sparse_indexer_fixture(dev, spec, seed=seed_base + idx * 17 + spec.k_blocks)
            for idx, spec in enumerate(specs_for_key(key))
        )

    def spills(key: tuple[TraitValue, ...], cfg: CfgT) -> int:
        be = make_be(key, cfg)
        return all_launched_spills(
            target,
            [partial(run_sparse_indexer_fixture, fix, be) for fix in _fixtures(key)],
            kernels=spill_kernels,
        )

    def _run(fix: SparseIndexerFixture, key: tuple[TraitValue, ...], cfg: CfgT) -> torch.Tensor:
        return run_sparse_indexer_fixture(fix, make_be(key, cfg))

    def runners(key: tuple[TraitValue, ...]) -> list[Callable[[CfgT], torch.Tensor]]:
        return [partial(_run, fix, key) for fix in _fixtures(key)]

    return StageHarness(runners=runners, spills=spills, check=exact_topk_parity)


def register_shared_stages(
    *,
    backends: tuple[str, ...],
    tuning: ModuleType,
    make_backend: Callable[[Any], SparseIndexerBackend],
    vendor_label: str,
) -> tuple[
    StageDefinition[tuple[TraitValue, ...], TileConfig],
    StageDefinition[tuple[TraitValue, ...], BlockConfig],
    StageDefinition[str, BlockConfig],
    StageDefinition[tuple[TraitValue, ...], BlockConfig],
]:
    """Register the 4 V2 ``sparse_indexer`` autotune stages for one accelerator backend."""
    return (
        register_trait_stage(
            stage_id="sparse_indexer.score",
            backends=backends,
            description=(
                f"Tune {vendor_label} sparse_indexer score TraitTable[TileConfig] across "
                "INT8, BF16, and FP32 prefill workloads."
            ),
            tuning=tuning,
            stage_field="score",
            prepare=prepare_trait_field(
                tuning=tuning,
                make_backend=make_backend,
                stage_field="score",
                build_harness=lambda dev, tgt, make_be: _build_trait_harness(
                    dev,
                    tgt,
                    make_be,
                    specs_for_key=lambda key: SCORE_WORKLOADS_BY_DTYPE[str(key[0])],
                    spill_kernels=(sparse_indexer_score_kernel,),
                    seed_base=100,
                ),
            ),
        ),
        register_trait_stage(
            stage_id="sparse_indexer.score_hist",
            backends=backends,
            description=(
                f"Tune {vendor_label} fused decode score+hist TraitTable[BlockConfig] "
                "across head_dim<=128 (1-chunk) and head_dim<=256 (4-chunk) workloads."
            ),
            tuning=tuning,
            stage_field="score_hist",
            prepare=prepare_trait_field(
                tuning=tuning,
                make_backend=make_backend,
                stage_field="score_hist",
                build_harness=lambda dev, tgt, make_be: _build_trait_harness(
                    dev,
                    tgt,
                    make_be,
                    specs_for_key=lambda key: SCORE_HIST_WORKLOADS_BY_HEAD_DIM[int(key[0])],
                    spill_kernels=(sparse_indexer_score_hist_kernel,),
                    seed_base=200,
                ),
            ),
        ),
        register_fixed_stage(
            stage_id="sparse_indexer.radix_scan",
            backends=backends,
            description=(
                f"Tune {vendor_label} parallel LDS-atomic radix hist+filter BlockConfig "
                "across decode and prefill workloads."
            ),
            tuning=tuning,
            stage_field="radix_scan",
            prepare=prepare_fixed_field(
                tuning=tuning,
                make_backend=make_backend,
                stage_field="radix_scan",
                build_harness=lambda dev, tgt, make_be: build_workload_stage_harness(
                    tgt,
                    workloads=RADIX_SCAN_WORKLOADS,
                    spill_workloads=RADIX_SCAN_WORKLOADS,
                    make_be=make_be,
                    make_fixture=lambda spec, seed: make_sparse_indexer_fixture(
                        dev, spec, seed=seed
                    ),
                    run_fixture=run_sparse_indexer_fixture,
                    seed_base=300,
                    check=exact_topk_parity,
                    spill_kernels=(
                        sparse_indexer_radix_hist_kernel,
                        sparse_indexer_radix_filter_kernel,
                    ),
                ),
            ),
        ),
        register_trait_stage(
            stage_id="sparse_indexer.radix_finalize",
            backends=backends,
            description=(
                f"Tune {vendor_label} parallel radix finalize TraitTable[BlockConfig] "
                "across reg_cap=2048 (top_k<=512) and reg_cap=4096 (top_k>512) tiers."
            ),
            tuning=tuning,
            stage_field="radix_finalize",
            prepare=prepare_trait_field(
                tuning=tuning,
                make_backend=make_backend,
                stage_field="radix_finalize",
                build_harness=lambda dev, tgt, make_be: _build_trait_harness(
                    dev,
                    tgt,
                    make_be,
                    specs_for_key=lambda key: RADIX_FINALIZE_WORKLOADS_BY_REG_CAP[int(key[0])],
                    spill_kernels=(sparse_indexer_radix_finalize_kernel,),
                    seed_base=400,
                ),
            ),
        ),
    )


__all__ = [
    "RADIX_FINALIZE_WORKLOADS_BY_REG_CAP",
    "RADIX_SCAN_WORKLOADS",
    "SCORE_HIST_WORKLOADS_BY_HEAD_DIM",
    "SCORE_WORKLOADS_BY_DTYPE",
    "SparseIndexerFixture",
    "SparseIndexerWorkloadSpec",
    "exact_topk_parity",
    "make_sparse_indexer_fixture",
    "register_shared_stages",
    "run_sparse_indexer_fixture",
]
