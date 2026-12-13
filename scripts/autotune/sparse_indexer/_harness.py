"""Shared GPU workload harnesses, exact top-k parity checks, and spill probes."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._sparse_indexer.contracts import SparseIndexerBackend
from piper_kernels.attention._sparse_indexer.dispatch import sparse_indexer_topk_dispatch

from ..engine import StageHarness, triton_spills


@dataclass(frozen=True, slots=True)
class SparseIndexerWorkloadSpec:
    """Declarative shape and dtype spec for one ``sparse_indexer_topk`` benchmark workload."""

    batch: int
    seq_q: int
    k_blocks: int
    h_idx: int
    d_idx: int
    top_k: int
    k_group: int = 4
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
    k_group: int
    scale: float
    query_offset_scalar: int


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
        k_group=spec.k_group,
        scale=float(spec.d_idx) ** -0.5,
        query_offset_scalar=spec.k_blocks * spec.k_group,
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
        k_group=fix.k_group,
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


def build_sparse_indexer_stage_harness[CfgT](
    dev: torch.device,
    target: AcceleratorTarget,
    *,
    workloads: Sequence[SparseIndexerWorkloadSpec],
    spill_pairs: (
        Sequence[tuple[object, Sequence[SparseIndexerWorkloadSpec]]]
        | Callable[[CfgT], Sequence[tuple[object, Sequence[SparseIndexerWorkloadSpec]]]]
    ),
    make_be: Callable[[CfgT], SparseIndexerBackend],
    seed_base: int = 100,
) -> StageHarness[str, CfgT]:
    """Build a Model C harness running ``workloads`` and probing ``spill_pairs``."""
    is_amd = target.is_amd_hip

    @cache
    def _spill_fixture(spec: SparseIndexerWorkloadSpec) -> SparseIndexerFixture:
        return make_sparse_indexer_fixture(
            dev,
            spec,
            seed=seed_base + 500 + spec.seq_q + spec.k_blocks + spec.h_idx + spec.d_idx,
        )

    def spills(_shape: str, cfg: CfgT) -> int:
        be = make_be(cfg)
        pairs = spill_pairs(cfg) if callable(spill_pairs) else spill_pairs
        worst = 0
        for kernel, specs in pairs:
            probes: list[Callable[[], object]] = []
            for spec in specs:
                fix = _spill_fixture(spec)
                probes.append(lambda _fix=fix, _be=be: run_sparse_indexer_fixture(_fix, _be))
            worst = max(worst, triton_spills(kernel, probes, include_amd_sgpr=is_amd))
        return worst

    def runners(_shape: str) -> list[Callable[[CfgT], torch.Tensor]]:
        out: list[Callable[[CfgT], torch.Tensor]] = []
        for idx, spec in enumerate(workloads):
            fix = make_sparse_indexer_fixture(dev, spec, seed=seed_base + idx)

            def _make_runner(f: SparseIndexerFixture = fix) -> Callable[[CfgT], torch.Tensor]:
                return lambda cfg, _f=f: run_sparse_indexer_fixture(_f, make_be(cfg))

            out.append(_make_runner())
        return out

    return StageHarness(runners=runners, spills=spills, check=exact_topk_parity)


__all__ = [
    "SparseIndexerFixture",
    "SparseIndexerWorkloadSpec",
    "build_sparse_indexer_stage_harness",
    "exact_topk_parity",
    "make_sparse_indexer_fixture",
    "run_sparse_indexer_fixture",
]
