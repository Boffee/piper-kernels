"""Shared GPU workload harnesses, reference parity checks, and spill probes for Sparse Piper."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._sparse_piper._budget import (
    _normalize_head_keep_ratios,
    _resolve_route_layout,
    _ResolvedRouteLayout,
)
from piper_kernels.attention._sparse_piper._routing import routing_scores
from piper_kernels.attention._sparse_piper.contracts import (
    MINMAX_ROUTING,
    SparsePiperBackend,
)
from piper_kernels.attention._sparse_piper.dispatch import run_sparse_piper_attention
from piper_kernels.attention._sparse_piper.reference import reference_sparse_piper_attention

from ..engine import StageHarness, triton_spills

_BLOCK_ROWS = 64
_REF_PARITY_MAX_SEQ = 512


@dataclass(frozen=True, slots=True)
class MinmaxScoreFixture:
    """Deterministic FP32 D128 min/max summary tensors for score-kernel benchmarking."""

    query_summary: torch.Tensor
    key_primary: torch.Tensor
    key_aux: torch.Tensor
    score_scale: float | None = None


@dataclass(frozen=True, slots=True)
class AttentionWorkloadSpec:
    """Declarative shape and routing spec for one Sparse Piper attention benchmark."""

    batch: int
    heads: int
    kv_heads: int
    seq: int
    head_dim: int
    keep_ratio: float
    routing_mode: int = MINMAX_ROUTING


@dataclass(frozen=True, slots=True)
class AttentionFixture:
    """Deterministic BF16 Q/K/V tensors and resolved route layout on target device."""

    query: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    layout: _ResolvedRouteLayout
    sparse_key_blocks: int
    scale: float
    routing_mode: int
    keep_ratios: tuple[float, ...]


def make_minmax_score_fixture(
    dev: torch.device,
    query_blocks: int,
    *,
    key_blocks: int = 256,
    heads: int = 4,
    kv_heads: int = 2,
    seed: int = 100,
) -> MinmaxScoreFixture:
    """Allocate deterministic FP32 D128 min/max block summaries on ``dev``."""
    gen = torch.Generator(device="cpu").manual_seed(seed + query_blocks)
    query_summary = torch.randn(
        (1, heads, query_blocks, 128), generator=gen, dtype=torch.float32
    ).to(dev)
    key_primary = torch.randn(
        (1, kv_heads, key_blocks, 128), generator=gen, dtype=torch.float32
    ).to(dev)
    key_aux = torch.randn((1, kv_heads, key_blocks, 128), generator=gen, dtype=torch.float32).to(
        dev
    )
    return MinmaxScoreFixture(
        query_summary=query_summary,
        key_primary=key_primary,
        key_aux=key_aux,
        score_scale=128.0**-0.5,
    )


def run_minmax_score_fixture(
    fix: MinmaxScoreFixture,
    backend: SparsePiperBackend,
) -> torch.Tensor:
    """Run min/max routing-score contraction through ``backend``."""
    return routing_scores(
        fix.query_summary,
        fix.key_primary,
        fix.key_aux,
        MINMAX_ROUTING,
        score_scale=fix.score_scale,
        backend=backend,
    )


def minmax_score_parity(ref: torch.Tensor, out: torch.Tensor) -> bool:
    """Verify FP32 IEEE score parity across tile configurations."""
    return (
        out.dtype == ref.dtype
        and out.shape == ref.shape
        and bool(torch.isfinite(out).all())
        and bool(torch.allclose(out, ref, atol=1e-5, rtol=1e-5))
    )


def make_attention_fixture(
    dev: torch.device,
    spec: AttentionWorkloadSpec,
    *,
    seed: int = 200,
) -> AttentionFixture:
    """Allocate deterministic BF16 Q/K/V tensors and resolved route layout on ``dev``."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    query = torch.randn(
        (spec.batch, spec.seq, spec.heads, spec.head_dim),
        generator=gen,
        dtype=torch.bfloat16,
    ).to(dev)
    key = torch.randn(
        (spec.batch, spec.seq, spec.kv_heads, spec.head_dim),
        generator=gen,
        dtype=torch.bfloat16,
    ).to(dev)
    value = torch.randn(
        (spec.batch, spec.seq, spec.kv_heads, spec.head_dim),
        generator=gen,
        dtype=torch.bfloat16,
    ).to(dev)
    sparse_key_blocks = spec.seq // _BLOCK_ROWS
    ratios = (spec.keep_ratio,) * spec.heads
    layout = _resolve_route_layout(_normalize_head_keep_ratios(ratios), sparse_key_blocks, dev)
    return AttentionFixture(
        query=query,
        key=key,
        value=value,
        layout=layout,
        sparse_key_blocks=sparse_key_blocks,
        scale=float(spec.head_dim) ** -0.5,
        routing_mode=spec.routing_mode,
        keep_ratios=ratios,
    )


def run_attention_fixture(
    fix: AttentionFixture,
    backend: SparsePiperBackend,
) -> torch.Tensor:
    """Execute full Sparse Piper attention with an injected ``backend``."""
    return run_sparse_piper_attention(
        fix.query,
        fix.key,
        fix.value,
        fix.layout,
        sparse_key_blocks=fix.sparse_key_blocks,
        sparse_query_blocks=None,
        scale=fix.scale,
        routing_mode=fix.routing_mode,
        block_lengths=None,
        backend=backend,
    )


def compute_reference_attention(fix: AttentionFixture) -> torch.Tensor:
    """Evaluate the portable PyTorch reference for ``fix``."""
    return reference_sparse_piper_attention(
        fix.query,
        fix.key,
        fix.value,
        sparse_key_blocks=fix.sparse_key_blocks,
        scale=fix.scale,
        head_keep_ratios=fix.keep_ratios,
        routing="minmax" if fix.routing_mode == MINMAX_ROUTING else "mean",
    )


def attention_output_parity(ref: torch.Tensor, out: torch.Tensor) -> bool:
    """Verify shape, dtype, finiteness, and close numerical parity against ``ref``."""
    if out.dtype != ref.dtype or out.shape != ref.shape or not bool(torch.isfinite(out).all()):
        return False
    ref_f = ref.float()
    out_f = out.float()
    rel = (out_f - ref_f).norm() / ref_f.norm().clamp_min(1e-30)
    return bool(rel <= 0.02 and torch.allclose(out_f, ref_f, atol=5e-2, rtol=5e-2))


def build_minmax_score_harness[CfgT](
    dev: torch.device,
    target: AcceleratorTarget,
    *,
    kernel: object,
    make_be: Callable[[CfgT], SparsePiperBackend],
    seed_base: int = 100,
) -> StageHarness[int, CfgT]:
    """Build a Model C harness for the ``minmax_score`` stage."""
    is_amd = target.is_amd_hip

    @cache
    def _fixture(query_blocks: int) -> MinmaxScoreFixture:
        return make_minmax_score_fixture(dev, query_blocks, seed=seed_base)

    def spills(query_blocks: int, cfg: CfgT) -> int:
        if cfg is None:
            return 0
        fix = _fixture(query_blocks)
        be = make_be(cfg)
        return triton_spills(
            kernel,
            (lambda _fix=fix, _be=be: run_minmax_score_fixture(_fix, _be),),
            include_amd_sgpr=is_amd,
        )

    def runners(query_blocks: int) -> Callable[[CfgT], torch.Tensor]:
        fix = _fixture(query_blocks)
        return lambda cfg, _fix=fix: run_minmax_score_fixture(_fix, make_be(cfg))

    return StageHarness(runners=runners, spills=spills, check=minmax_score_parity)


def build_attention_harness[ShapeT, CfgT](
    dev: torch.device,
    target: AcceleratorTarget,
    *,
    workloads_for_shape: Callable[[ShapeT], Sequence[AttentionWorkloadSpec]],
    spill_pairs: Sequence[tuple[object, Callable[[ShapeT], Sequence[AttentionWorkloadSpec]]]],
    make_be: Callable[[CfgT], SparsePiperBackend],
    seed_base: int = 200,
) -> StageHarness[ShapeT, CfgT]:
    """Build a Model C harness for attention or prep with reference parity and spill probes."""
    is_amd = target.is_amd_hip

    @cache
    def _fixture(spec: AttentionWorkloadSpec) -> AttentionFixture:
        return make_attention_fixture(
            dev,
            spec,
            seed=seed_base + spec.seq + spec.head_dim + int(spec.keep_ratio * 100),
        )

    @cache
    def _reference_for(head_dim: int, keep_ratio: float) -> tuple[AttentionFixture, torch.Tensor]:
        ref_spec = AttentionWorkloadSpec(
            batch=1,
            heads=2,
            kv_heads=1,
            seq=256,
            head_dim=head_dim,
            keep_ratio=keep_ratio,
        )
        ref_fix = make_attention_fixture(dev, ref_spec, seed=seed_base + 900 + head_dim)
        return ref_fix, compute_reference_attention(ref_fix)

    def spills(shape: ShapeT, cfg: CfgT) -> int:
        be = make_be(cfg)
        worst = 0
        for kernel, spec_fn in spill_pairs:
            specs = spec_fn(shape)
            probes: list[Callable[[], object]] = []
            for spec in specs:
                fix = _fixture(spec)
                probes.append(lambda _fix=fix, _be=be: run_attention_fixture(_fix, _be))
            worst = max(worst, triton_spills(kernel, probes, include_amd_sgpr=is_amd))
        return worst

    def runners(shape: ShapeT) -> list[Callable[[CfgT], torch.Tensor]]:
        specs = workloads_for_shape(shape)
        out: list[Callable[[CfgT], torch.Tensor]] = []
        for spec in specs:
            fix = _fixture(spec)
            ref_pair = (
                _reference_for(spec.head_dim, spec.keep_ratio)
                if spec.seq <= _REF_PARITY_MAX_SEQ
                else None
            )

            def _run(
                cfg: CfgT,
                _fix: AttentionFixture = fix,
                _ref_pair: tuple[AttentionFixture, torch.Tensor] | None = ref_pair,
            ) -> torch.Tensor:
                be = make_be(cfg)
                result = run_attention_fixture(_fix, be)
                if _ref_pair is not None:
                    ref_fix, ref_out = _ref_pair
                    check_out = run_attention_fixture(ref_fix, be)
                    if not attention_output_parity(ref_out, check_out):
                        raise RuntimeError(
                            "candidate failed reference_sparse_piper_attention parity"
                        )
                return result

            out.append(_run)
        return out

    return StageHarness(runners=runners, spills=spills, check=attention_output_parity)


__all__ = [
    "AttentionFixture",
    "AttentionWorkloadSpec",
    "MinmaxScoreFixture",
    "attention_output_parity",
    "build_attention_harness",
    "build_minmax_score_harness",
    "compute_reference_attention",
    "make_attention_fixture",
    "make_minmax_score_fixture",
    "minmax_score_parity",
    "run_attention_fixture",
    "run_minmax_score_fixture",
]
