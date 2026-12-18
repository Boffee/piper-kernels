"""Shared GPU workload harnesses, reference parity checks, and spill probes for Piper Attention."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache
from typing import Any, Protocol

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._piper._budget import (
    _normalize_head_keep_ratios,
    _resolve_route_layout,
    _ResolvedRouteLayout,
)
from piper_kernels.attention._piper._routing import (
    packed_routes_from_sequences,
    routing_scores,
)
from piper_kernels.attention._piper._tuning import (
    MinmaxScoreConfig,
    MinmaxScoreRule,
    MinmaxScoreTuning,
    match_minmax_score_config,
)
from piper_kernels.attention._piper.contracts import (
    MINMAX_ROUTING,
    AttentionInputs,
    DenseLaunchInputs,
    PreparedContextOperands,
    PreparedQueryOperands,
    SparsePiperBackend,
    WindowMode,
)
from piper_kernels.attention._piper.dispatch import run_sparse_piper_attention
from piper_kernels.attention._piper.reference import (
    reference_piper_attention,
    reference_sparse_piper_attention,
)

from ..engine import (
    SpaceEntry,
    StageDefinition,
    StageHarness,
    StageReport,
    VendorPlugin,
    all_launched_spills,
    build_workload_stage_harness,
    collapse_runs,
    register_stage,
)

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
    """Declarative shape and routing/window spec for one Unified-K64 Piper Attention benchmark."""

    batch: int
    heads: int
    kv_heads: int
    seq: int
    head_dim: int
    keep_ratio: float
    routing_mode: int = MINMAX_ROUTING
    has_coarse_residual: bool = False
    dense_query_suffix_blocks: int = 0
    window_mode: WindowMode | None = None
    return_lse: bool = False

    def attention_inputs(self) -> AttentionInputs:
        """Return the exact planner ``AttentionInputs`` exercised by this workload."""
        return AttentionInputs(head_dim=self.head_dim)


@dataclass(frozen=True, slots=True)
class AttentionFixture:
    """Deterministic BF16 Q/K/V tensors and resolved route layout on target device."""

    query: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    layout: _ResolvedRouteLayout
    sparse_key_blocks: int
    sparse_query_blocks: int | None
    scale: float
    routing_mode: int
    keep_ratios: tuple[float, ...]
    window_mode: WindowMode | None = None
    return_lse: bool = False


@dataclass(frozen=True, slots=True)
class PreparedAttentionFixture:
    """Pre-quantized Q/K/V operands, routes/window, and reusable output for pure-kernel timing."""

    spec: AttentionWorkloadSpec
    context: PreparedContextOperands
    query: PreparedQueryOperands
    output_bshd: torch.Tensor
    coarse_output: torch.Tensor | None
    coarse_gate: torch.Tensor | None
    attention_inputs: AttentionInputs
    dense: DenseLaunchInputs | None = None
    raw_fixture: AttentionFixture | None = None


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
    sparse_query_blocks = (
        sparse_key_blocks - spec.dense_query_suffix_blocks
        if spec.dense_query_suffix_blocks > 0
        else None
    )
    ratios = (spec.keep_ratio,) * spec.heads
    layout = _resolve_route_layout(_normalize_head_keep_ratios(ratios), sparse_key_blocks, dev)
    return AttentionFixture(
        query=query,
        key=key,
        value=value,
        layout=layout,
        sparse_key_blocks=sparse_key_blocks,
        sparse_query_blocks=sparse_query_blocks,
        scale=float(spec.head_dim) ** -0.5,
        routing_mode=spec.routing_mode,
        keep_ratios=ratios,
        window_mode=spec.window_mode,
        return_lse=spec.return_lse,
    )


def make_prepared_attention_fixture(
    dev: torch.device,
    spec: AttentionWorkloadSpec,
    *,
    base_backend: SparsePiperBackend,
    seed: int = 200,
) -> PreparedAttentionFixture:
    """Pre-prepare quantized Q/K/V, routes/window, and optional coarse residual outside timing."""
    raw_fix = make_attention_fixture(dev, spec, seed=seed)
    attn_inputs = spec.attention_inputs()
    query_blocks = (spec.seq + _BLOCK_ROWS - 1) // _BLOCK_ROWS
    query_bhsd = raw_fix.query.transpose(1, 2)
    key_bhsd = raw_fix.key.transpose(1, 2)
    value_bhsd = raw_fix.value.transpose(1, 2)

    dense_inputs: DenseLaunchInputs | None = None
    if spec.window_mode is not None:
        operands = base_backend.prepare(
            query_bhsd,
            raw_fix.scale,
            sparse_key_blocks=0,
            combined_key=key_bhsd,
            combined_value=value_bhsd,
            emit_summaries=False,
        )
        prepared = operands.as_dense(backend=base_backend)
        lse_bhsd = (
            torch.empty((spec.batch, spec.heads, spec.seq), dtype=torch.float32, device=dev)
            if spec.return_lse
            else None
        )
        dense_inputs = DenseLaunchInputs(
            lse=lse_bhsd,
            window_mode=spec.window_mode,
            window_left=None,
            window_right=0 if spec.window_mode == "causal" else None,
        )
    else:
        operands = base_backend.prepare(
            query_bhsd,
            raw_fix.scale,
            sparse_key_blocks=raw_fix.sparse_key_blocks,
            combined_key=key_bhsd,
            combined_value=value_bhsd,
            sparse_query_blocks=raw_fix.sparse_query_blocks,
            emit_summaries=False,
        )
        routes_tensor = packed_routes_from_sequences(
            query_bhsd,
            key_bhsd[:, :, : raw_fix.sparse_key_blocks * _BLOCK_ROWS],
            raw_fix.layout,
            spec.routing_mode,
            None,
            validate=False,
            backend=base_backend,
        ).indices
        prepared = operands.with_routes(
            routes_tensor,
            raw_fix.layout.head_keep_blocks,
            raw_fix.layout.route_head_offsets,
        )

    coarse_output: torch.Tensor | None = None
    coarse_gate: torch.Tensor | None = None
    if spec.has_coarse_residual:
        gen = torch.Generator(device="cpu").manual_seed(seed + 77)
        coarse_output = torch.randn(
            (spec.batch, spec.heads, query_blocks, spec.head_dim),
            generator=gen,
            dtype=torch.float32,
        ).to(dev)
        coarse_gate = torch.randn(
            (spec.batch, spec.seq, spec.heads, spec.head_dim),
            generator=gen,
            dtype=torch.bfloat16,
        ).to(dev)

    return PreparedAttentionFixture(
        spec=spec,
        context=prepared.context,
        query=prepared.query,
        output_bshd=torch.empty_like(raw_fix.query),
        coarse_output=coarse_output,
        coarse_gate=coarse_gate,
        attention_inputs=attn_inputs,
        dense=dense_inputs,
        raw_fixture=(
            raw_fix if (spec.seq <= _REF_PARITY_MAX_SEQ and not spec.has_coarse_residual) else None
        ),
    )


def launch_prepared_attention_fixture(
    fix: PreparedAttentionFixture,
    backend: SparsePiperBackend,
    target: AcceleratorTarget,
) -> torch.Tensor:
    """Launch the unified Piper attention kernel directly into ``fix.output_bshd``."""
    backend.launch_attention(
        fix.context,
        fix.query,
        fix.output_bshd.transpose(1, 2),
        coarse_output=fix.coarse_output,
        coarse_gate=fix.coarse_gate,
        dense=fix.dense,
        target=target,
    )
    return fix.output_bshd


def run_attention_fixture(
    fix: AttentionFixture,
    backend: SparsePiperBackend,
) -> torch.Tensor:
    """Execute full end-to-end Sparse Piper attention with an injected ``backend``."""
    return run_sparse_piper_attention(
        fix.query,
        fix.key,
        fix.value,
        fix.layout,
        sparse_key_blocks=fix.sparse_key_blocks,
        sparse_query_blocks=fix.sparse_query_blocks,
        scale=fix.scale,
        routing_mode=fix.routing_mode,
        block_lengths=None,
        backend=backend,
    )


def compute_reference_attention(fix: AttentionFixture) -> torch.Tensor:
    """Evaluate the portable PyTorch reference for ``fix``."""
    if fix.window_mode is not None:
        out = reference_piper_attention(
            fix.query,
            fix.key,
            fix.value,
            scale=fix.scale,
            is_causal=fix.window_mode == "causal",
        )
        assert isinstance(out, torch.Tensor)
        return out
    return reference_sparse_piper_attention(
        fix.query,
        fix.key,
        fix.value,
        sparse_key_blocks=fix.sparse_key_blocks,
        sparse_query_blocks=fix.sparse_query_blocks,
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


def _make_lazy_reference_checker[KeyT](
    raw_by_key: dict[KeyT, AttentionFixture],
    key_fn: Callable[[torch.Tensor], KeyT],
) -> Callable[[torch.Tensor, torch.Tensor], bool]:
    """Verify candidate parity against both production baseline and lazy PyTorch reference."""
    ref_cache: dict[KeyT, torch.Tensor] = {}

    def _check(prod_ref: torch.Tensor, cand_out: torch.Tensor) -> bool:
        if not attention_output_parity(prod_ref, cand_out):
            return False
        key = key_fn(cand_out)
        raw_fix = raw_by_key.get(key)
        if raw_fix is not None:
            ref_out = ref_cache.get(key)
            if ref_out is None:
                ref_out = compute_reference_attention(raw_fix)
                ref_cache[key] = ref_out
            if not attention_output_parity(ref_out, cand_out):
                return False
        return True

    return _check


def build_minmax_score_harness[CfgT](
    dev: torch.device,
    target: AcceleratorTarget,
    *,
    make_be: Callable[[CfgT], SparsePiperBackend],
    seed_base: int = 100,
) -> StageHarness[int, CfgT]:
    """Build a Model C harness for the ``minmax_score`` stage."""

    @cache
    def _fixture(query_blocks: int) -> MinmaxScoreFixture:
        return make_minmax_score_fixture(dev, query_blocks, seed=seed_base)

    def spills(query_blocks: int, cfg: CfgT) -> int:
        if cfg is None:
            return 0
        fix = _fixture(query_blocks)
        be = make_be(cfg)
        return all_launched_spills(
            target,
            lambda _fix=fix, _be=be: run_minmax_score_fixture(_fix, _be),
        )

    def runners(query_blocks: int) -> Callable[[CfgT], torch.Tensor]:
        fix = _fixture(query_blocks)
        return lambda cfg, _fix=fix: run_minmax_score_fixture(_fix, make_be(cfg))

    return StageHarness(runners=runners, spills=spills, check=minmax_score_parity)


def build_attention_harness[ShapeT, CfgT](
    dev: torch.device,
    target: AcceleratorTarget,
    *,
    base_backend: SparsePiperBackend,
    workloads_for_shape: Callable[[ShapeT], Sequence[AttentionWorkloadSpec]],
    make_be: Callable[[CfgT], SparsePiperBackend],
    seed_base: int = 200,
) -> StageHarness[ShapeT, CfgT]:
    """Build a Model C harness timing pre-prepared dense and sparse attention kernel launches."""
    raw_by_ptr: dict[int, AttentionFixture] = {}

    @cache
    def _fixture(spec: AttentionWorkloadSpec) -> PreparedAttentionFixture:
        return make_prepared_attention_fixture(
            dev,
            spec,
            base_backend=base_backend,
            seed=seed_base + spec.seq + spec.head_dim + int(spec.keep_ratio * 1000),
        )

    def spills(shape: ShapeT, cfg: CfgT) -> int:
        be = make_be(cfg)
        probes: list[Callable[[], object]] = [
            (lambda _fix=fix, _be=be: launch_prepared_attention_fixture(_fix, _be, target))
            for spec in workloads_for_shape(shape)
            for fix in (_fixture(spec),)
        ]
        return all_launched_spills(target, probes)

    def runners(shape: ShapeT) -> list[Callable[[CfgT], torch.Tensor]]:
        out: list[Callable[[CfgT], torch.Tensor]] = []
        for spec in workloads_for_shape(shape):
            fix = _fixture(spec)
            if fix.raw_fixture is not None:
                raw_by_ptr[fix.output_bshd.data_ptr()] = fix.raw_fixture

            def _run(cfg: CfgT, _fix: PreparedAttentionFixture = fix) -> torch.Tensor:
                return launch_prepared_attention_fixture(_fix, make_be(cfg), target)

            out.append(_run)
        return out

    return StageHarness(
        runners=runners,
        spills=spills,
        check=_make_lazy_reference_checker(raw_by_ptr, lambda t: t.data_ptr()),
    )


def build_prep_harness[CfgT](
    dev: torch.device,
    target: AcceleratorTarget,
    *,
    workloads: Sequence[AttentionWorkloadSpec],
    spill_workloads: (
        Sequence[AttentionWorkloadSpec] | Callable[[CfgT], Sequence[AttentionWorkloadSpec]]
    ),
    make_be: Callable[[CfgT], SparsePiperBackend],
    seed_base: int = 300,
) -> StageHarness[str, CfgT]:
    """Build a Model C harness timing end-to-end preparation + routing + attention."""
    raw_by_shape: dict[tuple[int, ...], AttentionFixture] = {}

    @cache
    def _fixture(spec: AttentionWorkloadSpec) -> AttentionFixture:
        fix = make_attention_fixture(
            dev,
            spec,
            seed=seed_base + spec.seq + spec.head_dim + int(spec.keep_ratio * 1000),
        )
        if spec.seq <= _REF_PARITY_MAX_SEQ:
            raw_by_shape[tuple(fix.query.shape)] = fix
        return fix

    return build_workload_stage_harness(
        target,
        workloads=workloads,
        spill_workloads=spill_workloads,
        make_be=make_be,
        make_fixture=lambda spec, _seed: _fixture(spec),
        run_fixture=run_attention_fixture,
        seed_base=seed_base,
        check=_make_lazy_reference_checker(raw_by_shape, lambda t: tuple(t.shape)),
    )


def _build_minmax_score_rules(
    rep: StageReport[int, MinmaxScoreConfig | None],
) -> tuple[MinmaxScoreRule, ...]:
    runs = collapse_runs([(r.shape, r.winner) for r in rep.results])
    return tuple(MinmaxScoreRule(max_query_blocks=bound, cfg=cfg) for bound, cfg in runs)


class _HasMinmaxScore(Protocol):
    @property
    def minmax_score(self) -> MinmaxScoreTuning: ...


def register_minmax_score_stage[ArchT: _HasMinmaxScore, BackendT: SparsePiperBackend](
    vendor: VendorPlugin[ArchT, BackendT],
    *,
    description: str,
    shapes: tuple[int, ...],
    space: tuple[SpaceEntry[Any], ...],
    seed_base: int,
    allow_none: bool = False,
) -> StageDefinition[int, MinmaxScoreConfig | None]:
    """Register one vendor ``piper_attention.minmax_score`` stage."""

    def _prod_cfg(arch: ArchT, q_blocks: int) -> MinmaxScoreConfig | None:
        cfg = match_minmax_score_config(arch.minmax_score, query_blocks=q_blocks)
        if cfg is None and not allow_none:
            raise ValueError(
                f"{vendor.backends[0]} minmax_score rule returned None for query_blocks={q_blocks}"
            )
        return cfg

    def _prepare(
        dev: torch.device,
        target: AcceleratorTarget,
    ) -> StageHarness[int, MinmaxScoreConfig | None]:
        make_be = vendor.rules_backend(
            target,
            "minmax_score",
            lambda cfg: MinmaxScoreRule(cfg=cfg),
        )
        return build_minmax_score_harness(
            dev,
            target,
            make_be=make_be,
            seed_base=seed_base,
        )

    return register_stage(
        StageDefinition[int, MinmaxScoreConfig | None](
            stage_id="piper_attention.minmax_score",
            backends=vendor.backends,
            description=description,
            tuning=vendor.tuning,
            rules_field="minmax_score",
            shapes=shapes,
            space=space,
            spill_key=lambda _s, c: c,
            prod_cfg=_prod_cfg,
            build_rules=_build_minmax_score_rules,
            candidate_rule=lambda shape, cfg: MinmaxScoreRule(max_query_blocks=shape, cfg=cfg),
            prepare=_prepare,
            coarse_anchor_only=False,
        )
    )


__all__ = [
    "AttentionFixture",
    "AttentionWorkloadSpec",
    "MinmaxScoreFixture",
    "PreparedAttentionFixture",
    "attention_output_parity",
    "build_attention_harness",
    "build_minmax_score_harness",
    "build_prep_harness",
    "compute_reference_attention",
    "launch_prepared_attention_fixture",
    "make_attention_fixture",
    "make_minmax_score_fixture",
    "make_prepared_attention_fixture",
    "minmax_score_parity",
    "register_minmax_score_stage",
    "run_attention_fixture",
    "run_minmax_score_fixture",
]
